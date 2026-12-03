"""
Section 3: Multi-Load-Case Compromise Programming 3D Topology Optimizer
with Explicit Density Filter, Heaviside Projection, and Langelaar (2017)
Additive Manufacturing Self-Supporting Overhang Filter + Svanberg MMA.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import json
import math
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from cad.domain_geometry import VoxelDomain, build_half_voxel_domain, compute_inertial_properties, RHO_ALSI10MG
from topopt.mg_solver import hex8_unit_stiffness, solve_mgcg, compute_ce, langelaar_forward, langelaar_adjoint
from topopt.mma import SingleConstraintMMA


E0_PA = 69.0e9
E_MIN_RATIO = 1.0e-6
NU_ALSI10MG = 0.33
SIMP_P = 3.0


def build_density_filter_matrix(dom: VoxelDomain, r_min_vox: float = 1.8) -> csr_matrix:
    """
    Build normalized 3D cone density filter H (ne x ne) operating over active elements
    with exact sagittal reflection symmetry across Y = 0 (j < 0 reflects to -j - 1 -> 0).
    Non-active elements map to identity (unused); non-design elements are held fixed after filtering.
    """
    nx, ny, nz = dom.nx, dom.ny_half, dom.nz
    ne = nx * ny * nz
    act_flat = dom.active.ravel()
    r_int = int(math.floor(r_min_vox))

    # Build neighbor offset list
    offsets = []
    for di in range(-r_int, r_int + 1):
        for dj in range(-r_int, r_int + 1):
            for dk in range(-r_int, r_int + 1):
                dist = math.sqrt(di * di + dj * dj + dk * dk)
                if dist < r_min_vox:
                    offsets.append((di, dj, dk, r_min_vox - dist))

    # Vectorized sparse construction over active voxels
    act_ijk = np.argwhere(dom.active)
    ia, ja, ka = act_ijk[:, 0], act_ijk[:, 1], act_ijk[:, 2]
    row_id = (ia * ny + ja) * nz + ka

    rows_list, cols_list, vals_list = [], [], []
    w_sum = np.zeros(len(row_id), dtype=np.float64)

    for di, dj, dk, w in offsets:
        ii = ia + di
        jj = ja + dj
        kk = ka + dk
        # Reflect across Y = 0 symmetry plane: mirror of cell j=-1 is j=0, j=-2 is j=1, etc.
        jj_ref = np.where(jj < 0, -jj - 1, jj)
        valid = (ii >= 0) & (ii < nx) & (jj_ref >= 0) & (jj_ref < ny) & (kk >= 0) & (kk < nz)
        col_id = (ii[valid] * ny + jj_ref[valid]) * nz + kk[valid]
        in_act = act_flat[col_id]
        r_v = row_id[valid][in_act]
        c_v = col_id[in_act]
        rows_list.append(r_v)
        cols_list.append(c_v)
        vals_list.append(np.full(len(r_v), w, dtype=np.float64))
        w_sum[np.where(valid)[0][in_act]] += w

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    # Normalize each active row by its sum of weights
    row_norm = np.ones(ne, dtype=np.float64)
    row_norm[row_id] = np.maximum(w_sum, 1e-12)
    vals = vals / row_norm[rows]

    H = coo_matrix((vals, (rows, cols)), shape=(ne, ne)).tocsr()
    return H


def build_am_base_mask(dom: VoxelDomain) -> np.ndarray:
    """
    Construct the build-plate & post-machined bore-crown support mask for Langelaar's AM filter
    (build direction +Z):
      1. Bottom build-plate seating layer of ankle clevis (z <= -11 mm inside active).
      2. Thin top arch (upper semicircle directly above circular bore void) inside the three
         non-design functional bearing rings ONLY — because circular bearing bores are externally
         accessible and post-machined (0.75 mm allowance), while the entire design domain and the
         underside of the actuator boss and knee clevis saddle remain 100% subject to the
         Langelaar self-supporting overhang constraint!
    """
    X, Y, Z = np.meshgrid(dom.xc, dom.yc, dom.zc, indexing="ij")
    h = dom.h_mm

    # 1. Bottom build-plate support (lowest 2 voxel layers of active ankle base)
    z_min_act = float(np.min(Z[dom.active]))
    base = dom.active & (Z <= z_min_act + 1.5 * h)

    # 2. Upper bore-crown arches of the 3 post-machined circular bearing bores (ONLY directly above bore hole!)
    r_ank = np.sqrt(X ** 2 + Z ** 2)
    ank_crown = dom.ankle_boss & (Z > 0.0) & (np.abs(X) <= 11.5) & (r_ank <= 10.0 + 2.2 * h)

    r_act = np.sqrt((X + 28.0) ** 2 + (Z - 240.0) ** 2)
    act_crown = dom.actuator_boss & (Z > 240.0) & (np.abs(X + 28.0) <= 8.5) & (r_act <= 7.0 + 2.2 * h)

    r_knee = np.sqrt(X ** 2 + (Z - 400.0) ** 2)
    knee_crown = dom.knee_boss & (Z > 400.0) & (np.abs(X) <= 14.5) & (r_knee <= 13.0 + 2.2 * h)

    return (base | ank_crown | act_crown | knee_crown).astype(np.uint8)


def _cosine_bore_weights(
    nodes_ijk: np.ndarray, Xn: np.ndarray, Yn: np.ndarray, Zn: np.ndarray,
    xc: float, zc: float, fx: float, fz: float,
) -> np.ndarray:
    """
    Half-cosine bearing contact pressure distribution p(theta) ~ max(0, cos(theta - theta_F))
    over the loaded 180-deg bearing bore arc to eliminate point-load stress singularities.
    Falls back to uniform distribution if in-plane force magnitude is near zero.
    """
    fmag = math.hypot(fx, fz)
    if fmag < 1e-6:
        return np.full(len(nodes_ijk), 1.0 / len(nodes_ijk), dtype=np.float64)
    # Unit direction of force acting ON bore wall (pressure acts on bore surface facing +F direction)
    nx_f, nz_f = fx / fmag, fz / fmag
    dx = Xn[nodes_ijk[:, 0], nodes_ijk[:, 1], nodes_ijk[:, 2]] - xc
    dz = Zn[nodes_ijk[:, 0], nodes_ijk[:, 1], nodes_ijk[:, 2]] - zc
    r = np.maximum(np.sqrt(dx * dx + dz * dz), 1e-6)
    cos_ang = (dx * nx_f + dz * nz_f) / r
    w = np.maximum(cos_ang, 0.0)
    if np.sum(w) < 1e-9:
        w = np.ones(len(nodes_ijk), dtype=np.float64)
    return w / np.sum(w)


def build_bcs_and_loads(dom: VoxelDomain, mbd_loads_json: str | Path) -> dict:
    """
    Build exact symmetric & antisymmetric fixed DOF arrays and cosine-distributed
    bearing load vectors for all 5 MuJoCo load cases on the half-model (Y >= 0).
    """
    with open(mbd_loads_json) as f:
        mbd = json.load(f)

    nx, ny, nz = dom.nx, dom.ny_half, dom.nz
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)

    # Identify surface nodes touching non_design bosses
    node_nd = np.zeros((nx + 1, ny + 1, nz + 1), dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                node_nd[dx:nx + dx, dy:ny + dy, dz:nz + dz] |= dom.non_design

    xn = dom.x0_mm + np.arange(nx + 1) * dom.h_mm
    yn = dom.y0_mm + np.arange(ny + 1) * dom.h_mm
    zn = dom.z0_mm + np.arange(nz + 1) * dom.h_mm
    Xn, Yn, Zn = np.meshgrid(xn, yn, zn, indexing="ij")

    r_k = np.sqrt(Xn ** 2 + (Zn - 400.0) ** 2)
    r_a = np.sqrt(Xn ** 2 + Zn ** 2)
    r_act = np.sqrt((Xn + 28.0) ** 2 + (Zn - 240.0) ** 2)

    # Fixed knee bearing cylinder (rigid knee axle & bearing clamped in twin clevis ears)
    fixed_base = np.zeros(ndof, dtype=np.uint8)
    k_nodes = np.argwhere((r_k <= 13.0 + 0.85 * dom.h_mm) & (Yn >= 12.5) & (Yn <= 33.5))
    for i, j, k in k_nodes:
        nid = (i * (ny + 1) + j) * (nz + 1) + k
        fixed_base[3 * nid: 3 * nid + 3] = 1

    # Symmetry (u_y = 0 on j=0) and Antisymmetry (u_x = u_z = 0 on j=0)
    fixed_sym = fixed_base.copy()
    fixed_ant = fixed_base.copy()
    for i in range(nx + 1):
        for k in range(nz + 1):
            nid = (i * (ny + 1) + 0) * (nz + 1) + k
            fixed_sym[3 * nid + 1] = 1
            fixed_ant[3 * nid + 0] = 1
            fixed_ant[3 * nid + 2] = 1

    # Loaded bore surface nodes (strictly on non_design inner bore surface!)
    a_nodes = np.argwhere(node_nd & (r_a <= 10.0 + 0.95 * dom.h_mm) & (Yn >= 10.5) & (Yn <= 24.5))
    act_nodes = np.argwhere(node_nd & (r_act <= 7.0 + 0.95 * dom.h_mm) & (Yn >= 13.5) & (Yn <= 30.0))
    assert len(a_nodes) > 10 and len(act_nodes) > 10, "Insufficient bore nodes detected!"

    y_bar_ankle_m = float(np.mean(Yn[a_nodes[:, 0], a_nodes[:, 1], a_nodes[:, 2]])) * 1e-3

    cases = []
    for lc in mbd["load_cases"]:
        # Full-model forces acting ON shin:
        # Ankle bearing carries F_ankle_bearing (split equally across +Y and -Y ears)
        # plus yaw moment M_z (applied as antisymmetric +-X couple across +Y/-Y ears!)
        Fab = np.array(lc["F_ankle_bearing_N"], dtype=np.float64)
        Mab = np.array(lc["M_ankle_bearing_Nm"], dtype=np.float64)
        FaL = np.array(lc["F_act_L_N"], dtype=np.float64)  # on +Y ear
        FaR = np.array(lc["F_act_R_N"], dtype=np.float64)  # on -Y ear

        # Decompose full-3D forces onto half-model (+Y):
        # On +Y ankle ear:  F_plus  = [0.5*Fab_x - Mz/(2*y_bar), 0.5*Fab_y, 0.5*Fab_z]
        # On -Y ankle ear:  F_minus = [0.5*Fab_x + Mz/(2*y_bar), 0.5*Fab_y, 0.5*Fab_z]
        # Check yaw moment of couple about Z: r_y*(+Fx_plus) + (-r_y)*(Fx_minus) -> wait:
        # r x F: (+y_bar * j_hat) x (dFx * i_hat) = -y_bar * dFx * k_hat!
        # So to produce +Mz * k_hat, we need dFx_plus = -Mz / (2 * y_bar) and dFx_minus = +Mz / (2 * y_bar)!
        dFx_yaw = -Mab[2] / (2.0 * y_bar_ankle_m)
        Fa_plus = np.array([0.5 * Fab[0] + dFx_yaw, 0.5 * Fab[1], 0.5 * Fab[2]])
        Fa_minus = np.array([0.5 * Fab[0] - dFx_yaw, 0.5 * Fab[1], 0.5 * Fab[2]])

        # Exact sym / antisym decomposition on +Y half-model:
        # Sym:  [0.5*(F+_x + F-_x), 0.5*(F+_y - F-_y), 0.5*(F+_z + F-_z)]
        # Anti: [0.5*(F+_x - F-_x), 0.5*(F+_y + F-_y), 0.5*(F+_z - F-_z)]
        a_sym = np.array([0.5 * (Fa_plus[0] + Fa_minus[0]), 0.5 * (Fa_plus[1] - Fa_minus[1]), 0.5 * (Fa_plus[2] + Fa_minus[2])])
        a_ant = np.array([0.5 * (Fa_plus[0] - Fa_minus[0]), 0.5 * (Fa_plus[1] + Fa_minus[1]), 0.5 * (Fa_plus[2] - Fa_minus[2])])

        act_sym = np.array([0.5 * (FaL[0] + FaR[0]), 0.5 * (FaL[1] - FaR[1]), 0.5 * (FaL[2] + FaR[2])])
        act_ant = np.array([0.5 * (FaL[0] - FaR[0]), 0.5 * (FaL[1] + FaR[1]), 0.5 * (FaL[2] - FaR[2])])

        rhs_sym = np.zeros(ndof, dtype=np.float64)
        rhs_ant = np.zeros(ndof, dtype=np.float64)

        # Cosine-distributed bearing pressure on ankle bore
        w_a_sym = _cosine_bore_weights(a_nodes, Xn, Yn, Zn, 0.0, 0.0, a_sym[0], a_sym[2])
        w_a_ant = _cosine_bore_weights(a_nodes, Xn, Yn, Zn, 0.0, 0.0, a_ant[0], a_ant[2])
        for idx_n_i, (i, j, k) in enumerate(a_nodes):
            nid = (i * (ny + 1) + j) * (nz + 1) + k
            rhs_sym[3 * nid: 3 * nid + 3] += w_a_sym[idx_n_i] * a_sym
            rhs_ant[3 * nid: 3 * nid + 3] += w_a_ant[idx_n_i] * a_ant

        # Cosine-distributed bearing pressure on posterior mid-shin actuator bore
        w_act_sym = _cosine_bore_weights(act_nodes, Xn, Yn, Zn, -28.0, 240.0, act_sym[0], act_sym[2])
        w_act_ant = _cosine_bore_weights(act_nodes, Xn, Yn, Zn, -28.0, 240.0, act_ant[0], act_ant[2])
        for idx_n_i, (i, j, k) in enumerate(act_nodes):
            nid = (i * (ny + 1) + j) * (nz + 1) + k
            rhs_sym[3 * nid: 3 * nid + 3] += w_act_sym[idx_n_i] * act_sym
            rhs_ant[3 * nid: 3 * nid + 3] += w_act_ant[idx_n_i] * act_ant

        has_anti = float(np.linalg.norm(rhs_ant)) > 1e-3 * max(float(np.linalg.norm(rhs_sym)), 1.0)
        cases.append({
            "name": lc["name"],
            "weight": float(lc["weight"]),
            "rhs_sym": rhs_sym,
            "rhs_ant": rhs_ant,
            "has_anti": has_anti,
        })

    return {
        "fixed_sym": fixed_sym,
        "fixed_ant": fixed_ant,
        "cases": cases,
        "n_knee_nodes": len(k_nodes),
        "n_ankle_nodes": len(a_nodes),
        "n_act_nodes": len(act_nodes),
    }


def heaviside_project(x_tilde: np.ndarray, beta: float, eta: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Smooth Heaviside threshold projection and exact derivative d(x_hat)/d(x_tilde)."""
    th_eta = math.tanh(beta * eta)
    denom = th_eta + math.tanh(beta * (1.0 - eta))
    u = beta * (x_tilde - eta)
    th_u = np.tanh(u)
    x_hat = (th_eta + th_u) / denom
    dxhat_dxtilde = (beta * (1.0 - th_u * th_u)) / denom
    return x_hat, dxhat_dxtilde


def evaluate_design_compliances(
    dom: VoxelDomain, Ke: np.ndarray, bc_data: dict, xi_field: np.ndarray,
    u_cache_sym: list | None = None, u_cache_ant: list | None = None,
    tol: float = 1e-6, active_case_indices: list[int] | None = None,
) -> tuple[list[float], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """
    Solve linear elasticity for all selected load cases (exact sym + antisym half-model).
    Returns (compliances_full, ce_list, u_sym_list, u_ant_list).
    """
    nx, ny, nz = dom.nx, dom.ny_half, dom.nz
    E_elem = np.where(
        dom.active,
        E0_PA * (E_MIN_RATIO + (1.0 - E_MIN_RATIO) * (np.clip(xi_field, 0.0, 1.0) ** SIMP_P)),
        E0_PA * E_MIN_RATIO,
    )

    indices = list(range(len(bc_data["cases"]))) if active_case_indices is None else active_case_indices
    C_list, ce_list, u_sym_out, u_ant_out = [], [], [], []

    for pos, k in enumerate(indices):
        lc = bc_data["cases"][k]
        u0_s = None if u_cache_sym is None else u_cache_sym[pos]
        u_s, it_s, res_s = solve_mgcg(nx, ny, nz, Ke, E_elem, bc_data["fixed_sym"], lc["rhs_sym"], u_init=u0_s, max_iter=250, tol=tol)
        C_s = float(np.dot(lc["rhs_sym"], u_s))
        ce = compute_ce(nx, ny, nz, Ke, u_s)

        if lc["has_anti"]:
            u0_a = None if u_cache_ant is None else u_cache_ant[pos]
            u_a, it_a, res_a = solve_mgcg(nx, ny, nz, Ke, E_elem, bc_data["fixed_ant"], lc["rhs_ant"], u_init=u0_a, max_iter=250, tol=tol)
            C_a = float(np.dot(lc["rhs_ant"], u_a))
            ce = ce + compute_ce(nx, ny, nz, Ke, u_a)
        else:
            u_a = np.zeros_like(u_s)
            C_a = 0.0

        C_full = 2.0 * (C_s + C_a)
        C_list.append(C_full)
        ce_list.append(ce)
        u_sym_out.append(u_s)
        u_ant_out.append(u_a)

    return C_list, ce_list, u_sym_out, u_ant_out


def run_topology_optimization(
    run_name: str,
    dom: VoxelDomain,
    bc_data: dict,
    H_filt: csr_matrix,
    base_mask: np.ndarray,
    C_min_ref: list[float],
    C_max_ref: list[float],
    target_fv: float = 0.28,
    use_am_filter: bool = True,
    am_angle: int = 45,
    active_case_indices: list[int] | None = None,
    compromise_q: float = 2.0,
    n_iters: int = 90,
    beta_schedule: list[tuple[int, float]] | None = None,
    out_dir: str | Path = "results/topopt",
    x_init: float | None = None,
) -> dict:
    """
    Execute full 3D multi-load-case (or single-load-case) topology optimization with MMA.
    """
    t_start = time.perf_counter()
    Ke = hex8_unit_stiffness(dom.h_mm * 1e-3, NU_ALSI10MG)
    design_idx = np.where(dom.design.ravel())[0]
    nd_idx = np.where(dom.non_design.ravel())[0]
    n_des = len(design_idx)
    ne = dom.nx * dom.ny_half * dom.nz

    if active_case_indices is None:
        active_case_indices = list(range(len(bc_data["cases"])))
    weights = np.array([bc_data["cases"][k]["weight"] for k in active_case_indices], dtype=np.float64)
    weights = weights / np.sum(weights)

    if beta_schedule is None:
        beta_schedule = [(0, 1.0), (22, 2.0), (42, 4.0), (60, 8.0), (76, 16.0)]

    # Initialize design variables uniformly at target_fv (or feasible x_init for wide-footprint AM filters)
    x_des = np.full(n_des, target_fv if x_init is None else x_init, dtype=np.float64)
    mma = SingleConstraintMMA(n_vars=n_des, x_min=1e-3, x_max=1.0, move=0.14)

    u_cache_sym = None
    u_cache_ant = None
    history = {
        "iter": [], "beta": [], "obj_F": [], "vol_frac_design": [],
        "grayness_Mnd_pct": [], "max_dx": [], "C_cases": [],
    }

    print(f"\n>>> Starting TopOpt [{run_name}] | fv={target_fv:.2f} | AM={use_am_filter} ({am_angle} deg) | "
          f"cases={active_case_indices} | n_des={n_des:,} | iters={n_iters}")

    xi_final = None
    for it in range(n_iters):
        # Select current Heaviside sharpness beta
        beta = beta_schedule[0][1]
        for step_it, bval in beta_schedule:
            if it >= step_it:
                beta = bval

        # Assemble full half-model blueprint density vector
        rho_full = np.zeros(ne, dtype=np.float64)
        rho_full[design_idx] = x_des
        rho_full[nd_idx] = 1.0

        # Stage 1: Density cone filter
        x_tilde = H_filt @ rho_full
        x_tilde[nd_idx] = 1.0
        x_tilde[~dom.active.ravel()] = 0.0

        # Stage 2: Smooth Heaviside projection
        x_hat_flat, dxhat_dxtilde_flat = heaviside_project(x_tilde, beta=beta, eta=0.5)
        x_hat_flat[nd_idx] = 1.0
        x_hat_flat[~dom.active.ravel()] = 0.0
        dxhat_dxtilde_flat[nd_idx] = 0.0
        dxhat_dxtilde_flat[~dom.active.ravel()] = 0.0
        x_hat_3d = x_hat_flat.reshape(dom.nx, dom.ny_half, dom.nz)

        # Stage 3: Langelaar (2017) 3D AM overhang filter (optional)
        if use_am_filter:
            xi_3d, Xi_3d = langelaar_forward(x_hat_3d, base_mask, mode_angle=am_angle, P=40.0, xi0=0.5, eps=1e-4)
            # Keep non-design outside active strictly zero
            xi_3d = np.where(dom.active, xi_3d, 0.0)
        else:
            xi_3d = x_hat_3d.copy()
            Xi_3d = None

        # Stage 4: Multi-load-case MG-CG elasticity solve (warm-started!)
        tol_it = 1e-5 if it < n_iters - 10 else 1e-6
        C_list, ce_list, u_cache_sym, u_cache_ant = evaluate_design_compliances(
            dom, Ke, bc_data, xi_3d, u_cache_sym, u_cache_ant, tol=tol_it, active_case_indices=active_case_indices
        )

        # Stage 5: Compromise programming objective F & exact sensitivity dF/d(xi)
        dF_dxi_3d = np.zeros_like(xi_3d)
        if len(active_case_indices) == 1:
            k0 = active_case_indices[0]
            scale = max(C_max_ref[k0] - C_min_ref[k0], 1e-12)
            F_val = (C_list[0] - C_min_ref[k0]) / scale
            dC_dxi = -2.0 * SIMP_P * (np.clip(xi_3d, 1e-9, 1.0) ** (SIMP_P - 1.0)) * (E0_PA * (1.0 - E_MIN_RATIO)) * ce_list[0]
            dF_dxi_3d = dC_dxi / scale
        else:
            norm_terms = []
            for pos, k in enumerate(active_case_indices):
                denom = max(C_max_ref[k] - C_min_ref[k], 1e-12)
                rk = max((C_list[pos] - C_min_ref[k]) / denom, 1e-9)
                norm_terms.append((rk, denom))
            S_q = sum((weights[pos] ** compromise_q) * (norm_terms[pos][0] ** compromise_q) for pos in range(len(active_case_indices)))
            F_val = S_q ** (1.0 / compromise_q)
            pref = F_val ** (1.0 - compromise_q)
            for pos, k in enumerate(active_case_indices):
                rk, denom = norm_terms[pos]
                coeff = pref * (weights[pos] ** compromise_q) * (rk ** (compromise_q - 1.0)) / denom
                dC_dxi = -2.0 * SIMP_P * (np.clip(xi_3d, 1e-9, 1.0) ** (SIMP_P - 1.0)) * (E0_PA * (1.0 - E_MIN_RATIO)) * ce_list[pos]
                dF_dxi_3d += coeff * dC_dxi

        # Volume constraint on physical printed density xi inside design domain
        xi_flat = xi_3d.ravel()
        vf_des = float(np.mean(xi_flat[design_idx]))
        g_val = vf_des / target_fv - 1.0
        dg_dxi_flat = np.zeros(ne, dtype=np.float64)
        dg_dxi_flat[design_idx] = 1.0 / (target_fv * n_des)
        dg_dxi_3d = dg_dxi_flat.reshape(dom.nx, dom.ny_half, dom.nz)

        # Back-propagate sensitivities through AM filter -> Heaviside -> Density cone filter
        if use_am_filter:
            dF_dxhat = langelaar_adjoint(x_hat_3d, xi_3d, Xi_3d, base_mask, dF_dxi_3d, mode_angle=am_angle, P=40.0, xi0=0.5, eps=1e-4).ravel()
            dg_dxhat = langelaar_adjoint(x_hat_3d, xi_3d, Xi_3d, base_mask, dg_dxi_3d, mode_angle=am_angle, P=40.0, xi0=0.5, eps=1e-4).ravel()
        else:
            dF_dxhat = dF_dxi_3d.ravel()
            dg_dxhat = dg_dxi_3d.ravel()

        dF_drho = H_filt.T @ (dF_dxhat * dxhat_dxtilde_flat)
        dg_drho = H_filt.T @ (dg_dxhat * dxhat_dxtilde_flat)

        # MMA design update
        x_new = mma.update(x_des, F_val, dF_drho[design_idx], g_val, dg_drho[design_idx])
        max_dx = float(np.max(np.abs(x_new - x_des)))
        x_des = x_new

        # Measure of non-discreteness (Sigmund 2007 grayness M_nd, 0% = pure 0/1)
        xi_des_c = np.clip(xi_flat[design_idx], 0.0, 1.0)
        m_nd = 100.0 * float(np.mean(4.0 * xi_des_c * (1.0 - xi_des_c)))

        history["iter"].append(it)
        history["beta"].append(beta)
        history["obj_F"].append(float(F_val))
        history["vol_frac_design"].append(vf_des)
        history["grayness_Mnd_pct"].append(m_nd)
        history["max_dx"].append(max_dx)
        history["C_cases"].append([float(c) for c in C_list])
        xi_final = xi_3d

        if it % 10 == 0 or it == n_iters - 1:
            elapsed = time.perf_counter() - t_start
            print(f"  it={it:3d} (beta={beta:4.1f}) | F={F_val:.5f} | vf={vf_des:.4f} | "
                  f"M_nd={m_nd:5.2f}% | max_dx={max_dx:.4f} | t={elapsed:5.1f}s")

    # Final exact evaluation across ALL 5 load cases (for fair cross-case comparison table!)
    C_all_5, _, _, _ = evaluate_design_compliances(
        dom, Ke, bc_data, xi_final, tol=1e-6, active_case_indices=list(range(len(bc_data["cases"])))
    )
    # Also evaluate clean thresholded binary 0/1 field (threshold chosen to hit exact printed volume!)
    xi_des_vals = xi_final.ravel()[design_idx]
    thr = float(np.quantile(xi_des_vals, 1.0 - target_fv))
    xi_bin = np.zeros_like(xi_final)
    xi_bin[dom.non_design] = 1.0
    xi_bin[dom.design] = (xi_final[dom.design] >= thr).astype(np.float64)
    C_all_5_bin, _, _, _ = evaluate_design_compliances(
        dom, Ke, bc_data, xi_bin, tol=1e-6, active_case_indices=list(range(len(bc_data["cases"])))
    )

    # Full-5-case compromise objective on final continuous & binary fields
    w_all = np.array([lc["weight"] for lc in bc_data["cases"]])
    w_all = w_all / np.sum(w_all)

    def calc_F5(C5):
        s = sum((w_all[k] ** compromise_q) * (max((C5[k] - C_min_ref[k]) / (C_max_ref[k] - C_min_ref[k]), 1e-9) ** compromise_q) for k in range(5))
        return float(s ** (1.0 / compromise_q))

    props_cont = compute_inertial_properties(dom, xi_final)
    props_bin = compute_inertial_properties(dom, xi_bin)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path / f"{run_name}.npz",
        xi_continuous=xi_final,
        xi_binary=xi_bin,
        threshold=thr,
        h_mm=dom.h_mm,
        x0_mm=dom.x0_mm,
        z0_mm=dom.z0_mm,
    )

    elapsed_total = time.perf_counter() - t_start
    result = {
        "run_name": run_name,
        "h_mm": dom.h_mm,
        "target_fv": target_fv,
        "use_am_filter": use_am_filter,
        "am_angle_deg": am_angle if use_am_filter else None,
        "active_case_indices": active_case_indices,
        "runtime_s": elapsed_total,
        "threshold": thr,
        "final_F_all5_continuous": calc_F5(C_all_5),
        "final_F_all5_binary": calc_F5(C_all_5_bin),
        "C_all5_continuous_J": [float(c) for c in C_all_5],
        "C_all5_binary_J": [float(c) for c in C_all_5_bin],
        "final_grayness_Mnd_pct": history["grayness_Mnd_pct"][-1],
        "inertial_continuous": props_cont,
        "inertial_binary": props_bin,
        "history": history,
    }
    with open(out_path / f"{run_name}_summary.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"<<< Finished [{run_name}] in {elapsed_total:.1f}s | Mass(bin)={props_bin['mass_kg']:.3f} kg | "
          f"Iyy_knee={props_bin['I_knee_kg_m2']['Iyy']*1e3:.2f} g*m^2 | F5(cont)={result['final_F_all5_continuous']:.4f} | "
          f"C_all5(bin)={[round(c,4) for c in C_all_5_bin]}")
    return result


def verify_end_to_end_gradient():
    """Verify exact adjoint gradient of the ENTIRE pipeline (rho -> x_tilde -> x_hat -> xi -> F, g) on a coarse grid."""
    print("=" * 74)
    print("END-TO-END PIPELINE ADJOINT GRADIENT CHECK (rho -> H -> Heaviside -> AM -> F & g)")
    print("=" * 74)
    dom = build_half_voxel_domain(h_mm=6.0)
    bc_data = build_bcs_and_loads(dom, "data/mbd_loads_caseA.json")
    H_filt = build_density_filter_matrix(dom, r_min_vox=1.8)
    base_mask = build_am_base_mask(dom)
    Ke = hex8_unit_stiffness(dom.h_mm * 1e-3, NU_ALSI10MG)

    design_idx = np.where(dom.design.ravel())[0]
    nd_idx = np.where(dom.non_design.ravel())[0]
    ne = dom.nx * dom.ny_half * dom.nz
    rng = np.random.default_rng(123)
    x_des = 0.25 + 0.50 * rng.random(len(design_idx))

    # Reference bounds
    C_min, _, _, _ = evaluate_design_compliances(dom, Ke, bc_data, dom.active.astype(float), tol=1e-9)
    C_max, _, _, _ = evaluate_design_compliances(dom, Ke, bc_data, np.where(dom.non_design, 1.0, np.where(dom.design, 0.30, 0.0)), tol=1e-9)
    w = np.array([lc["weight"] for lc in bc_data["cases"]]); w /= np.sum(w)
    q = 2.0

    def eval_Fg(xv):
        rho = np.zeros(ne); rho[design_idx] = xv; rho[nd_idx] = 1.0
        xt = H_filt @ rho; xt[nd_idx] = 1.0; xt[~dom.active.ravel()] = 0.0
        xh, dxh = heaviside_project(xt, beta=4.0, eta=0.5)
        xh[nd_idx] = 1.0; xh[~dom.active.ravel()] = 0.0
        dxh[nd_idx] = 0.0; dxh[~dom.active.ravel()] = 0.0
        xh3 = xh.reshape(dom.nx, dom.ny_half, dom.nz)
        xi3, Xi3 = langelaar_forward(xh3, base_mask, mode_angle=45)
        xi3 = np.where(dom.active, xi3, 0.0)
        C5, ce5, _, _ = evaluate_design_compliances(dom, Ke, bc_data, xi3, tol=1e-9)
        rks = [(C5[k] - C_min[k]) / (C_max[k] - C_min[k]) for k in range(5)]
        F = sum((w[k] ** q) * (rks[k] ** q) for k in range(5)) ** (1.0 / q)
        dF_dxi = np.zeros_like(xi3)
        for k in range(5):
            coeff = (F ** (1.0 - q)) * (w[k] ** q) * (rks[k] ** (q - 1.0)) / (C_max[k] - C_min[k])
            dF_dxi += coeff * (-2.0 * SIMP_P * (xi3 ** (SIMP_P - 1.0)) * (E0_PA * (1.0 - E_MIN_RATIO)) * ce5[k])
        g = float(np.mean(xi3.ravel()[design_idx])) / 0.30 - 1.0
        dg_dxi = np.zeros(ne); dg_dxi[design_idx] = 1.0 / (0.30 * len(design_idx))
        dF_dxh = langelaar_adjoint(xh3, xi3, Xi3, base_mask, dF_dxi, mode_angle=45).ravel()
        dg_dxh = langelaar_adjoint(xh3, xi3, Xi3, base_mask, dg_dxi.reshape(dom.nx, dom.ny_half, dom.nz), mode_angle=45).ravel()
        dF = (H_filt.T @ (dF_dxh * dxh))[design_idx]
        dg = (H_filt.T @ (dg_dxh * dxh))[design_idx]
        return F, g, dF, dg

    F0, g0, dF0, dg0 = eval_Fg(x_des)
    # Check directional derivative along 3 random unit directions (tests ALL design variables simultaneously!)
    for d_idx in range(3):
        v = rng.normal(0.0, 1.0, size=len(design_idx))
        v /= np.linalg.norm(v)
        eps = 1e-6
        Fp, gp, _, _ = eval_Fg(x_des + eps * v)
        Fm, gm, _, _ = eval_Fg(x_des - eps * v)
        fd_F = (Fp - Fm) / (2 * eps)
        ad_F = float(np.dot(dF0, v))
        fd_g = (gp - gm) / (2 * eps)
        ad_g = float(np.dot(dg0, v))
        err_F = abs(fd_F - ad_F) / max(abs(fd_F), abs(ad_F), 1e-12)
        err_g = abs(fd_g - ad_g) / max(abs(fd_g), abs(ad_g), 1e-12)
        print(f"  Dir {d_idx+1}: dF rel_err={err_F:.2e} (fd={fd_F:.6e}, ad={ad_F:.6e}) | "
              f"dg rel_err={err_g:.2e} (fd={fd_g:.6e}, ad={ad_g:.6e})")
        assert err_F < 1e-4 and err_g < 1e-5
    print("END-TO-END ADJOINT GRADIENT CHECK PASSED!")


if __name__ == "__main__":
    verify_end_to_end_gradient()
