"""
Python interface for C99 Matrix-Free 3D MG-CG Elasticity Solver & Langelaar (2017) AM Filter,
plus rigorous unit verification tests:
  1. 3D H8 stiffness matrix + MG-CG vs SciPy direct solver (spsolve)
  2. Exact half-model symmetric + antisymmetric decomposition vs full 3D model
  3. Exact Langelaar (2017) AM filter adjoint gradient vs central finite differences (35/45/55 deg)
  4. Runtime & convergence benchmark on the actual 32x12x152 humanoid shin grid
"""

from __future__ import annotations
import ctypes
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
LIB_PATH = Path(__file__).parent / f"libmg_elasticity{_EXT}"


def _ensure_compiled() -> Path:
    src = Path(__file__).parent / "mg_elasticity.c"
    if LIB_PATH.exists() and LIB_PATH.stat().st_mtime >= src.stat().st_mtime:
        return LIB_PATH
    cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("No C99 compiler (clang/gcc/cc) found on PATH to build mg_elasticity.c")
    flags = ["-O3", "-std=c99", "-fPIC", "-pthread"]
    if platform.system() == "Darwin":
        flags += ["-dynamiclib"]
    else:
        flags += ["-shared", "-lm"]
    cmd = [cc, *flags, str(src), "-o", str(LIB_PATH)]
    subprocess.run(cmd, check=True)
    return LIB_PATH


def _load_lib():
    lib = ctypes.CDLL(str(_ensure_compiled()))
    dptr = ctypes.POINTER(ctypes.c_double)
    u8ptr = ctypes.POINTER(ctypes.c_uint8)

    lib.solve_elasticity_mgcg.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dptr, dptr, u8ptr, dptr, dptr,
        ctypes.c_int, ctypes.c_double, dptr,
    ]
    lib.solve_elasticity_mgcg.restype = ctypes.c_int

    lib.compute_element_ce.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dptr, dptr, dptr,
    ]
    lib.compute_element_ce.restype = None

    lib.langelaar_am_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dptr, u8ptr, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dptr, dptr,
    ]
    lib.langelaar_am_forward.restype = None

    lib.langelaar_am_adjoint.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dptr, dptr, dptr, u8ptr, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dptr, dptr,
    ]
    lib.langelaar_am_adjoint.restype = None
    return lib


_LIB = None


def get_lib():
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


def hex8_unit_stiffness(h: float, nu: float = 0.33) -> np.ndarray:
    """
    Exact 24x24 3D 8-node cubic hexahedral (H8) element stiffness matrix for E = 1, side length h.
    Node ordering matches C kernel:
      0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
      4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
    Computed via exact 2x2x2 Gauss-Legendre quadrature.
    """
    # 3D isotropic constitutive matrix C for E = 1
    lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    C = np.array([
        [lam + 2 * mu, lam, lam, 0, 0, 0],
        [lam, lam + 2 * mu, lam, 0, 0, 0],
        [lam, lam, lam + 2 * mu, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu],
    ], dtype=np.float64)

    node_xi = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
    ], dtype=np.float64)

    gp = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    Ke = np.zeros((24, 24), dtype=np.float64)
    detJ = (h / 2.0) ** 3
    invJ = 2.0 / h

    for xi in gp:
        for eta in gp:
            for zeta in gp:
                B = np.zeros((6, 24), dtype=np.float64)
                for a in range(8):
                    sx, sy, sz = node_xi[a]
                    dN_dx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * invJ
                    dN_dy = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * invJ
                    dN_dz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * invJ
                    c = 3 * a
                    B[0, c] = dN_dx
                    B[1, c + 1] = dN_dy
                    B[2, c + 2] = dN_dz
                    B[3, c] = dN_dy; B[3, c + 1] = dN_dx
                    B[4, c + 1] = dN_dz; B[4, c + 2] = dN_dy
                    B[5, c] = dN_dz; B[5, c + 2] = dN_dx
                Ke += (B.T @ C @ B) * detJ
    # Enforce exact symmetry
    Ke = 0.5 * (Ke + Ke.T)
    return np.ascontiguousarray(Ke, dtype=np.float64)


def solve_mgcg(
    nx: int, ny: int, nz: int,
    Ke: np.ndarray, E: np.ndarray, fixed: np.ndarray, rhs: np.ndarray,
    u_init: np.ndarray | None = None, max_iter: int = 300, tol: float = 1e-6,
) -> tuple[np.ndarray, int, float]:
    lib = get_lib()
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    u = np.zeros(ndof, dtype=np.float64) if u_init is None else np.ascontiguousarray(u_init.copy(), dtype=np.float64)
    Ke_c = np.ascontiguousarray(Ke, dtype=np.float64)
    E_c = np.ascontiguousarray(E, dtype=np.float64)
    fixed_c = np.ascontiguousarray(fixed, dtype=np.uint8)
    rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
    rel_res = ctypes.c_double(0.0)
    iters = lib.solve_elasticity_mgcg(
        nx, ny, nz,
        Ke_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        E_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        fixed_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        rhs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        max_iter, tol, ctypes.byref(rel_res),
    )
    return u, iters, float(rel_res.value)


def compute_ce(nx: int, ny: int, nz: int, Ke: np.ndarray, u: np.ndarray) -> np.ndarray:
    lib = get_lib()
    ce = np.zeros((nx, ny, nz), dtype=np.float64)
    Ke_c = np.ascontiguousarray(Ke, dtype=np.float64)
    u_c = np.ascontiguousarray(u, dtype=np.float64)
    lib.compute_element_ce(
        nx, ny, nz,
        Ke_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ce.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return ce


def langelaar_forward(
    x_hat: np.ndarray, base_mask: np.ndarray,
    mode_angle: int = 45, P: float = 40.0, xi0: float = 0.5, eps: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    lib = get_lib()
    nx, ny, nz = x_hat.shape
    xh = np.ascontiguousarray(x_hat, dtype=np.float64)
    bm = np.ascontiguousarray(base_mask, dtype=np.uint8)
    xi = np.zeros_like(xh)
    Xi = np.zeros_like(xh)
    lib.langelaar_am_forward(
        nx, ny, nz,
        xh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(mode_angle), float(P), float(xi0), float(eps),
        xi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Xi.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return xi, Xi


def langelaar_adjoint(
    x_hat: np.ndarray, xi: np.ndarray, Xi: np.ndarray, base_mask: np.ndarray,
    df_dxi: np.ndarray, mode_angle: int = 45, P: float = 40.0, xi0: float = 0.5, eps: float = 1e-4,
) -> np.ndarray:
    lib = get_lib()
    nx, ny, nz = x_hat.shape
    xh = np.ascontiguousarray(x_hat, dtype=np.float64)
    xi_c = np.ascontiguousarray(xi, dtype=np.float64)
    Xi_c = np.ascontiguousarray(Xi, dtype=np.float64)
    bm = np.ascontiguousarray(base_mask, dtype=np.uint8)
    g = np.ascontiguousarray(df_dxi, dtype=np.float64)
    out = np.zeros_like(xh)
    lib.langelaar_am_adjoint(
        nx, ny, nz,
        xh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        Xi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(mode_angle), float(P), float(xi0), float(eps),
        g.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def _verify_all():
    print("=" * 72)
    print("UNIT VERIFICATION SUITE: MG-CG 3D Elasticity + Langelaar AM Filter")
    print("=" * 72)

    # 1. Verify MG-CG against exact direct sparse solver on 8x4x12 cantilever
    nx, ny, nz = 8, 4, 12
    h = 0.003
    Ke = hex8_unit_stiffness(h, 0.33)
    rng = np.random.default_rng(42)
    E = 69e9 * (0.05 + 0.95 * rng.random((nx, ny, nz)))
    ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1)
    fixed = np.zeros(ndof, dtype=np.uint8)
    rhs = np.zeros(ndof, dtype=np.float64)
    # Clamp z=0, load z=nz
    for i in range(nx + 1):
        for j in range(ny + 1):
            n0 = (i * (ny + 1) + j) * (nz + 1) + 0
            fixed[3 * n0: 3 * n0 + 3] = 1
            nt = (i * (ny + 1) + j) * (nz + 1) + nz
            rhs[3 * nt + 0] = 12.0
            rhs[3 * nt + 1] = -7.0
            rhs[3 * nt + 2] = -25.0

    u_mg, iters, rel_res = solve_mgcg(nx, ny, nz, Ke, E, fixed, rhs, tol=1e-9)

    # Assemble exact sparse matrix for comparison
    DX = [0, 1, 1, 0, 0, 1, 1, 0]
    DY = [0, 0, 1, 1, 0, 0, 1, 1]
    DZ = [0, 0, 0, 0, 1, 1, 1, 1]
    rows, cols, vals = [], [], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                edofs = []
                for a in range(8):
                    nid = ((i + DX[a]) * (ny + 1) + (j + DY[a])) * (nz + 1) + (k + DZ[a])
                    edofs.extend([3 * nid, 3 * nid + 1, 3 * nid + 2])
                edofs = np.array(edofs)
                rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
                rows.append(rr.ravel())
                cols.append(cc.ravel())
                vals.append((E[i, j, k] * Ke).ravel())
    K_sp = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)).tocsc()
    free = np.where(fixed == 0)[0]
    u_ref = np.zeros(ndof)
    u_ref[free] = spsolve(K_sp[free][:, free], rhs[free])
    err_u = np.linalg.norm(u_mg - u_ref) / np.linalg.norm(u_ref)
    print(f"[TEST 1] MG-CG vs Direct Sparse Solve (8x4x12): iters={iters}, rel_res={rel_res:.2e}, rel_u_err={err_u:.2e}")
    assert err_u < 1e-7, f"MG-CG mismatch: {err_u}"

    # 2. Verify Symmetric + Antisymmetric Half-Model vs Full 3D Model
    nx, ny_h, nz = 8, 4, 12
    ny_f = 2 * ny_h
    E_half = 69e9 * (0.1 + 0.9 * rng.random((nx, ny_h, nz)))
    E_full = np.concatenate([E_half[:, ::-1, :], E_half], axis=1)
    # Full model load with BOTH symmetric (Fx, Fz) and antisymmetric (Fy, torsion Mz) parts
    ndof_f = 3 * (nx + 1) * (ny_f + 1) * (nz + 1)
    fixed_f = np.zeros(ndof_f, dtype=np.uint8)
    rhs_f = np.zeros(ndof_f, dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny_f + 1):
            n0 = (i * (ny_f + 1) + j) * (nz + 1) + 0
            fixed_f[3 * n0: 3 * n0 + 3] = 1
    # Apply asymmetric load at (i=2, j=ny_h+2, k=nz) and mirrored load at (i=2, j=ny_h-2, k=nz)
    # Specifically F_plus = [100, 40, -200] at +y, F_minus = [20, 80, -100] at -y
    Fp = np.array([100.0, 40.0, -200.0])
    Fm = np.array([20.0, 80.0, -100.0])
    np_id = (2 * (ny_f + 1) + (ny_h + 2)) * (nz + 1) + nz
    nm_id = (2 * (ny_f + 1) + (ny_h - 2)) * (nz + 1) + nz
    rhs_f[3 * np_id: 3 * np_id + 3] = Fp
    rhs_f[3 * nm_id: 3 * nm_id + 3] = Fm
    u_full, _, _ = solve_mgcg(nx, ny_f, nz, Ke, E_full, fixed_f, rhs_f, tol=1e-9)
    C_full = float(np.dot(rhs_f, u_full))
    ce_full = compute_ce(nx, ny_f, nz, Ke, u_full)

    # Decompose onto half-model (y >= 0):
    # Symmetric part: Fx_s = 0.5*(Fp_x + Fm_x), Fy_s = 0.5*(Fp_y - Fm_y), Fz_s = 0.5*(Fp_z + Fm_z)
    # Antisymmetric:  Fx_a = 0.5*(Fp_x - Fm_x), Fy_a = 0.5*(Fp_y + Fm_y), Fz_a = 0.5*(Fp_z - Fm_z)
    ndof_h = 3 * (nx + 1) * (ny_h + 1) * (nz + 1)
    fixed_sym = np.zeros(ndof_h, dtype=np.uint8)
    fixed_ant = np.zeros(ndof_h, dtype=np.uint8)
    for i in range(nx + 1):
        for j in range(ny_h + 1):
            n0 = (i * (ny_h + 1) + j) * (nz + 1) + 0
            fixed_sym[3 * n0: 3 * n0 + 3] = 1
            fixed_ant[3 * n0: 3 * n0 + 3] = 1
        for k in range(nz + 1):
            ny0 = (i * (ny_h + 1) + 0) * (nz + 1) + k
            fixed_sym[3 * ny0 + 1] = 1          # u_y = 0 on symmetry plane
            fixed_ant[3 * ny0 + 0] = 1          # u_x = 0 on antisymmetry plane
            fixed_ant[3 * ny0 + 2] = 1          # u_z = 0 on antisymmetry plane
    rhs_sym = np.zeros(ndof_h)
    rhs_ant = np.zeros(ndof_h)
    nh_id = (2 * (ny_h + 1) + 2) * (nz + 1) + nz
    rhs_sym[3 * nh_id: 3 * nh_id + 3] = [0.5 * (Fp[0] + Fm[0]), 0.5 * (Fp[1] - Fm[1]), 0.5 * (Fp[2] + Fm[2])]
    rhs_ant[3 * nh_id: 3 * nh_id + 3] = [0.5 * (Fp[0] - Fm[0]), 0.5 * (Fp[1] + Fm[1]), 0.5 * (Fp[2] - Fm[2])]
    u_sym, _, _ = solve_mgcg(nx, ny_h, nz, Ke, E_half, fixed_sym, rhs_sym, tol=1e-9)
    u_ant, _, _ = solve_mgcg(nx, ny_h, nz, Ke, E_half, fixed_ant, rhs_ant, tol=1e-9)
    C_half_2 = 2.0 * (float(np.dot(rhs_sym, u_sym)) + float(np.dot(rhs_ant, u_ant)))
    ce_half = compute_ce(nx, ny_h, nz, Ke, u_sym) + compute_ce(nx, ny_h, nz, Ke, u_ant)
    ce_full_sym_avg = 0.5 * (ce_full[:, ny_h:, :] + ce_full[:, ny_h - 1::-1, :])
    err_C = abs(C_full - C_half_2) / abs(C_full)
    err_ce = np.linalg.norm(ce_half - ce_full_sym_avg) / np.linalg.norm(ce_full_sym_avg)
    print(f"[TEST 2] Sym+Antisym Half-Model vs Full 3D: rel_C_err={err_C:.2e}, rel_ce_err={err_ce:.2e}")
    assert err_C < 1e-7 and err_ce < 1e-6

    # 3. Verify Langelaar (2017) 3D AM Filter Adjoint vs Central Finite Differences (35/45/55 deg)
    nx_a, ny_a, nz_a = 6, 4, 8
    x_hat = 0.25 + 0.55 * rng.random((nx_a, ny_a, nz_a))
    base_mask = np.zeros((nx_a, ny_a, nz_a), dtype=np.uint8)
    base_mask[:, :, 0] = 1
    weights = rng.normal(0.0, 1.0, size=(nx_a, ny_a, nz_a))

    for ang in [35, 45, 55]:
        xi, Xi = langelaar_forward(x_hat, base_mask, mode_angle=ang)
        grad_adj = langelaar_adjoint(x_hat, xi, Xi, base_mask, weights, mode_angle=ang)
        eps_fd = 1e-7
        max_rel = 0.0
        grad_scale = max(float(np.max(np.abs(grad_adj))), 1.0)
        for _ in range(25):
            ii, jj, kk = rng.integers(0, nx_a), rng.integers(0, ny_a), rng.integers(0, nz_a)
            xp = x_hat.copy(); xp[ii, jj, kk] += eps_fd
            xm = x_hat.copy(); xm[ii, jj, kk] -= eps_fd
            xip, _ = langelaar_forward(xp, base_mask, mode_angle=ang)
            xim, _ = langelaar_forward(xm, base_mask, mode_angle=ang)
            fd = float(np.sum(weights * (xip - xim))) / (2.0 * eps_fd)
            ad = float(grad_adj[ii, jj, kk])
            rel = abs(fd - ad) / max(abs(fd), abs(ad), 1e-3 * grad_scale)
            max_rel = max(max_rel, rel)
        print(f"[TEST 3] Langelaar AM Adjoint vs Central FD (theta={ang} deg): max_rel_err={max_rel:.2e}")
        assert max_rel < 1e-5, f"AM Adjoint error for {ang} deg: {max_rel}"

    # 4. Benchmark on actual 32x12x152 humanoid lower-leg voxel grid
    from cad.domain_geometry import build_half_voxel_domain
    dom = build_half_voxel_domain(h_mm=3.0)
    Ke_leg = hex8_unit_stiffness(dom.h_mm * 1e-3, 0.33)
    E_leg = np.where(dom.case_a_solid, 69e9, 69e9 * 1e-6)
    ndof_leg = 3 * (dom.nx + 1) * (dom.ny_half + 1) * (dom.nz + 1)
    fixed_leg = np.zeros(ndof_leg, dtype=np.uint8)
    rhs_leg = np.zeros(ndof_leg, dtype=np.float64)
    # Symmetry plane j=0: u_y = 0
    for i in range(dom.nx + 1):
        for k in range(dom.nz + 1):
            nid = (i * (dom.ny_half + 1) + 0) * (dom.nz + 1) + k
            fixed_leg[3 * nid + 1] = 1
    # Fix knee bore nodes (r_knee <= 15.5 mm, y >= 12 mm)
    xn = dom.x0_mm + np.arange(dom.nx + 1) * dom.h_mm
    yn = dom.y0_mm + np.arange(dom.ny_half + 1) * dom.h_mm
    zn = dom.z0_mm + np.arange(dom.nz + 1) * dom.h_mm
    Xn, Yn, Zn = np.meshgrid(xn, yn, zn, indexing="ij")
    r_k = np.sqrt(Xn ** 2 + (Zn - 400.0) ** 2)
    r_a = np.sqrt(Xn ** 2 + Zn ** 2)
    k_nodes = np.argwhere((r_k <= 15.5) & (Yn >= 12.0) & (Yn <= 34.0))
    for i, j, k in k_nodes:
        nid = (i * (dom.ny_half + 1) + j) * (dom.nz + 1) + k
        fixed_leg[3 * nid: 3 * nid + 3] = 1
    a_nodes = np.argwhere((r_a <= 12.5) & (Yn >= 10.0) & (Yn <= 25.0))
    for i, j, k in a_nodes:
        nid = (i * (dom.ny_half + 1) + j) * (dom.nz + 1) + k
        rhs_leg[3 * nid + 0] = -187.25 / len(a_nodes)
        rhs_leg[3 * nid + 2] = +1034.75 / len(a_nodes)

    t0 = time.perf_counter()
    u_leg, it_leg, res_leg = solve_mgcg(dom.nx, dom.ny_half, dom.nz, Ke_leg, E_leg, fixed_leg, rhs_leg, max_iter=200, tol=1e-6)
    dt = time.perf_counter() - t0
    C_leg = 2.0 * float(np.dot(rhs_leg, u_leg))
    max_disp_mm = float(np.max(np.abs(u_leg))) * 1e3
    print(f"[TEST 4] 32x12x152 Shin MG-CG Benchmark ({ndof_leg:,} DOFs): "
          f"iters={it_leg}, rel_res={res_leg:.2e}, time={dt:.3f} s, C={C_leg:.4f} J, max|u|={max_disp_mm:.3f} mm")
    print("ALL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    _verify_all()
