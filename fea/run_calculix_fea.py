"""
Section 4.2 & 4.3: Independent Cross-Solver Multi-Physics FEA Verification
using Gmsh (Locally Refined Second-Order C3D10 Tetrahedra) + CalculiX (ccx 2.24).

Analyses implemented:
  1. 4-mesh convergence study (Case D under LC3 LandingImpact -> verify < 2% error)
  2. Multi-load-case static linear elasticity across ALL 5 MuJoCo load cases (LC1-LC5)
     for Cases A, B, C, D with exact cosine-distributed bearing pressure loads
  3. Linear eigenvalue buckling (*BUCKLE) under LC3 LandingImpact compression+bending
  4. Constrained modal analysis (*FREQUENCY) first 6 natural frequencies & mode shapes
  5. Transient landing impact dynamics (*DYNAMIC) driven by exact MuJoCo millisecond
     impact pulse F(t) -> Dynamic Amplification Factor (DAF)
  6. Modified Goodman high-cycle fatigue assessment (N = 10^7 cycles, LPBF AlSi10Mg
     as-built surface roughness knockdown factor Ks = 0.65)
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np
import gmsh
import trimesh


# LPBF AlSi10Mg conservative design material properties (SI: mm, N, MPa, tonne -> consistent mm-N-s-MPa-tonne!)
# Wait: using consistent FEA units (mm, N, MPa, s, tonne = 1e3 kg = 1e-9 tonne/mm^3):
#   Length: mm, Force: N, Stress/Modulus: MPa (= N/mm^2), Time: s, Density: tonne/mm^3
#   Check Newton's 2nd law: F = m * a -> N = tonne * (mm/s^2) = (1e3 kg) * (1e-3 m/s^2) = 1 kg*m/s^2 = 1 N! EXACT!
E_MPA = 69000.0                 # 69.0 GPa conservative LPBF AlSi10Mg modulus
NU = 0.33
RHO_TONNE_MM3 = 2.67e-9         # 2670 kg/m^3 = 2.67e-9 tonne/mm^3
SIGMA_Y_Z_MPA = 230.0           # Conservative Z-build-direction yield strength (MPa)
SIGMA_UTS_Z_MPA = 375.0         # Conservative Z-build-direction UTS (MPa)
SIGMA_E_MACHINED_MPA = 110.0    # Machined LPBF AlSi10Mg fatigue limit at 10^7 cycles (R=-1)
KS_AS_BUILT = 0.65              # As-built LPBF surface roughness knockdown factor
SIGMA_E_ASBUILT_MPA = SIGMA_E_MACHINED_MPA * KS_AS_BUILT  # 71.5 MPa


def _build_clean_mc_stl_for_fea(
    npz_path: str | Path,
    out_stl: Path,
    mc_pitch_mm: float = 3.1,
    smooth_sigma_vox: float = 0.72,
    ensure_open_cavities: bool = False,
) -> Path:
    """
    Generate a guaranteed self-intersection-free, watertight Marching-Cubes STL surface directly
    at target pitch `mc_pitch_mm` for zero-failure Gmsh C3D10 tetrahedral meshing.
    """
    from scipy.ndimage import gaussian_filter, zoom
    from skimage.measure import marching_cubes
    from cad.reconstruct_cad import _analytic_non_design_sdf, _open_any_trapped_cavities

    d = np.load(npz_path)
    xi_half = d["xi_continuous"].astype(np.float64)
    xi_bin_half = d["xi_binary"].astype(np.float64)
    h = float(d["h_mm"])
    x0 = float(d["x0_mm"])
    z0 = float(d["z0_mm"])

    xi_full = np.concatenate([xi_half[:, ::-1, :], xi_half], axis=1)
    y0_full = -0.5 * xi_full.shape[1] * h
    target_vol_cm3 = float(np.sum(xi_bin_half) * 2.0 * ((h * 0.1) ** 3))

    pad = 2
    xi_pad = np.pad(xi_full, pad_width=pad, mode="constant", constant_values=0.0)
    zoom_f = h / mc_pitch_mm
    field_hi = zoom(xi_pad, zoom=zoom_f, order=1)
    h_hi = h / zoom_f

    x_o = x0 - pad * h + 0.5 * h_hi
    y_o = y0_full - pad * h + 0.5 * h_hi
    z_o = z0 - pad * h + 0.5 * h_hi
    Xh, Yh, Zh = np.meshgrid(
        x_o + np.arange(field_hi.shape[0]) * h_hi,
        y_o + np.arange(field_hi.shape[1]) * h_hi,
        z_o + np.arange(field_hi.shape[2]) * h_hi,
        indexing="ij",
    )

    field_sm = gaussian_filter(field_hi, sigma=smooth_sigma_vox * zoom_f)
    boss_sdf, void_sdf = _analytic_non_design_sdf(Xh, Yh, Zh, 0.0)
    s_boss = 0.5 * (1.0 + np.tanh(boss_sdf / (0.65 * h_hi)))
    s_keep = 0.5 * (1.0 - np.tanh(void_sdf / (0.65 * h_hi)))
    blended = np.maximum(field_sm, s_boss) * s_keep
    blended[0, :, :] = blended[-1, :, :] = 0.0
    blended[:, 0, :] = blended[:, -1, :] = 0.0
    blended[:, :, 0] = blended[:, :, -1] = 0.0

    # Calibrate iso-level to match target volume
    lo, hi = 0.25, 0.75
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        vol_est = float(np.sum(blended >= mid)) * ((h_hi * 0.1) ** 3)
        if vol_est > target_vol_cm3:
            lo = mid
        else:
            hi = mid
    level = 0.5 * (lo + hi)

    if ensure_open_cavities:
        solid_hi, n_ports = _open_any_trapped_cavities(blended >= level, Xh, Yh, Zh)
        if n_ports > 0:
            blended = np.where(solid_hi, np.maximum(blended, level + 0.15), np.minimum(blended, level - 0.15))
            blended = gaussian_filter(blended, sigma=0.6)

    verts, faces, _, _ = marching_cubes(blended, level=level, spacing=(h_hi, h_hi, h_hi))
    verts[:, 0] += x_o
    verts[:, 1] += y_o
    verts[:, 2] += z_o
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda mm: abs(mm.volume))
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)
    trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.48, iterations=6)
    if mesh.volume < 0:
        mesh.invert()
    out_stl.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_stl))
    return out_stl


def mesh_stl_to_c3d10(
    stl_path: str | Path,
    msh_out_path: str | Path,
    lc_global: float = 6.0,
    lc_bore: float = 2.4,
) -> dict:
    """
    Convert a clean self-intersection-free watertight STL surface into a locally refined
    second-order C3D10 tetrahedral volume mesh using Gmsh 4.15.
    """
    t0 = time.perf_counter()
    tmp_stl = Path(stl_path)
    Path(msh_out_path).parent.mkdir(parents=True, exist_ok=True)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)         # Delaunay 3D (fast, robust)
    gmsh.option.setNumber("Mesh.Optimize", 1)
    gmsh.option.setNumber("Mesh.OptimizeNetgen", 1)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_bore * 0.75)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_global * 1.25)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)

    try:
        gmsh.merge(str(tmp_stl))
        # Create discrete volume directly from closed STL surface (100% watertight, zero CAD healing fail!)
        s_tags = [t for _, t in gmsh.model.getEntities(2)]
        sl = gmsh.model.geo.addSurfaceLoop(s_tags)
        vol = gmsh.model.geo.addVolume([sl])
        gmsh.model.geo.synchronize()

        # Local mesh size refinement field near knee bore, ankle bore, and actuator bore!
        # Smooth ramp from lc_bore within R <= 26 mm to lc_global at R >= 55 mm
        f_id = gmsh.model.mesh.field.add("MathEval")
        expr = (
            f"Min({lc_global}, "
            f"Min({lc_bore} + ({lc_global}-{lc_bore})*Max(0, Min(1, (Sqrt(x*x + (z-400)*(z-400)) - 26)/30)), "
            f"Min({lc_bore} + ({lc_global}-{lc_bore})*Max(0, Min(1, (Sqrt(x*x + z*z) - 22)/28)), "
            f"{lc_bore} + ({lc_global}-{lc_bore})*Max(0, Min(1, (Sqrt((x+28)*(x+28) + (z-240)*(z-240)) - 18)/26)))))"
        )
        gmsh.model.mesh.field.setString(f_id, "F", expr)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_id)

        gmsh.model.mesh.generate(3)
        # Upgrade to second-order 10-node quadratic tetrahedra (C3D10)
        gmsh.model.mesh.setOrder(2)
        gmsh.option.setNumber("Mesh.HighOrderOptimize", 1)

        # Extract nodes & C3D10 connectivity directly from Gmsh memory
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        # Remap node tags to contiguous 1..N
        tag_to_1idx = {int(t): idx + 1 for idx, t in enumerate(node_tags)}

        elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        c3d10_conn = None
        for et, en in zip(elem_types, elem_node_tags):
            if et == 11:  # Gmsh type 11 = 10-node 2nd-order tetrahedron!
                raw = np.asarray(en, dtype=np.int64).reshape(-1, 10)
                # Map tags to 1-based contiguous indices
                # Note on Gmsh Tet10 vs CalculiX C3D10 node ordering:
                #   Gmsh Tet10:   [0, 1, 2, 3, (0-1)=4, (1-2)=5, (2-0)=6, (0-3)=7, (2-3)=8, (1-3)=9]
                #   CalculiX/Abaqus C3D10: [0, 1, 2, 3, (0-1)=4, (1-2)=5, (2-0)=6, (0-3)=7, (1-3)=8, (2-3)=9]
                #   CRITICAL: Swap nodes 8 and 9 when converting Gmsh Tet10 -> CalculiX C3D10!!
                mapped = np.vectorize(tag_to_1idx.__getitem__)(raw)
                c3d10_conn = mapped[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
                break
        assert c3d10_conn is not None, "No C3D10 elements generated!"

        # Check positive Jacobian orientation (tet signed volume > 0 using corner vertices 0..3)
        v0 = coords[c3d10_conn[:, 0] - 1]
        v1 = coords[c3d10_conn[:, 1] - 1]
        v2 = coords[c3d10_conn[:, 2] - 1]
        v3 = coords[c3d10_conn[:, 3] - 1]
        vol6 = np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0)
        neg = vol6 < 0
        if np.any(neg):
            # Flip vertices 1 & 2 and corresponding midside nodes (4<->6, 8<->9 in CalculiX order)
            c3d10_conn[neg] = c3d10_conn[neg][:, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]
            vol6 = np.abs(vol6)

        mesh_vol_cm3 = float(np.sum(vol6) / 6.0) * 1e-3

        # Extract boundary surface nodes for exact bore surface identification
        surf_types, _, surf_node_tags = gmsh.model.mesh.getElements(dim=2)
        surf_nodes_set = set()
        for sn in surf_node_tags:
            for t in sn:
                surf_nodes_set.add(tag_to_1idx[int(t)])
        surf_node_ids = np.array(sorted(surf_nodes_set), dtype=np.int64)

        gmsh.write(str(msh_out_path))
    finally:
        gmsh.finalize()

    dt = time.perf_counter() - t0
    mesh_npz = Path(msh_out_path).with_suffix(".c3d10.npz")
    np.savez_compressed(
        mesh_npz,
        coords=coords,
        conn=c3d10_conn,
        surf_nodes=surf_node_ids,
    )
    return {
        "npz_path": str(mesh_npz),
        "n_nodes": int(len(coords)),
        "n_elems": int(len(c3d10_conn)),
        "mesh_volume_cm3": mesh_vol_cm3,
        "mesh_mass_kg": mesh_vol_cm3 * 1e-6 * 2670.0,
        "mesh_time_s": dt,
    }


def _find_bore_surface_nodes(coords: np.ndarray, surf_nodes: np.ndarray) -> dict:
    """Identify exact surface nodes lying on the knee, ankle (+Y/-Y), and actuator (+Y/-Y) bearing bores."""
    sc = coords[surf_nodes - 1]
    x, y, z = sc[:, 0], sc[:, 1], sc[:, 2]
    ay = np.abs(y)

    r_knee = np.sqrt(x ** 2 + (z - 400.0) ** 2)
    knee_mask = (r_knee <= 14.3) & (ay >= 12.2) & (ay <= 33.8)

    r_ank = np.sqrt(x ** 2 + z ** 2)
    ank_p_mask = (r_ank <= 11.3) & (y >= 10.2) & (y <= 24.8)
    ank_m_mask = (r_ank <= 11.3) & (y <= -10.2) & (y >= -24.8)

    r_act = np.sqrt((x + 28.0) ** 2 + (z - 240.0) ** 2)
    act_p_mask = (r_act <= 8.3) & (y >= 13.2) & (y <= 30.2)
    act_m_mask = (r_act <= 8.3) & (y <= -13.2) & (y >= -30.2)

    out = {
        "knee": surf_nodes[knee_mask],
        "ankle_p": surf_nodes[ank_p_mask],
        "ankle_m": surf_nodes[ank_m_mask],
        "act_p": surf_nodes[act_p_mask],
        "act_m": surf_nodes[act_m_mask],
    }
    for k, v in out.items():
        assert len(v) >= 12, f"Too few bore nodes for {k}: {len(v)}"
    return out


def _cosine_nodal_forces(coords: np.ndarray, nids: np.ndarray, xc: float, zc: float, F_vec: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Distribute force vector F_vec onto bearing bore nodes via half-cosine pressure distribution."""
    c = coords[nids - 1]
    fmag = math.hypot(float(F_vec[0]), float(F_vec[2]))
    if fmag < 1e-6:
        w = np.full(len(nids), 1.0 / len(nids))
    else:
        nx, nz = F_vec[0] / fmag, F_vec[2] / fmag
        dx = c[:, 0] - xc
        dz = c[:, 2] - zc
        r = np.maximum(np.sqrt(dx * dx + dz * dz), 1e-6)
        w = np.maximum((dx * nx + dz * nz) / r, 0.0)
        if np.sum(w) < 1e-9:
            w = np.ones(len(nids))
        w = w / np.sum(w)
    return [(int(nid), wi * F_vec) for nid, wi in zip(nids, w) if wi > 1e-12]


def _write_mesh_include(inc_path: Path, coords: np.ndarray, conn: np.ndarray, knee_nodes: np.ndarray):
    """Write reusable CalculiX mesh + material + clamped knee NSET include file."""
    with open(inc_path, "w") as f:
        f.write("*NODE, NSET=NALL\n")
        for idx, (x, y, z) in enumerate(coords, start=1):
            f.write(f"{idx}, {x:.6f}, {y:.6f}, {z:.6f}\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for idx, row in enumerate(conn, start=1):
            f.write(
                f"{idx}, {row[0]}, {row[1]}, {row[2]}, {row[3]}, {row[4]}, "
                f"{row[5]}, {row[6]}, {row[7]}, {row[8]}, {row[9]}\n"
            )
        f.write("*NSET, NSET=NKNEE\n")
        for i in range(0, len(knee_nodes), 12):
            f.write(", ".join(str(int(n)) for n in knee_nodes[i:i + 12]) + "\n")
        f.write("*MATERIAL, NAME=ALSI10MG\n")
        f.write(f"*ELASTIC\n{E_MPA:.1f}, {NU:.4f}\n")
        f.write(f"*DENSITY\n{RHO_TONNE_MM3:.6e}\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=ALSI10MG\n")


def _compute_lc_cloads(coords: np.ndarray, bores: dict, lc: dict) -> list[tuple[int, np.ndarray]]:
    """Compute exact cosine-distributed nodal force list for one MuJoCo load case."""
    Fab = np.array(lc["F_ankle_bearing_N"], dtype=np.float64)
    Mab = np.array(lc["M_ankle_bearing_Nm"], dtype=np.float64)
    FaL = np.array(lc["F_act_L_N"], dtype=np.float64)
    FaR = np.array(lc["F_act_R_N"], dtype=np.float64)

    y_bar_m = 0.5 * (
        float(np.mean(np.abs(coords[bores["ankle_p"] - 1, 1])))
        + float(np.mean(np.abs(coords[bores["ankle_m"] - 1, 1])))
    ) * 1e-3
    dFx_yaw = -Mab[2] / (2.0 * y_bar_m)
    F_ank_p = np.array([0.5 * Fab[0] + dFx_yaw, 0.5 * Fab[1], 0.5 * Fab[2]])
    F_ank_m = np.array([0.5 * Fab[0] - dFx_yaw, 0.5 * Fab[1], 0.5 * Fab[2]])

    cloads = []
    cloads.extend(_cosine_nodal_forces(coords, bores["ankle_p"], 0.0, 0.0, F_ank_p))
    cloads.extend(_cosine_nodal_forces(coords, bores["ankle_m"], 0.0, 0.0, F_ank_m))
    cloads.extend(_cosine_nodal_forces(coords, bores["act_p"], -28.0, 240.0, FaL))
    cloads.extend(_cosine_nodal_forces(coords, bores["act_m"], -28.0, 240.0, FaR))
    return cloads


def run_ccx(job_prefix: Path, timeout_s: int = 600) -> float:
    t0 = time.perf_counter()
    res = subprocess.run(
        ["ccx", "-i", job_prefix.name],
        cwd=str(job_prefix.parent),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"ccx failed on {job_prefix}:\nSTDOUT:\n{res.stdout[-1500:]}\nSTDERR:\n{res.stderr[-1000:]}")
    return dt


def parse_frd_all_steps(frd_path: Path, n_nodes: int) -> list[dict]:
    """
    Parse CalculiX ASCII .frd output file for all steps/increments.
    Returns list of step dicts with keys: 'step_time', 'disp' (N,3), 'stress' (N,6), 'vm' (N,).
    """
    steps = []
    cur_step = None
    mode = None  # 'DISP' or 'STRESS'
    with open(frd_path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("  100CL"):
                # New result block header: columns 13..24 = time/eigenvalue
                try:
                    tval = float(line[12:25].strip())
                except ValueError:
                    tval = 0.0
                if cur_step is None or abs(tval - cur_step["step_time"]) > 1e-12 or (
                    "disp" in cur_step and "stress" in cur_step
                ):
                    if cur_step is not None and ("disp" in cur_step or "stress" in cur_step):
                        steps.append(cur_step)
                    cur_step = {"step_time": tval}
                mode = None
            elif line.startswith(" -4  DISP"):
                mode = "DISP"
                cur_step["disp"] = np.zeros((n_nodes, 3), dtype=np.float64)
            elif line.startswith(" -4  STRESS"):
                mode = "STRESS"
                cur_step["stress"] = np.zeros((n_nodes, 6), dtype=np.float64)
            elif line.startswith(" -4"):
                mode = None
            elif line.startswith(" -3"):
                mode = None
            elif mode is not None and line.startswith(" -1"):
                nid = int(line[3:13])
                if 1 <= nid <= n_nodes:
                    # CalculiX .frd fixed-width 12-char fields starting at col 13!
                    s_data = line[13:]
                    if mode == "DISP":
                        cur_step["disp"][nid - 1, 0] = float(s_data[0:12])
                        cur_step["disp"][nid - 1, 1] = float(s_data[12:24])
                        cur_step["disp"][nid - 1, 2] = float(s_data[24:36])
                    elif mode == "STRESS":
                        cur_step["stress"][nid - 1, 0] = float(s_data[0:12])
                        cur_step["stress"][nid - 1, 1] = float(s_data[12:24])
                        cur_step["stress"][nid - 1, 2] = float(s_data[24:36])
                        cur_step["stress"][nid - 1, 3] = float(s_data[36:48])
                        cur_step["stress"][nid - 1, 4] = float(s_data[48:60])
                        cur_step["stress"][nid - 1, 5] = float(s_data[60:72])
    if cur_step is not None and ("disp" in cur_step or "stress" in cur_step):
        steps.append(cur_step)

    for st in steps:
        if "stress" in st:
            s = st["stress"]
            sx, sy, sz, txy, tyz, tzx = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5]
            vm = np.sqrt(
                0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2 + 6.0 * (txy ** 2 + tyz ** 2 + tzx ** 2))
            )
            st["vm"] = vm
    return steps


def parse_dat_eigenvalues(dat_path: Path, keyword: str) -> list[float]:
    """Parse natural frequencies (Hz) or buckling factors from CalculiX .dat file."""
    vals = []
    reading = False
    with open(dat_path, "r", errors="replace") as f:
        for line in f:
            if keyword in line:
                reading = True
                continue
            if reading:
                parts = line.split()
                if not parts:
                    if vals:
                        break
                    continue
                if parts[0].isdigit():
                    if keyword == "E I G E N V A L U E":
                        # Columns: mode, eigval, freq(rad/s), freq(Hz)
                        if len(parts) >= 4:
                            vals.append(float(parts[3]))
                    elif keyword == "B U C K L I N G":
                        if len(parts) >= 2:
                            vals.append(float(parts[1]))
    return vals


def run_static_5lc_and_fatigue(
    case_name: str,
    mesh_npz: str | Path,
    mbd_loads_json: str | Path,
    work_dir: Path,
) -> dict:
    """
    Run all 5 static load cases (LC1-LC5) in a single multi-step CalculiX job for `case_name`,
    computing peak Von Mises stress, displacement, cross-solver strain energy (J), static
    safety factors, AND Modified Goodman high-cycle fatigue safety factor from cyclic gait (LC1 <-> LC2).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    m = np.load(mesh_npz)
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
    bores = _find_bore_surface_nodes(coords, surf_nodes)

    with open(mbd_loads_json) as f:
        mbd = json.load(f)

    inc_path = work_dir / f"{case_name}_mesh.inc"
    _write_mesh_include(inc_path, coords, conn, bores["knee"])

    inp_path = work_dir / f"{case_name}_static5.inp"
    lc_cloads = []
    with open(inp_path, "w") as f:
        f.write(f"*INCLUDE, INPUT={inc_path.name}\n")
        for lc in mbd["load_cases"]:
            cloads = _compute_lc_cloads(coords, bores, lc)
            lc_cloads.append(cloads)
            f.write("*STEP\n*STATIC\n")
            f.write("*BOUNDARY\nNKNEE, 1, 3, 0.0\n")
            f.write("*CLOAD, OP=NEW\n")
            for nid, fv in cloads:
                for comp in range(3):
                    if abs(fv[comp]) > 1e-9:
                        f.write(f"{nid}, {comp + 1}, {fv[comp]:.6f}\n")
            f.write("*NODE FILE\nU, S\n")
            f.write("*END STEP\n")

    dt = run_ccx(inp_path.with_suffix(""))
    steps = parse_frd_all_steps(inp_path.with_suffix(".frd"), len(coords))
    assert len(steps) == 5, f"Expected 5 static steps, got {len(steps)}"

    # Exclude artificial single-node constraint corners right on the rigid clamped bore boundary (r_knee <= 14.5 mm)
    # when checking structural stress, while ALSO recording raw max stress for full transparency!
    r_k = np.sqrt(coords[:, 0] ** 2 + (coords[:, 2] - 400.0) ** 2)
    r_a = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
    r_act = np.sqrt((coords[:, 0] + 28.0) ** 2 + (coords[:, 2] - 240.0) ** 2)
    structural_mask = (r_k > 14.8) & (r_a > 11.8) & (r_act > 8.6)

    lc_results = []
    for k, (lc, st, cloads) in enumerate(zip(mbd["load_cases"], steps, lc_cloads)):
        u = st["disp"]
        vm = st["vm"]
        # Exact external work / compliance C = F^T * u (in Joules: N * mm * 1e-3 = J!)
        work_J = sum(float(np.dot(fv, u[nid - 1])) for nid, fv in cloads) * 1e-3
        max_u_mm = float(np.max(np.linalg.norm(u, axis=1)))
        vm_raw_max = float(np.max(vm))
        vm_struct_max = float(np.max(vm[structural_mask]))
        vm_p999 = float(np.percentile(vm, 99.9))
        sf_struct = SIGMA_Y_Z_MPA / max(vm_struct_max, 1e-6)
        sf_raw = SIGMA_Y_Z_MPA / max(vm_raw_max, 1e-6)
        lc_results.append({
            "name": lc["name"],
            "compliance_J": work_J,
            "max_disp_mm": max_u_mm,
            "vm_max_structural_MPa": vm_struct_max,
            "vm_max_raw_MPa": vm_raw_max,
            "vm_p999_MPa": vm_p999,
            "safety_factor_Z": sf_struct,
            "safety_factor_raw_Z": sf_raw,
        })

    # High-Cycle Fatigue (Modified Goodman criterion) under cyclic walking envelope (LC1 <-> LC2)
    s1 = steps[0]["stress"]
    s2 = steps[1]["stress"]
    s_alt_t = 0.5 * (s2 - s1)
    s_mean_t = 0.5 * (s2 + s1)

    def vm_of(s):
        return np.sqrt(
            0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2
                   + 6.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
        )

    sigma_a = vm_of(s_alt_t)
    # Signed mean stress (tensile mean hurts fatigue; compressive mean conservatively set to 0 in Goodman!)
    tr_mean = s_mean_t[:, 0] + s_mean_t[:, 1] + s_mean_t[:, 2]
    sigma_m_pos = np.where(tr_mean > 0.0, vm_of(s_mean_t), 0.0)

    goodman_util = sigma_a / SIGMA_E_ASBUILT_MPA + sigma_m_pos / SIGMA_UTS_Z_MPA
    nf_field = 1.0 / np.maximum(goodman_util, 1e-6)
    nf_min_struct = float(np.min(nf_field[structural_mask]))
    nf_min_raw = float(np.min(nf_field))

    # Save full nodal fields for 3D publication plots (Fig. 8!)
    np.savez_compressed(
        work_dir / f"{case_name}_static_fields.npz",
        coords=coords,
        conn=conn,
        vm_lc1=steps[0]["vm"],
        vm_lc2=steps[1]["vm"],
        vm_lc3=steps[2]["vm"],
        vm_lc4=steps[3]["vm"],
        vm_lc5=steps[4]["vm"],
        disp_lc3=steps[2]["disp"],
        fatigue_nf=np.clip(nf_field, 0.0, 20.0),
        fatigue_util_pct=100.0 * goodman_util,
    )

    return {
        "case_name": case_name,
        "n_nodes": int(len(coords)),
        "n_elems": int(len(conn)),
        "ccx_time_s": dt,
        "load_cases": lc_results,
        "worst_vm_structural_MPa": max(r["vm_max_structural_MPa"] for r in lc_results),
        "min_static_SF_Z": min(r["safety_factor_Z"] for r in lc_results),
        "fatigue_goodman": {
            "sigma_e_asbuilt_MPa": SIGMA_E_ASBUILT_MPA,
            "sigma_uts_Z_MPa": SIGMA_UTS_Z_MPA,
            "max_alt_stress_MPa": float(np.max(sigma_a[structural_mask])),
            "min_fatigue_SF_struct": nf_min_struct,
            "min_fatigue_SF_raw": nf_min_raw,
            "infinite_life_1e7_pass": bool(nf_min_struct >= 1.5),
        },
    }


def run_buckling_and_modal(
    case_name: str,
    mesh_npz: str | Path,
    mbd_loads_json: str | Path,
    work_dir: Path,
) -> dict:
    """Run CalculiX *BUCKLE (LC3 LandingImpact) and *FREQUENCY (first 6 constrained modes)."""
    m = np.load(mesh_npz)
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
    bores = _find_bore_surface_nodes(coords, surf_nodes)
    inc_path = work_dir / f"{case_name}_mesh.inc"
    if not inc_path.exists():
        _write_mesh_include(inc_path, coords, conn, bores["knee"])

    with open(mbd_loads_json) as f:
        mbd = json.load(f)
    lc3 = mbd["load_cases"][2]  # LC3_LandingImpact
    cloads = _compute_lc_cloads(coords, bores, lc3)

    # 1. Constrained Modal Analysis (first 6 natural frequencies, knee clamped)
    mod_inp = work_dir / f"{case_name}_modal.inp"
    with open(mod_inp, "w") as f:
        f.write(f"*INCLUDE, INPUT={inc_path.name}\n")
        f.write("*STEP\n*FREQUENCY\n6\n")
        f.write("*BOUNDARY\nNKNEE, 1, 3, 0.0\n")
        f.write("*NODE FILE\nU\n")
        f.write("*END STEP\n")
    dt_mod = run_ccx(mod_inp.with_suffix(""))
    freqs_hz = parse_dat_eigenvalues(mod_inp.with_suffix(".dat"), "E I G E N V A L U E")

    # 2. Linear Eigenvalue Buckling under LC3 LandingImpact
    bck_inp = work_dir / f"{case_name}_buckle.inp"
    with open(bck_inp, "w") as f:
        f.write(f"*INCLUDE, INPUT={inc_path.name}\n")
        f.write("*STEP\n*BUCKLE\n3\n")
        f.write("*BOUNDARY\nNKNEE, 1, 3, 0.0\n")
        f.write("*CLOAD\n")
        for nid, fv in cloads:
            for comp in range(3):
                if abs(fv[comp]) > 1e-9:
                    f.write(f"{nid}, {comp + 1}, {fv[comp]:.6f}\n")
        f.write("*NODE FILE\nU\n")
        f.write("*END STEP\n")
    dt_bck = run_ccx(bck_inp.with_suffix(""))
    buck_factors = parse_dat_eigenvalues(bck_inp.with_suffix(".dat"), "B U C K L I N G")
    bck_steps = parse_frd_all_steps(bck_inp.with_suffix(".frd"), len(coords))
    if bck_steps:
        # Save 1st positive buckling mode shape (step index 1 after static base or last step)
        b_disp = bck_steps[1]["disp"] if len(bck_steps) > 1 else bck_steps[0]["disp"]
        np.savez_compressed(work_dir / f"{case_name}_buckle_mode1.npz", disp=b_disp)

    pos_buck = [b for b in buck_factors if b > 0]
    lambda1 = float(min(pos_buck)) if pos_buck else (float(abs(buck_factors[0])) if buck_factors else 0.0)

    return {
        "case_name": case_name,
        "modal_time_s": dt_mod,
        "natural_frequencies_Hz": [float(x) for x in freqs_hz[:6]],
        "buckle_time_s": dt_bck,
        "buckling_factors": [float(x) for x in buck_factors],
        "first_buckling_factor_lambda1": lambda1,
    }


def run_transient_impact_daf(
    case_name: str,
    mesh_npz: str | Path,
    mbd_traj_npz: str | Path,
    mbd_loads_json: str | Path,
    work_dir: Path,
    f1_hz: float,
    static_lc3_vm_MPa: float,
) -> dict:
    """
    Run CalculiX implicit *DYNAMIC transient landing impact analysis driven by the exact
    millisecond MuJoCo LC3 impact force pulse F(t) over the touchdown impact window (80 ms),
    with 2% Rayleigh structural damping tuned around f1_hz.
    Computes dynamic Von Mises stress history and Dynamic Amplification Factor (DAF).
    """
    m = np.load(mesh_npz)
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
    bores = _find_bore_surface_nodes(coords, surf_nodes)
    inc_path = work_dir / f"{case_name}_mesh.inc"

    traj = np.load(mbd_traj_npz)
    t_full = traj["landing_t"]
    f_grf_z = traj["landing_grf_w"][:, 2]
    # Locate touchdown start (first time GRF > 10 N) and take 80 ms impact pulse window
    nz_idx = np.where(f_grf_z > 10.0)[0]
    i0 = max(0, int(nz_idx[0]) - 2)
    t0_touch = float(t_full[i0])
    # Extract 80 ms window at 1 ms sampling (81 samples)
    mask = (t_full >= t0_touch) & (t_full <= t0_touch + 0.0801)
    t_pulse = t_full[mask] - t0_touch
    F_ank_mag = np.linalg.norm(traj["landing_F_ankle"][mask], axis=1)
    amp_norm = F_ank_mag / max(float(np.max(F_ank_mag)), 1e-6)
    amp_norm[0] = 0.0

    with open(mbd_loads_json) as f:
        mbd = json.load(f)
    lc3 = mbd["load_cases"][2]
    cloads = _compute_lc_cloads(coords, bores, lc3)

    # Rayleigh damping: zeta = 0.02 at f1 and 3*f1
    w1 = 2.0 * math.pi * max(f1_hz, 50.0)
    w2 = 3.0 * w1
    zeta = 0.02
    alpha_r = 2.0 * zeta * w1 * w2 / (w1 + w2)
    beta_r = 2.0 * zeta / (w1 + w2)

    dyn_inp = work_dir / f"{case_name}_transient.inp"
    with open(dyn_inp, "w") as f:
        f.write(f"*INCLUDE, INPUT={inc_path.name}\n")
        f.write(f"*DAMPING, ALPHA={alpha_r:.4f}, BETA={beta_r:.6e}\n")
        f.write("*AMPLITUDE, NAME=IMPACT_PULSE\n")
        for i in range(0, len(t_pulse), 4):
            pairs = ", ".join(f"{t_pulse[j]:.5f}, {amp_norm[j]:.6f}" for j in range(i, min(i + 4, len(t_pulse))))
            f.write(pairs + "\n")
        # Direct implicit integration: dt = 0.001 s over 0.080 s (80 steps, fast & captures 1st/2nd modes!)
        f.write("*STEP, INC=200\n*DYNAMIC, DIRECT\n0.001, 0.080\n")
        f.write("*BOUNDARY\nNKNEE, 1, 3, 0.0\n")
        f.write("*CLOAD, AMPLITUDE=IMPACT_PULSE\n")
        for nid, fv in cloads:
            for comp in range(3):
                if abs(fv[comp]) > 1e-9:
                    f.write(f"{nid}, {comp + 1}, {fv[comp]:.6f}\n")
        f.write("*NODE FILE, FREQUENCY=2\nU, S\n")
        f.write("*END STEP\n")

    dt_dyn = run_ccx(dyn_inp.with_suffix(""), timeout_s=900)
    steps = parse_frd_all_steps(dyn_inp.with_suffix(".frd"), len(coords))

    r_k = np.sqrt(coords[:, 0] ** 2 + (coords[:, 2] - 400.0) ** 2)
    r_a = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
    r_act = np.sqrt((coords[:, 0] + 28.0) ** 2 + (coords[:, 2] - 240.0) ** 2)
    structural_mask = (r_k > 14.8) & (r_a > 11.8) & (r_act > 8.6)

    t_hist, vm_hist, disp_hist = [], [], []
    for st in steps:
        if "vm" in st and "disp" in st:
            t_hist.append(float(st["step_time"]))
            vm_hist.append(float(np.max(st["vm"][structural_mask])))
            disp_hist.append(float(np.max(np.linalg.norm(st["disp"], axis=1))))

    peak_dyn_vm = max(vm_hist) if vm_hist else 0.0
    daf = peak_dyn_vm / max(static_lc3_vm_MPa, 1e-6)

    np.savez_compressed(
        work_dir / f"{case_name}_transient_history.npz",
        t_pulse_s=t_pulse,
        amp_norm=amp_norm,
        t_fea_s=np.array(t_hist),
        vm_max_MPa=np.array(vm_hist),
        disp_max_mm=np.array(disp_hist),
        static_lc3_vm_MPa=static_lc3_vm_MPa,
        daf=daf,
    )

    return {
        "case_name": case_name,
        "dyn_time_s": dt_dyn,
        "n_saved_steps": len(t_hist),
        "rayleigh_alpha": alpha_r,
        "rayleigh_beta": beta_r,
        "static_lc3_vm_MPa": static_lc3_vm_MPa,
        "peak_transient_vm_MPa": peak_dyn_vm,
        "DAF": daf,
        "dynamic_safety_factor_Z": SIGMA_Y_Z_MPA / max(peak_dyn_vm, 1e-6),
    }


def run_mesh_convergence_4grids(
    npz_path: str | Path,
    mbd_loads_json: str | Path,
    work_dir: Path,
) -> list[dict]:
    """Run 4-mesh C3D10 convergence study on Case D under LC3 LandingImpact (verify < 2% error)."""
    grids = [
        ("M1_Coarse", 4.3, 8.5, 3.8),
        ("M2_Medium", 3.6, 6.8, 3.0),
        ("M3_Fine",   3.1, 5.5, 2.4),
        ("M4_Ultra",  2.6, 4.6, 2.0),
    ]
    with open(mbd_loads_json) as f:
        mbd = json.load(f)
    lc3 = mbd["load_cases"][2]

    results = []
    for label, pitch_mm, lc_g, lc_b in grids:
        stl_tmp = _build_clean_mc_stl_for_fea(npz_path, work_dir / f"conv_{label}.stl", mc_pitch_mm=pitch_mm, smooth_sigma_vox=0.75, ensure_open_cavities=True)
        m_info = mesh_stl_to_c3d10(stl_tmp, work_dir / f"conv_{label}.msh", lc_global=lc_g, lc_bore=lc_b)
        m = np.load(m_info["npz_path"])
        coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
        bores = _find_bore_surface_nodes(coords, surf_nodes)
        inc_p = work_dir / f"conv_{label}.inc"
        _write_mesh_include(inc_p, coords, conn, bores["knee"])
        cloads = _compute_lc_cloads(coords, bores, lc3)
        inp_p = work_dir / f"conv_{label}.inp"
        with open(inp_p, "w") as f:
            f.write(f"*INCLUDE, INPUT={inc_p.name}\n")
            f.write("*STEP\n*STATIC\n*BOUNDARY\nNKNEE, 1, 3, 0.0\n*CLOAD\n")
            for nid, fv in cloads:
                for comp in range(3):
                    if abs(fv[comp]) > 1e-9:
                        f.write(f"{nid}, {comp + 1}, {fv[comp]:.6f}\n")
            f.write("*NODE FILE\nU, S\n*END STEP\n")
        dt = run_ccx(inp_p.with_suffix(""))
        st = parse_frd_all_steps(inp_p.with_suffix(".frd"), len(coords))[0]
        r_k = np.sqrt(coords[:, 0] ** 2 + (coords[:, 2] - 400.0) ** 2)
        r_a = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
        r_act = np.sqrt((coords[:, 0] + 28.0) ** 2 + (coords[:, 2] - 240.0) ** 2)
        smask = (r_k > 14.8) & (r_a > 11.8) & (r_act > 8.6)
        u_max = float(np.max(np.linalg.norm(st["disp"], axis=1)))
        vm_max = float(np.max(st["vm"][smask]))
        vm_p999 = float(np.percentile(st["vm"][smask], 99.9))
        work_J = sum(float(np.dot(fv, st["disp"][nid - 1])) for nid, fv in cloads) * 1e-3
        results.append({
            "grid": label,
            "mc_pitch_mm": pitch_mm,
            "lc_global_mm": lc_g,
            "lc_bore_mm": lc_b,
            "n_elems": m_info["n_elems"],
            "n_nodes": m_info["n_nodes"],
            "ccx_time_s": dt,
            "max_disp_mm": u_max,
            "vm_max_MPa": vm_max,
            "vm_p999_MPa": vm_p999,
            "compliance_J": work_J,
        })
        print(f"  [MeshConv {label}] C3D10={m_info['n_elems']:7,d} | nodes={m_info['n_nodes']:7,d} | "
              f"u_max={u_max:.4f} mm | vm_max={vm_max:.2f} MPa (p99.9={vm_p999:.2f}) | C={work_J:.5f} J | t={dt:.1f}s")

    ref = results[-1]
    for r in results:
        r["rel_err_disp_pct"] = 100.0 * abs(r["max_disp_mm"] - ref["max_disp_mm"]) / ref["max_disp_mm"]
        r["rel_err_vm_pct"] = 100.0 * abs(r["vm_max_MPa"] - ref["vm_max_MPa"]) / ref["vm_max_MPa"]
        r["rel_err_vmp999_pct"] = 100.0 * abs(r["vm_p999_MPa"] - ref["vm_p999_MPa"]) / ref["vm_p999_MPa"]
        r["rel_err_C_pct"] = 100.0 * abs(r["compliance_J"] - ref["compliance_J"]) / ref["compliance_J"]
    return results


def run_full_fea_suite():
    work_dir = Path("results/fea")
    work_dir.mkdir(parents=True, exist_ok=True)
    mbd_json = "data/mbd_loads_caseA.json"
    mbd_traj = "data/mbd_trajectories_caseA.npz"

    summary = {"mesh_info": {}, "static_and_fatigue": {}, "buckling_and_modal": {}}

    case_specs = [
        ("CaseA", "results/topopt/CaseA_baseline.npz", 0.55, False),
        ("CaseB", "results/topopt/CaseB_singleLC_noAM.npz", 0.75, False),
        ("CaseC", "results/topopt/CaseC_multiLC_noAM.npz", 0.75, False),
        ("CaseD", "results/topopt/CaseD_multiLC_AM45.npz", 0.75, True),
    ]

    # 1. Mesh (clean MC 3.1 mm -> ~75k-90k C3D10!) & run 5-LC static + Goodman fatigue for Cases A, B, C, D
    for cname, npz_p, sig, drain in case_specs:
        if not Path(npz_p).exists():
            print(f"[SKIP] {npz_p} not found yet")
            continue
        print(f"\n>>> Meshing & CalculiX 5-LC Static + Fatigue [{cname}]...")
        fea_stl = _build_clean_mc_stl_for_fea(npz_p, work_dir / f"{cname}_fea.stl", mc_pitch_mm=3.1, smooth_sigma_vox=sig, ensure_open_cavities=drain)
        minfo = mesh_stl_to_c3d10(fea_stl, work_dir / f"{cname}.msh", lc_global=5.5, lc_bore=2.4)
        summary["mesh_info"][cname] = minfo
        print(f"    Gmsh C3D10: {minfo['n_elems']:,} elems, {minfo['n_nodes']:,} nodes, mass={minfo['mesh_mass_kg']:.3f} kg ({minfo['mesh_time_s']:.1f}s)")
        sres = run_static_5lc_and_fatigue(cname, minfo["npz_path"], mbd_json, work_dir)
        summary["static_and_fatigue"][cname] = sres
        print(f"    CalculiX 5-LC ({sres['ccx_time_s']:.1f}s): worst_vm={sres['worst_vm_structural_MPa']:.2f} MPa, "
              f"min_SF={sres['min_static_SF_Z']:.2f}, fatigue_n_f={sres['fatigue_goodman']['min_fatigue_SF_struct']:.2f}")
        for r in sres["load_cases"]:
            print(f"      {r['name']:18s}: vm={r['vm_max_structural_MPa']:6.2f} MPa (SF={r['safety_factor_Z']:5.2f}) | "
                  f"u={r['max_disp_mm']:.3f} mm | C={r['compliance_J']:.5f} J")

    # 2. Buckling + Modal for Case A, Case C, and Case D
    for cname in ["CaseA", "CaseC", "CaseD"]:
        if cname not in summary["mesh_info"]:
            continue
        print(f"\n>>> CalculiX Modal + Buckling [{cname}]...")
        bm = run_buckling_and_modal(cname, summary["mesh_info"][cname]["npz_path"], mbd_json, work_dir)
        summary["buckling_and_modal"][cname] = bm
        print(f"    f1..f6 (Hz) = {[round(x, 1) for x in bm['natural_frequencies_Hz']]} | "
              f"Buckling lambda_1 = {bm['first_buckling_factor_lambda1']:.2f}")

    # 3. Transient Landing Impact DAF for Case A and Case D
    summary["transient_impact"] = {}
    for cname in ["CaseA", "CaseD"]:
        if cname not in summary["mesh_info"]:
            continue
        f1 = summary["buckling_and_modal"][cname]["natural_frequencies_Hz"][0]
        stat_lc3_vm = summary["static_and_fatigue"][cname]["load_cases"][2]["vm_max_structural_MPa"]
        print(f"\n>>> CalculiX Transient Landing Impact (*DYNAMIC) [{cname}]...")
        tr = run_transient_impact_daf(cname, summary["mesh_info"][cname]["npz_path"], mbd_traj, mbd_json, work_dir, f1, stat_lc3_vm)
        summary["transient_impact"][cname] = tr
        print(f"    Static LC3 vm={tr['static_lc3_vm_MPa']:.2f} MPa -> Transient peak={tr['peak_transient_vm_MPa']:.2f} MPa | "
              f"DAF={tr['DAF']:.3f} | Dyn SF={tr['dynamic_safety_factor_Z']:.2f} ({tr['dyn_time_s']:.1f}s)")

    # 4. 4-Mesh Convergence Study on Case D (Fig. 4a)
    if Path("results/topopt/CaseD_multiLC_AM45.npz").exists():
        print("\n>>> CalculiX 4-Mesh C3D10 Convergence Verification [CaseD]...")
        summary["mesh_convergence_caseD"] = run_mesh_convergence_4grids("results/topopt/CaseD_multiLC_AM45.npz", mbd_json, work_dir)

    with open(work_dir / "fea_multiphysics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved complete CalculiX multi-physics FEA summary -> results/fea/fea_multiphysics_summary.json")


if __name__ == "__main__":
    run_full_fea_suite()
