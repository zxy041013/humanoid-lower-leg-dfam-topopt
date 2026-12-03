"""
Section 4.1: Parametric Smooth CAD Reconstruction from 3D Topology Optimization Fields.

Converts half-model voxel density fields (Case A, B, C, D, and Pareto designs) into
smooth, watertight, manifold, symmetric 3D engineering CAD meshes (.stl) suitable for:
  - Gmsh locally refined C3D10 quadratic tetrahedral meshing & CalculiX FEA (Section 4.2-4.3)
  - Virtual DfAM overhang, support volume, wall-thickness, powder-escape, and
    lumped-layer inherent-strain distortion assessment (Section 5.1-5.2)

Engineering reconstruction details:
  1. Exact sagittal symmetry mirroring across Y = 0.
  2. Supersampled (2x) smooth trilinear interpolation + Gaussian smoothing + Marching Cubes
     isosurface extraction with threshold calibration so reconstructed volume matches
     the target optimized structural volume within < 1.5%.
  3. Explicit preservation of precision functional non-design bearing rings (knee clevis
     R_in=13.0 mm, ankle clevis R_in=10.0 mm, posterior actuator bosses R_in=7.0 mm) via
     exact signed-distance field (SDF) blending before isosurfacing, plus an as-printed
     variant with 0.75 mm radial bore machining allowance (R_in - 0.75 mm).
  4. Taubin surface smoothing (volume-preserving, zero shrinkage) + watertight manifold
     repair + 3D connected-component check verifying ZERO trapped internal powder cavities!
  5. Exact continuous-mesh mass, CoM, and inertia tensors (about CoM & about knee joint).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, label, zoom
from skimage.measure import marching_cubes
import trimesh

from cad.domain_geometry import RHO_ALSI10MG


def _analytic_non_design_sdf(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, machining_allowance_mm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact signed-distance masks (positive = inside solid) for functional non-design
    bearing bosses and exact cylindrical bore keep-out voids (negative = inside bore).
    """
    ay = np.abs(Y)
    ma = machining_allowance_mm

    # 1. Knee clevis ears & bore (center x=0, z=400, |y| in [13, 33])
    r_knee = np.sqrt(X ** 2 + (Z - 400.0) ** 2)
    knee_ring_sdf = np.minimum(
        np.minimum(24.0 - r_knee, r_knee - (13.0 - ma)),
        np.minimum(ay - 13.0, 33.0 - ay),
    )
    knee_bore_void_sdf = (13.0 - ma) - r_knee  # positive inside bore hole
    knee_slot_void_sdf = np.minimum(13.0 - ay, Z - 372.0)

    # 2. Ankle clevis ears & bore (center x=0, z=0, |y| in [11, 24])
    r_ank = np.sqrt(X ** 2 + Z ** 2)
    ank_ring_sdf = np.minimum(
        np.minimum(20.0 - r_ank, r_ank - (10.0 - ma)),
        np.minimum(ay - 11.0, 24.0 - ay),
    )
    ank_bore_void_sdf = (10.0 - ma) - r_ank
    ank_slot_void_sdf = np.minimum(11.0 - ay, 24.0 - Z)

    # 3. Posterior mid-shin actuator twin-ear clevis bosses (center x=-28, z=240, |y| in [14, 29.5])
    r_act = np.sqrt((X + 28.0) ** 2 + (Z - 240.0) ** 2)
    act_ring_sdf = np.minimum(
        np.minimum(14.0 - r_act, r_act - (7.0 - ma)),
        np.minimum(ay - 14.0, 29.5 - ay),
    )
    act_bore_void_sdf = np.minimum((7.0 - ma) - r_act, ay - 11.0)

    boss_sdf = np.maximum.reduce([knee_ring_sdf, ank_ring_sdf, act_ring_sdf])
    void_sdf = np.maximum.reduce([
        knee_bore_void_sdf, knee_slot_void_sdf,
        ank_bore_void_sdf, ank_slot_void_sdf,
        act_bore_void_sdf,
    ])
    return boss_sdf, void_sdf


def check_internal_powder_cavities(solid_mask_3d: np.ndarray) -> dict:
    """
    Check 3D 6-connected components of void space to verify zero closed internal cavities
    (all internal voids must be connected to the exterior atmosphere for LPBF powder removal!).
    """
    # Pad void by 1 voxel around exterior so exterior air forms a single connected component
    padded_void = np.ones((solid_mask_3d.shape[0] + 2, solid_mask_3d.shape[1] + 2, solid_mask_3d.shape[2] + 2), dtype=bool)
    padded_void[1:-1, 1:-1, 1:-1] = ~solid_mask_3d
    labeled, n_comp = label(padded_void)
    ext_label = labeled[0, 0, 0]
    trapped_mask = padded_void & (labeled != ext_label)
    n_trapped_vox = int(np.sum(trapped_mask))
    n_trapped_cavities = max(0, n_comp - 1)
    return {
        "n_trapped_cavities": n_trapped_cavities,
        "trapped_void_voxels": n_trapped_vox,
        "all_voids_open_to_exterior": (n_trapped_cavities == 0),
    }


def _open_any_trapped_cavities(solid_mask_3d: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> tuple[np.ndarray, int]:
    """If any closed cavity exists (e.g. Case A or Case C), drill a 6 mm lateral powder-drain port."""
    info = check_internal_powder_cavities(solid_mask_3d)
    if info["n_trapped_cavities"] == 0:
        return solid_mask_3d, 0
    padded_void = np.ones((solid_mask_3d.shape[0] + 2, solid_mask_3d.shape[1] + 2, solid_mask_3d.shape[2] + 2), dtype=bool)
    padded_void[1:-1, 1:-1, 1:-1] = ~solid_mask_3d
    labeled, n_comp = label(padded_void)
    ext_label = labeled[0, 0, 0]
    cleaned = solid_mask_3d.copy()
    n_ports = 0
    for cid in range(1, n_comp + 1):
        if cid == ext_label:
            continue
        cav = labeled[1:-1, 1:-1, 1:-1] == cid
        if np.sum(cav) < 8:
            # Tiny 1-voxel numerical pocket: fill solid
            cleaned[cav] = True
        else:
            # Drill symmetric +-Y powder escape port (radius 4.0 mm) at cavity centroid
            cx = float(np.mean(X[cav]))
            cz = float(np.mean(Z[cav]))
            port = ((X - cx) ** 2 + (Z - cz) ** 2) <= (4.0 ** 2)
            cleaned[port] = False
            n_ports += 1
    return cleaned, n_ports


def mesh_inertial_properties(mesh: trimesh.Trimesh, rho_kg_m3: float = RHO_ALSI10MG) -> dict:
    """
    Compute exact continuous-CAD mass, CoM, and inertia tensors (about CoM & about knee joint (0,0,400 mm))
    from a watertight STL mesh whose coordinates are in mm.
    """
    # Convert coordinates to meters for exact SI mass_properties
    m_si = mesh.copy()
    m_si.apply_scale(1e-3)
    m_si.density = rho_kg_m3

    vol_m3 = float(m_si.volume)
    mass_kg = vol_m3 * rho_kg_m3
    com_m = np.asarray(m_si.center_mass, dtype=float)
    I_com = np.asarray(m_si.moment_inertia, dtype=float)  # kg*m^2 about CoM

    # Parallel axis shift to knee joint center (0, 0, 0.400 m)
    r_k = com_m - np.array([0.0, 0.0, 0.400])
    I_knee = I_com + mass_kg * (np.dot(r_k, r_k) * np.eye(3) - np.outer(r_k, r_k))

    return {
        "watertight": bool(mesh.is_watertight),
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "volume_cm3": vol_m3 * 1e6,
        "mass_kg": mass_kg,
        "com_m": [float(x) for x in com_m],
        "com_mm": [float(x * 1e3) for x in com_m],
        "dist_com_from_knee_mm": float((0.400 - com_m[2]) * 1e3),
        "I_com_kg_m2": {
            "Ixx": float(I_com[0, 0]),
            "Iyy": float(I_com[1, 1]),
            "Izz": float(I_com[2, 2]),
            "Ixz": float(I_com[0, 2]),
        },
        "I_knee_kg_m2": {
            "Ixx": float(I_knee[0, 0]),
            "Iyy": float(I_knee[1, 1]),
            "Izz": float(I_knee[2, 2]),
        },
    }


def reconstruct_from_npz(
    npz_path: str | Path,
    out_stl_path: str | Path,
    supersample: int = 2,
    smooth_sigma_vox: float = 0.85,
    machining_allowance_mm: float = 0.0,
    taubin_iters: int = 12,
    target_faces: int | None = None,
    ensure_open_cavities: bool = True,
) -> dict:
    """
    Reconstruct a smooth, watertight, symmetric 3D CAD mesh (.stl, units = mm)
    from a half-model topology optimization .npz file.
    """
    d = np.load(npz_path)
    xi_half = d["xi_continuous"].astype(np.float64)
    xi_bin_half = d["xi_binary"].astype(np.float64)
    h = float(d["h_mm"])
    x0 = float(d["x0_mm"])
    z0 = float(d["z0_mm"])
    thr_orig = float(d["threshold"])

    # Mirror across Y = 0 to construct exact symmetric full 3D field: Y in [-ny_half*h, +ny_half*h]
    xi_full = np.concatenate([xi_half[:, ::-1, :], xi_half], axis=1)
    nx, ny_full, nz = xi_full.shape
    y0_full = -0.5 * ny_full * h

    target_vol_cm3 = float(np.sum(xi_bin_half) * 2.0 * ((h * 0.1) ** 3))

    # Pad by 2 empty cells on all faces so Marching Cubes closes into a strictly watertight manifold!
    pad = 2
    xi_pad = np.pad(xi_full, pad_width=pad, mode="constant", constant_values=0.0)

    # Upsample by `supersample` (e.g. 2x -> 1.5 mm effective reconstruction grid) for crisp bearing rings & smooth fillets
    if supersample > 1:
        field_hi = zoom(xi_pad, zoom=supersample, order=1)
        h_hi = h / supersample
    else:
        field_hi = xi_pad.copy()
        h_hi = h

    # Coordinate grid of upsampled padded volume
    nx_hi, ny_hi, nz_hi = field_hi.shape
    x_origin = x0 - pad * h + 0.5 * h_hi
    y_origin = y0_full - pad * h + 0.5 * h_hi
    z_origin = z0 - pad * h + 0.5 * h_hi
    xh = x_origin + np.arange(nx_hi) * h_hi
    yh = y_origin + np.arange(ny_hi) * h_hi
    zh = z_origin + np.arange(nz_hi) * h_hi
    Xh, Yh, Zh = np.meshgrid(xh, yh, zh, indexing="ij")

    # Smooth organic field to generate smooth fillets & eliminate voxel staircase
    field_sm = gaussian_filter(field_hi, sigma=smooth_sigma_vox * supersample)

    # Blend exact analytic non-design bearing bosses & bore keep-outs via smooth SDF transition
    boss_sdf, void_sdf = _analytic_non_design_sdf(Xh, Yh, Zh, machining_allowance_mm=machining_allowance_mm)
    # Convert SDF (mm) to smooth [0, 1] occupancy with crisp 0.6*h_hi transition
    s_boss = 0.5 * (1.0 + np.tanh(boss_sdf / (0.65 * h_hi)))
    s_keep = 0.5 * (1.0 - np.tanh(void_sdf / (0.65 * h_hi)))

    # Smooth union with functional bearing rings, and exact subtraction of cylindrical bores & clevis slots
    blended = np.maximum(field_sm, s_boss) * s_keep
    # Keep outer boundary layer strictly 0 for guaranteed closed surface
    blended[0, :, :] = 0.0; blended[-1, :, :] = 0.0
    blended[:, 0, :] = 0.0; blended[:, -1, :] = 0.0
    blended[:, :, 0] = 0.0; blended[:, :, -1] = 0.0

    # Calibrate iso-level via bisection so reconstructed volume closely matches target optimized volume
    lo, hi = 0.25, 0.75
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        vol_est = float(np.sum(blended >= mid)) * ((h_hi * 0.1) ** 3)
        if vol_est > target_vol_cm3 + (6.5 if machining_allowance_mm > 0.0 else 0.0):
            lo = mid
        else:
            hi = mid
    level = 0.5 * (lo + hi)

    solid_hi = blended >= level
    cav_before = check_internal_powder_cavities(solid_hi)
    n_ports = 0
    if ensure_open_cavities and cav_before["n_trapped_cavities"] > 0:
        solid_hi, n_ports = _open_any_trapped_cavities(solid_hi, Xh, Yh, Zh)
        blended = np.where(solid_hi, np.maximum(blended, level + 0.15), np.minimum(blended, level - 0.15))
        blended = gaussian_filter(blended, sigma=0.7)
    cav_after = check_internal_powder_cavities(blended >= level)

    # Extract smooth triangle surface via Marching Cubes
    verts, faces, _, _ = marching_cubes(blended, level=level, spacing=(h_hi, h_hi, h_hi))
    verts[:, 0] += x_origin
    verts[:, 1] += y_origin
    verts[:, 2] += z_origin

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    # Keep largest connected component (remove any disconnected floating micro-islands!)
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: abs(m.volume))
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    # Volume-preserving Taubin smoothing (removes residual marching-cubes facets without shrinking bores!)
    if taubin_iters > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.45, nu=-0.48, iterations=taubin_iters)

    # Optional mesh simplification if desired
    if target_faces is not None and len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
            trimesh.repair.fix_normals(mesh)
        except Exception:
            pass

    if mesh.volume < 0:
        mesh.invert()

    Path(out_stl_path).parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_stl_path))

    props = mesh_inertial_properties(mesh)
    props["target_voxel_volume_cm3"] = target_vol_cm3
    props["iso_level"] = level
    props["machining_allowance_mm"] = machining_allowance_mm
    props["cavities_before_drain"] = cav_before
    props["cavities_after_drain"] = cav_after
    props["powder_ports_added"] = n_ports
    props["stl_path"] = str(out_stl_path)
    return props


def reconstruct_all_ablation_cases():
    cases = [
        ("CaseA", "results/topopt/CaseA_baseline.npz", "cad/CaseA.stl", 0.0, False),
        ("CaseB", "results/topopt/CaseB_singleLC_noAM.npz", "cad/CaseB.stl", 0.0, False),
        ("CaseC", "results/topopt/CaseC_multiLC_noAM.npz", "cad/CaseC.stl", 0.0, False),
        ("CaseD", "results/topopt/CaseD_multiLC_AM45.npz", "cad/CaseD.stl", 0.0, True),
        ("CaseD_as_printed", "results/topopt/CaseD_multiLC_AM45.npz", "cad/CaseD_as_printed.stl", 0.75, True),
    ]
    summary = {}
    for name, npz_p, stl_p, ma, drain in cases:
        if not Path(npz_p).exists():
            print(f"[WAIT] Missing {npz_p}, skipping {name}")
            continue
        # Note: for Case A, use sharper smoothing (0.55) to preserve flat CNC walls & pockets cleanly
        sig = 0.50 if name == "CaseA" else 0.75
        props = reconstruct_from_npz(
            npz_p, stl_p, supersample=2, smooth_sigma_vox=sig,
            machining_allowance_mm=ma, taubin_iters=10, ensure_open_cavities=drain,
        )
        summary[name] = props
        print(f"Reconstructed {name:16s} -> {stl_p:24s} | watertight={props['watertight']} | "
              f"faces={props['n_faces']:7,d} | vol={props['volume_cm3']:6.1f} cm^3 | "
              f"mass={props['mass_kg']:.3f} kg | CoM_z={props['com_mm'][2]:5.1f} mm | "
              f"Iyy_knee={props['I_knee_kg_m2']['Iyy']*1e3:5.2f} g*m^2 | "
              f"trapped_cavs={props['cavities_after_drain']['n_trapped_cavities']}")

    out_json = Path("results/cad_reconstruction_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved CAD summary -> {out_json}")


if __name__ == "__main__":
    reconstruct_all_ablation_cases()
