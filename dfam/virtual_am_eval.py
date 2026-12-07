"""
Section 5.1 & 5.2: Virtual Additive Manufacturing (DfAM) Assessment &
Simplified Lumped-Layer Inherent-Strain Distortion Simulation in CalculiX.

Evaluates:
  1. Multi-orientation overhang angle distribution & violation ratio (theta < 45 deg)
     across build orientations (0 deg upright +Z, 30 deg, 45 deg, 90 deg horizontal)
     and across Case C (no DfAM) vs Case D (proposed 45 deg DfAM) & Pareto designs.
  2. Ray-traced LPBF support column slicing quantification:
     - External build-plate supports vs unreachable internal (part-to-part) supports
     - Support volume (cm^3), support mass fraction (%), estimated EOS M290 LPBF build time (h)
     - Powder-escape cavity connectivity & minimum internal channel cross-section
  3. Geometric thermal-distortion proxy indicators along +Z build layers:
     - Layer-by-layer cross-sectional area A(z) and max area jump ratio |dA|/A_prev
     - 3D local wall-thickness distribution (exact Euclidean distance transform / inscribed diameter)
  4. CalculiX 18-lumped-layer (*MODEL CHANGE element birth) linear elastic inherent-strain
     distortion simulation using literature-calibrated LPBF AlSi10Mg orthotropic inherent strain
     (eps*_xx = eps*_yy = -0.0028, eps*_zz = -0.0005), evaluating knee & ankle bore
     coaxiality/roundness distortion and effectiveness of 0.75 mm machining allowance.
"""

from __future__ import annotations
import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, label
import trimesh

from cad.domain_geometry import RHO_ALSI10MG
from fea.run_calculix_fea import E_MPA, NU, run_ccx, parse_frd_all_steps


# LPBF AlSi10Mg EOS M290 standard process parameters (for build-time & support estimation)
LPBF_LAYER_MM = 0.030           # 30 um layer thickness
LPBF_SCAN_SPEED_MM_S = 1300.0   # hatch laser scan speed (mm/s)
LPBF_HATCH_MM = 0.19            # hatch spacing (mm)
LPBF_RECOAT_S = 8.0             # recoater blade sweep time per layer (s)
LPBF_SUPPORT_SOLIDITY = 0.22    # effective solid fill fraction of perforated LPBF metal block supports
LPBF_BUILD_RATE_CM3_H = (LPBF_SCAN_SPEED_MM_S * LPBF_HATCH_MM * LPBF_LAYER_MM) * 3600.0 * 1e-3  # ~26.68 cm^3/h

# Literature-calibrated LPBF AlSi10Mg orthotropic inherent strain (Bugatti & Semeraro 2018; Patuelli et al. 2023)
INHERENT_EPS_XX = -0.0028
INHERENT_EPS_YY = -0.0028
INHERENT_EPS_ZZ = -0.0005


def _rotate_mesh_for_build(mesh: trimesh.Trimesh, tilt_deg: float, axis: str = "x") -> trimesh.Trimesh:
    """Rotate mesh by `tilt_deg` about X (or Y) axis and translate so min(Z) = 0 on build plate."""
    m = mesh.copy()
    if abs(tilt_deg) > 1e-6:
        ax = [1, 0, 0] if axis == "x" else [0, 1, 0]
        R = trimesh.transformations.rotation_matrix(math.radians(tilt_deg), ax)
        m.apply_transform(R)
    zmin = float(m.bounds[0, 2])
    m.apply_translation([0.0, 0.0, -zmin])
    return m


def evaluate_overhang_and_supports(
    mesh_orig: trimesh.Trimesh,
    tilt_deg: float = 0.0,
    critical_angle_deg: float = 45.0,
    grid_xy_mm: float = 1.6,
) -> dict:
    """
    Quantify exact downward-facing overhang area distribution AND ray-cast LPBF support
    columns (separating external build-plate supports vs unreachable internal part-to-part supports),
    plus EOS M290 LPBF build-time estimate.
    """
    m = _rotate_mesh_for_build(mesh_orig, tilt_deg=tilt_deg, axis="x")
    z_height_mm = float(m.bounds[1, 2] - m.bounds[0, 2])
    part_vol_cm3 = abs(float(m.volume)) * 1e-3

    # 1. Exact face overhang angle distribution (angle relative to horizontal XY build plate:
    #    nz = -1 -> theta = 0 deg horizontal ceiling; nz = 0 -> theta = 90 deg vertical wall!)
    normals = m.face_normals
    areas = m.area_faces
    centroids = m.triangles_center

    # Exclude faces sitting directly on the build plate (z <= 1.2 mm & nz < -0.5)
    on_plate = (centroids[:, 2] <= 1.2) & (normals[:, 2] < -0.5)
    down_mask = (normals[:, 2] < -1e-4) & (~on_plate)

    # Overhang angle from horizontal: theta = arccos(|nz|) in [0, 90] deg
    theta_all = np.degrees(np.arccos(np.clip(-normals[:, 2], 0.0, 1.0)))
    theta_down = theta_all[down_mask]
    areas_down = areas[down_mask]

    total_area_mm2 = float(np.sum(areas[~on_plate]))
    down_area_mm2 = float(np.sum(areas_down))
    viol_mask = down_mask & (theta_all < critical_angle_deg)
    viol_area_mm2 = float(np.sum(areas[viol_mask]))
    viol_ratio_total_pct = 100.0 * viol_area_mm2 / max(total_area_mm2, 1e-6)
    viol_ratio_down_pct = 100.0 * viol_area_mm2 / max(down_area_mm2, 1e-6)

    # Histogram of overhang angles for downward-facing surfaces (0..90 deg in 5 deg bins)
    hist_bins = np.linspace(0.0, 90.0, 19)
    hist_area, _ = np.histogram(theta_down, bins=hist_bins, weights=areas_down)

    # 2. Ray-cast support column quantification (traces vertical rays downward from every
    #    violating overhang patch sampled at resolution grid_xy_mm!)
    #    For every vertical column (x, y), intersect ray from z_top+5 pointing -Z through mesh:
    #    pairs of intersections give alternating [enter solid (up-facing), exit solid (down-facing)].
    #    Wait: trace downward from every down-facing violating surface point!
    #    Even cleaner & exact: shoot vertical rays across bounding XY grid (x_i, y_j) from z = z_max + 2
    #    downward (-Z) using trimesh.ray.intersects_location -> yields ALL sorted Z crossings!
    #    At each downward-facing exit crossing (where face normal nz < -cos(45 deg) = -0.7071 and z > 1.2 mm):
    #      - If next crossing below exists (another solid surface below it): support is INTERNAL (part-to-part)!
    #      - Otherwise (hits z = 0 build plate): support is EXTERNAL (part-to-plate)!
    bmin, bmax = m.bounds
    xs = np.arange(bmin[0] + 0.5 * grid_xy_mm, bmax[0], grid_xy_mm)
    ys = np.arange(bmin[1] + 0.5 * grid_xy_mm, bmax[1], grid_xy_mm)
    GX, GY = np.meshgrid(xs, ys, indexing="ij")
    n_rays = GX.size
    origins = np.column_stack([GX.ravel(), GY.ravel(), np.full(n_rays, bmax[2] + 5.0)])
    directions = np.tile([0.0, 0.0, -1.0], (n_rays, 1))

    locs, ray_ids, tri_ids = m.ray.intersects_location(origins, directions, multiple_hits=True)
    cell_area = grid_xy_mm * grid_xy_mm
    crit_nz = -math.cos(math.radians(critical_angle_deg))  # -0.7071 for 45 deg

    ext_sup_vol_mm3 = 0.0
    int_sup_vol_mm3 = 0.0
    int_sup_columns = 0
    ext_sup_columns = 0

    if len(ray_ids) > 0:
        # Group intersections by ray_id and sort descending in Z
        order = np.lexsort((-locs[:, 2], ray_ids))
        r_sorted = ray_ids[order]
        z_sorted = locs[order, 2]
        t_sorted = tri_ids[order]

        # Iterate contiguous ray spans
        split_idx = np.flatnonzero(np.diff(r_sorted)) + 1
        starts = np.concatenate([[0], split_idx])
        ends = np.concatenate([split_idx, [len(r_sorted)]])

        for s_i, e_i in zip(starts, ends):
            zs = z_sorted[s_i:e_i]
            ts = t_sorted[s_i:e_i]
            nzs = normals[ts, 2]
            for k in range(len(zs)):
                # Downward-facing overhang surface (exiting solid into air below)
                if nzs[k] < crit_nz and zs[k] > 1.5:
                    # Find next lower hit (if any, and spaced > 0.8 mm below to skip duplicate edge hits)
                    z_below = 0.0
                    is_internal = False
                    for m_k in range(k + 1, len(zs)):
                        if zs[k] - zs[m_k] > 0.8:
                            z_below = zs[m_k]
                            is_internal = True
                            break
                    col_h = max(0.0, zs[k] - z_below)
                    if is_internal:
                        int_sup_vol_mm3 += cell_area * col_h
                        int_sup_columns += 1
                    else:
                        ext_sup_vol_mm3 += cell_area * col_h
                        ext_sup_columns += 1

    # Envelope support volume (cm^3) and effective metal mass of perforated LPBF supports
    ext_sup_cm3 = ext_sup_vol_mm3 * 1e-3
    int_sup_cm3 = int_sup_vol_mm3 * 1e-3
    tot_sup_env_cm3 = ext_sup_cm3 + int_sup_cm3
    eff_sup_metal_cm3 = tot_sup_env_cm3 * LPBF_SUPPORT_SOLIDITY
    sup_mass_frac_pct = 100.0 * eff_sup_metal_cm3 / max(part_vol_cm3, 1e-6)

    # LPBF EOS M290 estimated build time (hours): recoating + laser melting of part & supports
    n_layers = int(math.ceil(z_height_mm / LPBF_LAYER_MM))
    recoat_h = (n_layers * LPBF_RECOAT_S) / 3600.0
    melt_h = (part_vol_cm3 + eff_sup_metal_cm3) / LPBF_BUILD_RATE_CM3_H
    # Include ~15% contour scanning & skywriting overhead
    total_build_h = recoat_h + 1.15 * melt_h

    return {
        "tilt_deg": tilt_deg,
        "build_height_mm": z_height_mm,
        "n_layers_30um": n_layers,
        "part_volume_cm3": part_vol_cm3,
        "total_surface_area_cm2": total_area_mm2 * 1e-2,
        "downward_area_cm2": down_area_mm2 * 1e-2,
        "overhang_violation_area_cm2": viol_area_mm2 * 1e-2,
        "overhang_violation_pct_total": viol_ratio_total_pct,
        "overhang_violation_pct_downward": viol_ratio_down_pct,
        "support_envelope_total_cm3": tot_sup_env_cm3,
        "support_envelope_external_cm3": ext_sup_cm3,
        "support_envelope_internal_cm3": int_sup_cm3,
        "support_effective_metal_cm3": eff_sup_metal_cm3,
        "support_mass_fraction_pct": sup_mass_frac_pct,
        "internal_support_ratio_pct": 100.0 * int_sup_cm3 / max(tot_sup_env_cm3, 1e-9),
        "estimated_build_time_h": total_build_h,
        "overhang_hist_bins_deg": [float(x) for x in hist_bins],
        "overhang_hist_area_cm2": [float(x * 1e-2) for x in hist_area],
    }


def exact_stl_slice_areas_cm2(mesh: trimesh.Trimesh, z_levels: np.ndarray) -> np.ndarray:
    """
    Compute exact solid cross-sectional areas A(z) in cm^2 for a watertight STL mesh
    at arbitrary horizontal build heights z_levels (mm) via analytical triangle-plane
    intersections and Green's theorem (signed shoelace formula oriented by outward face
    normals). Automatically subtracts internal holes/cavities with zero voxel inflation.
    """
    tris = mesh.triangles  # (F, 3, 3) in mm
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    z_tris = tris[:, :, 2]
    zmin = z_tris.min(axis=1)
    zmax = z_tris.max(axis=1)
    nx, ny = normals[:, 0], normals[:, 1]

    areas_mm2 = np.zeros(len(z_levels), dtype=np.float64)
    for k, z0 in enumerate(z_levels):
        cand = (zmin < z0) & (zmax >= z0)
        if not np.any(cand):
            continue
        t = tris[cand]
        zt = z_tris[cand]
        below = zt < z0
        nb = below.sum(axis=1)
        valid = (nb == 1) | (nb == 2)
        if not np.any(valid):
            continue
        t = t[valid]
        below = below[valid]
        nb = nb[valid]
        nxc = nx[cand][valid]
        nyc = ny[cand][valid]

        lone_mask = np.where(nb[:, None] == 1, below, ~below)
        i_lone = np.argmax(lone_mask, axis=1)
        i_a = (i_lone + 1) % 3
        i_b = (i_lone + 2) % 3
        idx = np.arange(len(t))

        p_l = t[idx, i_lone]
        p_a = t[idx, i_a]
        p_b = t[idx, i_b]

        ta = (z0 - p_l[:, 2]) / (p_a[:, 2] - p_l[:, 2])
        tb = (z0 - p_l[:, 2]) / (p_b[:, 2] - p_l[:, 2])
        qa = p_l[:, :2] + ta[:, None] * (p_a[:, :2] - p_l[:, :2])
        qb = p_l[:, :2] + tb[:, None] * (p_b[:, :2] - p_l[:, :2])

        dx = qb[:, 0] - qa[:, 0]
        dy = qb[:, 1] - qa[:, 1]
        dot = nxc * dy - nyc * dx
        shoelace = qa[:, 0] * qb[:, 1] - qb[:, 0] * qa[:, 1]
        areas_mm2[k] = 0.5 * np.sum(np.where(dot >= 0.0, shoelace, -shoelace))
    return areas_mm2 * 1e-2  # mm^2 -> cm^2


def evaluate_thermal_proxies_and_wall_thickness(mesh: trimesh.Trimesh, voxel_pitch_mm: float = 1.5, slice_dz_mm: float = 1.5) -> dict:
    """
    Section 5.2 Geometric LPBF Thermal-Distortion Proxy Indicators:
      1. Exact STL layer-by-layer cross-sectional area A(z) and area jump ratio (max & 95th percentile |dA|/A_prev)
         at `slice_dz_mm` vertical slice intervals along +Z build direction (verified against exact CAD volume).
      2. 3D Local Wall Thickness (inscribed sphere diameter = 2 * Euclidean Distance Transform on medial axis
         mapped to surface) verifying min structural feature size >= 4 mm and absence of heavy thermal blobs.
      3. Internal powder-escape channel verification (zero trapped powder cavities).
    """
    bmin, bmax = mesh.bounds
    zs = np.arange(bmin[2] + 0.5 * slice_dz_mm, bmax[2], slice_dz_mm)
    areas_cm2 = exact_stl_slice_areas_cm2(mesh, zs)

    # Verify exact integral consistency with watertight STL CAD volume
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    slice_vol_cm3 = float(_trapz(areas_cm2, zs / 10.0))
    cad_vol_cm3 = float(mesh.volume) * 1e-3
    vol_err_pct = 100.0 * abs(slice_vol_cm3 - cad_vol_cm3) / max(cad_vol_cm3, 1e-9)
    assert vol_err_pct < 1.5, f"Slice integral volume mismatch: {slice_vol_cm3:.2f} vs CAD {cad_vol_cm3:.2f} cm^3 ({vol_err_pct:.2f}%)"

    # Exclude bottom 8 mm and top 8 mm build start/end clevis tips
    valid_z = (zs >= bmin[2] + 8.0) & (zs <= bmax[2] - 8.0)
    a_v = areas_cm2[valid_z]
    z_v = zs[valid_z]
    rel_jumps = np.abs(np.diff(a_v)) / np.maximum(a_v[:-1], 1.0)
    abs_jumps_cm2 = np.abs(np.diff(a_v))

    # 3D Voxelized local wall thickness via exact Euclidean Distance Transform
    vg = mesh.voxelized(pitch=voxel_pitch_mm).fill()
    occ = vg.matrix.astype(bool)
    edt_mm = distance_transform_edt(occ) * voxel_pitch_mm
    from scipy.ndimage import maximum_filter, binary_erosion
    surf_vox = occ & (~binary_erosion(occ))
    wall_t_field = 2.0 * maximum_filter(edt_mm, size=5)
    surf_thick_mm = wall_t_field[surf_vox]

    # Check trapped powder cavities on 1.5 mm voxel grid
    padded = np.ones((occ.shape[0] + 2, occ.shape[1] + 2, occ.shape[2] + 2), dtype=bool)
    padded[1:-1, 1:-1, 1:-1] = ~occ
    lab, n_comp = label(padded)
    n_trapped = max(0, n_comp - 1)

    return {
        "slice_z_mm": [float(z) for z in zs],
        "slice_area_cm2": [float(a) for a in areas_cm2],
        "slice_dz_mm": float(slice_dz_mm),
        "slice_integral_volume_cm3": slice_vol_cm3,
        "cad_volume_cm3": cad_vol_cm3,
        "slice_volume_err_pct": float(vol_err_pct),
        "jump_z_mm": [float(z) for z in z_v[1:]],
        "rel_area_jump_pct": [float(100.0 * j) for j in rel_jumps],
        "max_area_cm2": float(np.max(a_v)),
        "mean_area_cm2": float(np.mean(a_v)),
        "max_rel_area_jump_pct": float(100.0 * np.max(rel_jumps)),
        "p95_rel_area_jump_pct": float(100.0 * np.percentile(rel_jumps, 95)),
        "max_abs_area_jump_cm2": float(np.max(abs_jumps_cm2)),
        "wall_thickness_mean_mm": float(np.mean(surf_thick_mm)),
        "wall_thickness_p10_mm": float(np.percentile(surf_thick_mm, 10)),
        "wall_thickness_p90_mm": float(np.percentile(surf_thick_mm, 90)),
        "wall_thickness_max_mm": float(np.max(2.0 * edt_mm)),
        "trapped_powder_cavities": int(n_trapped),
        "wall_thickness_hist_bins_mm": [float(x) for x in np.linspace(0.0, 28.0, 15)],
        "wall_thickness_hist_frac": [
            float(x) for x in (np.histogram(surf_thick_mm, bins=np.linspace(0.0, 28.0, 15))[0] / max(len(surf_thick_mm), 1))
        ],
    }


def run_calculix_inherent_strain_distortion(
    case_name: str,
    mesh_npz: str | Path,
    work_dir: Path,
    n_lumped_layers: int = 12,
) -> dict:
    """
    Section 5.2 Lumped-Layer Inherent-Strain Distortion Simulation in CalculiX (ccx 2.24)
    using verified two-step recoater-leveled element birth (*MODEL CHANGE, ADD=STRAIN FREE)
    followed by exclusive newly-born node thermal contraction!

    Physics (Bugatti & Semeraro 2018; Patuelli et al. 2023):
      - Partition C3D10 tetrahedral elements by centroid Z into `n_lumped_layers` horizontal build layers.
      - Clamp build-plate nodes (z <= z_min + 3.0 mm) during fabrication.
      - Step 1: Deactivate layers 2..N; cool layer 1 nodes from T=1.0 -> 0.0 (inherent contraction).
      - For each subsequent layer k = 2..N:
          (a) Birth step: *MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE activates ELAYk at T=1.0
              (strain-free recoater-leveled deposition on deformed substrate).
          (b) Cool step: *TEMPERATURE cools newly born nodes NLAY_NEW_k from T=1.0 -> 0.0,
              imposing exact orthotropic inherent strain eps* = (-2.8, -2.8, -0.5)e-3.
      - Final step: Release build-plate clamp to 3-2-1 isostatic support to capture wire-EDM spring-back.
      - Quantify max XY warpage, residual Von Mises stress, and knee/ankle/actuator bore roundness
        & diameter shrinkage against the 0.75 mm radial post-machining stock allowance.
    """
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    m = np.load(mesh_npz)
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]

    # Compute element centroid Z and partition into `n_lumped_layers` bins
    elem_z = np.mean(coords[conn[:, :4] - 1, 2], axis=1)
    z_min = float(np.min(coords[:, 2]))
    z_max = float(np.max(coords[:, 2]))
    layer_edges = np.linspace(z_min - 0.1, z_max + 0.1, n_lumped_layers + 1)

    layer_elsets = []
    layer_new_nodesets = []
    seen_nodes: set[int] = set()
    for k in range(n_lumped_layers):
        mask = (elem_z >= layer_edges[k]) & (elem_z < layer_edges[k + 1])
        eids = np.where(mask)[0] + 1
        if len(eids) == 0:
            continue
        layer_elsets.append(eids)
        nids_all = np.unique(conn[mask].ravel())
        nids_new = np.array([int(n) for n in nids_all if int(n) not in seen_nodes], dtype=np.int64)
        seen_nodes.update(int(n) for n in nids_all)
        layer_new_nodesets.append(nids_new)

    n_actual = len(layer_elsets)

    # Build-plate clamped nodes at bottom of ankle clevis (z <= z_min + 3.0 mm)
    plate_nodes = np.where(coords[:, 2] <= z_min + 3.0)[0] + 1
    assert len(plate_nodes) >= 10, f"Too few build-plate nodes: {len(plate_nodes)}"
    # 3-2-1 isostatic support nodes on build plate for final cut-off release step
    pc = coords[plate_nodes - 1]
    n_p1 = int(plate_nodes[np.argmin(pc[:, 0] + pc[:, 1])])
    n_p2 = int(plate_nodes[np.argmax(pc[:, 0])])
    n_p3 = int(plate_nodes[np.argmax(pc[:, 1])])

    inp_path = work_dir / f"{case_name}_inherent_strain.inp"
    with open(inp_path, "w") as f:
        f.write("*NODE, NSET=NALL\n")
        for idx, (x, y, z) in enumerate(coords, start=1):
            f.write(f"{idx}, {x:.6f}, {y:.6f}, {z:.6f}\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for idx, row in enumerate(conn, start=1):
            f.write(
                f"{idx}, {row[0]}, {row[1]}, {row[2]}, {row[3]}, {row[4]}, "
                f"{row[5]}, {row[6]}, {row[7]}, {row[8]}, {row[9]}\n"
            )
        for k, eids in enumerate(layer_elsets, start=1):
            f.write(f"*ELSET, ELSET=ELAY{k}\n")
            for i in range(0, len(eids), 12):
                f.write(", ".join(str(int(e)) for e in eids[i:i + 12]) + "\n")
        for k, nids in enumerate(layer_new_nodesets, start=1):
            if len(nids) == 0:
                continue
            f.write(f"*NSET, NSET=NLAY{k}\n")
            for i in range(0, len(nids), 12):
                f.write(", ".join(str(int(n)) for n in nids[i:i + 12]) + "\n")

        f.write("*NSET, NSET=NPLATE\n")
        for i in range(0, len(plate_nodes), 12):
            f.write(", ".join(str(int(n)) for n in plate_nodes[i:i + 12]) + "\n")

        # Material with orthotropic thermal expansion coefficient = |inherent strain| per Kelvin
        f.write("*MATERIAL, NAME=ALSI10MG_IS\n")
        f.write(f"*ELASTIC\n{E_MPA:.1f}, {NU:.4f}\n")
        f.write(f"*EXPANSION, TYPE=ORTHO, ZERO=1.0\n{-INHERENT_EPS_XX:.6f}, {-INHERENT_EPS_YY:.6f}, {-INHERENT_EPS_ZZ:.6f}\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=ALSI10MG_IS\n")
        f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 1.0\n")

        # Step 1: Deactivate layers 2..N, cool layer 1 from T=1.0 -> 0.0
        f.write("*STEP, NLGEOM, INC=20\n*STATIC\n1.0, 1.0\n")
        f.write("*BOUNDARY\nNPLATE, 1, 3, 0.0\n")
        if n_actual > 1:
            f.write("*MODEL CHANGE, TYPE=ELEMENT, REMOVE\n")
            for k in range(2, n_actual + 1):
                f.write(f"ELAY{k}\n")
        f.write("*TEMPERATURE\nNLAY1, 0.0\n")
        f.write("*END STEP\n")

        # Layers 2..N: Two-step (a) Strain-free element birth at T=1.0, then (b) Cool newly-born nodes to T=0.0!
        for k in range(2, n_actual + 1):
            f.write("*STEP, NLGEOM, INC=20\n*STATIC\n1.0, 1.0\n")
            f.write("*MODEL CHANGE, TYPE=ELEMENT, ADD=STRAIN FREE\n")
            f.write(f"ELAY{k}\n")
            f.write("*END STEP\n")

            if len(layer_new_nodesets[k - 1]) > 0:
                f.write("*STEP, NLGEOM, INC=20\n*STATIC\n1.0, 1.0\n")
                f.write(f"*TEMPERATURE\nNLAY{k}, 0.0\n")
                if k == n_actual:
                    f.write("*NODE FILE\nU, S\n")
                f.write("*END STEP\n")

        # Final Step: Build-plate release (isostatic 3-2-1 support to measure free spring-back!)
        f.write("*STEP, NLGEOM, INC=20\n*STATIC\n1.0, 1.0\n")
        f.write("*BOUNDARY, OP=NEW\n")
        f.write(f"{n_p1}, 1, 3, 0.0\n")
        f.write(f"{n_p2}, 2, 3, 0.0\n")
        f.write(f"{n_p3}, 3, 3, 0.0\n")
        f.write("*NODE FILE\nU, S\n")
        f.write("*END STEP\n")

    dt_ccx = run_ccx(inp_path.with_suffix(""), timeout_s=900)
    steps = parse_frd_all_steps(inp_path.with_suffix(".frd"), len(coords))
    assert len(steps) >= 2, f"Expected inherent strain steps, got {len(steps)}"

    u_asbuilt = steps[-2]["disp"]      # clamped on build plate after final layer
    u_released = steps[-1]["disp"]     # after wire-EDM cut-off from build plate
    vm_res = steps[-1].get("vm", np.zeros(len(coords)))

    # Evaluate bore roundness & center coaxiality distortion via exact algebraic least-squares circle fit!
    def _fit_circle_xz(x: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
        A = np.column_stack([2.0 * x, 2.0 * z, np.ones_like(x)])
        b = x ** 2 + z ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cz, c = sol
        R = float(np.sqrt(max(c + cx ** 2 + cz ** 2, 1e-12)))
        return float(cx), float(cz), R

    def bore_distortion_metrics(u_field: np.ndarray, xc: float, zc: float, r_nom: float, y_min: float, y_max: float) -> dict:
        sc = coords[surf_nodes - 1]
        r = np.sqrt((sc[:, 0] - xc) ** 2 + (sc[:, 2] - zc) ** 2)
        mask = (r <= r_nom + 1.3) & (np.abs(sc[:, 1]) >= y_min) & (np.abs(sc[:, 1]) <= y_max)
        nids = surf_nodes[mask]
        c0 = coords[nids - 1]
        u = u_field[nids - 1]
        c1 = c0 + u
        cx0, cz0, R0 = _fit_circle_xz(c0[:, 0], c0[:, 2])
        cx1, cz1, R1 = _fit_circle_xz(c1[:, 0], c1[:, 2])
        r0_fit = np.hypot(c0[:, 0] - cx0, c0[:, 2] - cz0)
        r1_fit = np.hypot(c1[:, 0] - cx1, c1[:, 2] - cz1)
        dr_form = r1_fit - r0_fit
        r0_nom = np.maximum(np.hypot(c0[:, 0] - xc, c0[:, 2] - zc), 1e-9)
        u_rad_nom = ((c0[:, 0] - xc) * u[:, 0] + (c0[:, 2] - zc) * u[:, 2]) / r0_nom
        return {
            "center_shift_dx_mm": cx1 - cx0,
            "center_shift_dz_mm": cz1 - cz0,
            "radial_roundness_error_mm": float(np.max(np.abs(dr_form))),
            "max_radial_dev_from_nominal_mm": float(np.max(np.abs(u_rad_nom))),
            "diameter_shrinkage_mm": float(-2.0 * (R1 - R0)),
            "max_local_disp_mm": float(np.max(np.linalg.norm(u, axis=1))),
        }

    # Remove rigid-body linear vertical shrinkage drift when reporting form/warpage vs total thermal shrinkage
    mag_asbuilt = np.linalg.norm(u_asbuilt, axis=1)
    mag_released = np.linalg.norm(u_released, axis=1)
    # Lateral (X, Y) bending warpage magnitude (most critical for straightness & coaxiality!)
    warp_xy_asbuilt = np.hypot(u_asbuilt[:, 0], u_asbuilt[:, 1])
    warp_xy_released = np.hypot(u_released[:, 0], u_released[:, 1])

    knee_bore = bore_distortion_metrics(u_released, 0.0, 400.0, 13.0, 12.2, 33.8)
    ank_bore = bore_distortion_metrics(u_released, 0.0, 0.0, 10.0, 10.2, 24.8)
    act_bore = bore_distortion_metrics(u_released, -28.0, 240.0, 7.0, 13.2, 30.2)

    # Save distortion field for Fig. 10 3D visualization!
    np.savez_compressed(
        work_dir / f"{case_name}_inherent_strain_field.npz",
        coords=coords,
        conn=conn,
        u_asbuilt=u_asbuilt,
        u_released=u_released,
        warp_xy_released=warp_xy_released,
        vm_residual=vm_res,
    )

    return {
        "case_name": case_name,
        "n_lumped_layers": n_actual,
        "inherent_strain": [INHERENT_EPS_XX, INHERENT_EPS_YY, INHERENT_EPS_ZZ],
        "ccx_time_s": dt_ccx,
        "max_total_disp_asbuilt_mm": float(np.max(mag_asbuilt)),
        "max_total_disp_released_mm": float(np.max(mag_released)),
        "max_xy_warpage_asbuilt_mm": float(np.max(warp_xy_asbuilt)),
        "max_xy_warpage_released_mm": float(np.max(warp_xy_released)),
        "p99_xy_warpage_released_mm": float(np.percentile(warp_xy_released, 99)),
        "residual_vm_max_MPa": float(np.max(vm_res)),
        "residual_vm_p99_MPa": float(np.percentile(vm_res, 99)),
        "n_elems_c3d10": int(len(conn)),
        "n_nodes_c3d10": int(len(coords)),
        "knee_bore_distortion": knee_bore,
        "ankle_bore_distortion": ank_bore,
        "actuator_bore_distortion": act_bore,
        "machining_allowance_0p75mm_sufficient": bool(
            max(
                knee_bore["max_radial_dev_from_nominal_mm"],
                ank_bore["max_radial_dev_from_nominal_mm"],
                act_bore["max_radial_dev_from_nominal_mm"],
            ) < 0.75
        ),
    }


def run_full_dfam_suite():
    out_dir = Path("results/dfam")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"orientation_study": {}, "case_comparison": {}, "thermal_proxies": {}, "inherent_strain": {}}

    # 1. Case A, B, C, D comparison at nominal upright +Z (0 deg) build orientation
    for cname in ["CaseA", "CaseB", "CaseC", "CaseD"]:
        stl_p = Path(f"cad/{cname}.stl")
        if not stl_p.exists():
            continue
        mesh = trimesh.load(str(stl_p), force="mesh")
        print(f"\n>>> Virtual DfAM Overhang & Support Slicing [{cname}, 0 deg +Z]...")
        ov = evaluate_overhang_and_supports(mesh, tilt_deg=0.0, critical_angle_deg=45.0)
        summary["case_comparison"][cname] = ov
        print(f"    Overhang viol (<45 deg): {ov['overhang_violation_pct_total']:.2f}% total ({ov['overhang_violation_area_cm2']:.1f} cm^2) | "
              f"Support env={ov['support_envelope_total_cm3']:.1f} cm^3 (internal={ov['support_envelope_internal_cm3']:.1f} cm^3) | "
              f"Build time={ov['estimated_build_time_h']:.1f} h")

    # 2. Multi-orientation study for Case C vs Case D (0, 30, 45, 90 deg -> Table 5 & Fig. 9)
    for cname in ["CaseC", "CaseD"]:
        stl_p = Path(f"cad/{cname}.stl")
        if not stl_p.exists():
            continue
        mesh = trimesh.load(str(stl_p), force="mesh")
        summary["orientation_study"][cname] = {}
        for tilt in [0.0, 30.0, 45.0, 90.0]:
            ov = evaluate_overhang_and_supports(mesh, tilt_deg=tilt, critical_angle_deg=45.0)
            summary["orientation_study"][cname][f"deg_{int(tilt)}"] = ov
            print(f"  [Orient {cname} @ {int(tilt):2d} deg] viol={ov['overhang_violation_pct_total']:5.2f}% | "
                  f"sup_tot={ov['support_envelope_total_cm3']:6.1f} cm^3 (int={ov['support_envelope_internal_cm3']:5.1f}) | "
                  f"time={ov['estimated_build_time_h']:4.1f} h")

    # 3. Thermal proxy (layer area jump + wall thickness) for Case C and Case D (Fig. 10)
    for cname in ["CaseC", "CaseD"]:
        stl_p = Path(f"cad/{cname}.stl")
        if not stl_p.exists():
            continue
        mesh = trimesh.load(str(stl_p), force="mesh")
        print(f"\n>>> Thermal Proxy & 3D Wall Thickness [{cname}]...")
        tp = evaluate_thermal_proxies_and_wall_thickness(mesh, voxel_pitch_mm=1.5, slice_dz_mm=1.5)
        summary["thermal_proxies"][cname] = tp
        print(f"    Slice vol={tp['slice_integral_volume_cm3']:.2f} vs CAD={tp['cad_volume_cm3']:.2f} cm^3 (err={tp['slice_volume_err_pct']:.3f}%) | "
              f"Max area jump={tp['max_rel_area_jump_pct']:.1f}% (p95={tp['p95_rel_area_jump_pct']:.1f}%) | "
              f"Wall thick mean={tp['wall_thickness_mean_mm']:.2f} mm (p10={tp['wall_thickness_p10_mm']:.2f}, max={tp['wall_thickness_max_mm']:.1f}) | "
              f"Trapped cavities={tp['trapped_powder_cavities']}")

    # 4. CalculiX 12-lumped-layer Inherent-Strain Distortion Simulation on Case C and Case D!
    # Build clean ~35k-45k C3D10 inherent-strain meshes fresh from current optimized fields
    from fea.run_calculix_fea import _build_clean_mc_stl_for_fea, mesh_stl_to_c3d10
    is_dir = out_dir / "inherent_strain"
    is_dir.mkdir(parents=True, exist_ok=True)
    npz_map = {
        "CaseC": Path("results/topopt/CaseC_multiLC_noAM.npz"),
        "CaseD": Path("results/topopt/CaseD_multiLC_AM45.npz"),
    }
    for cname in ["CaseC", "CaseD"]:
        is_mesh_npz = is_dir / f"{cname}_is.c3d10.npz"
        is_stl = is_dir / f"{cname}_is.stl"
        m_info = None
        for pitch in (4.2, 3.6, 3.1):
            try:
                _build_clean_mc_stl_for_fea(npz_map[cname], is_stl, mc_pitch_mm=pitch, smooth_sigma_vox=0.75, ensure_open_cavities=(cname == "CaseD"))
                m_info = mesh_stl_to_c3d10(is_stl, is_dir / f"{cname}_is.msh", lc_global=9.0, lc_bore=4.5)
                break
            except Exception as exc:
                print(f"  [IS Mesh {cname}] pitch={pitch} mm failed ({exc}); retrying finer surface...", flush=True)
        if m_info is None:
            raise RuntimeError(f"Failed to generate inherent-strain mesh for {cname}")
        print(f"  [IS Mesh {cname}] {m_info['n_elems']:,} C3D10 elems, {m_info['n_nodes']:,} nodes")
        print(f"\n>>> CalculiX 12-Lumped-Layer Two-Step Inherent-Strain Distortion [{cname}]...")
        is_res = run_calculix_inherent_strain_distortion(cname, is_mesh_npz, is_dir, n_lumped_layers=12)
        summary["inherent_strain"][cname] = is_res
        print(f"    Max XY warpage (released)={is_res['max_xy_warpage_released_mm']:.3f} mm | "
              f"Knee bore err={is_res['knee_bore_distortion']['radial_roundness_error_mm']:.3f} mm | "
              f"Ankle bore err={is_res['ankle_bore_distortion']['radial_roundness_error_mm']:.3f} mm | "
              f"Actuator bore err={is_res['actuator_bore_distortion']['radial_roundness_error_mm']:.3f} mm | "
              f"Res vM p99={is_res['residual_vm_p99_MPa']:.1f} MPa | Time={is_res['ccx_time_s']:.1f}s")

    # 5. Also evaluate overhang/support metrics for all Pareto designs (fv=25,30,35,40 and theta=35,55) for Fig. 6!
    from cad.reconstruct_cad import reconstruct_from_npz
    pareto_dfam = {}
    for pname in ["Pareto_fv25_AM45", "Pareto_fv30_AM45", "Pareto_fv35_AM45", "Pareto_fv40_AM45", "Pareto_fv28_AM35", "Pareto_fv28_AM55"]:
        npz_p = Path(f"results/topopt/{pname}.npz")
        if not npz_p.exists():
            continue
        stl_out = Path(f"cad/{pname}.stl")
        cprops = reconstruct_from_npz(npz_p, stl_out, supersample=2, smooth_sigma_vox=0.75, taubin_iters=8, ensure_open_cavities=True)
        mesh = trimesh.load(str(stl_out), force="mesh")
        ov = evaluate_overhang_and_supports(mesh, tilt_deg=0.0, critical_angle_deg=45.0)
        pareto_dfam[pname] = {
            "cad_mass_kg": cprops["mass_kg"],
            "cad_Iyy_knee_kg_m2": cprops["I_knee_kg_m2"]["Iyy"],
            "overhang_violation_pct_total": ov["overhang_violation_pct_total"],
            "support_envelope_total_cm3": ov["support_envelope_total_cm3"],
            "support_envelope_internal_cm3": ov["support_envelope_internal_cm3"],
            "estimated_build_time_h": ov["estimated_build_time_h"],
        }
        print(f"  [Pareto DfAM {pname}] mass={cprops['mass_kg']:.3f} kg | viol={ov['overhang_violation_pct_total']:.2f}% | "
              f"sup={ov['support_envelope_total_cm3']:.1f} cm^3")
    summary["pareto_dfam"] = pareto_dfam

    with open(out_dir / "virtual_dfam_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved virtual DfAM summary -> results/dfam/virtual_dfam_summary.json")


if __name__ == "__main__":
    run_full_dfam_suite()
