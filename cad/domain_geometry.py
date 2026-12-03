"""
Parametric 3D Lower-Leg Domain Definition & Baseline (Case A) Geometry.

Coordinate system (mm, right-handed):
  - X: anterior (+X, front) / posterior (-X, back/calf)
  - Y: medial-lateral (symmetric about sagittal plane Y = 0)
  - Z: axial distal-to-proximal (LPBF build direction +Z)
       Ankle joint center: (0, 0, 0)
       Knee joint center:  (0, 0, 400)
       Posterior ankle pushrod actuator mount center: (-36, +-22, 235)
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


RHO_ALSI10MG = 2670.0  # kg/m^3


@dataclass
class VoxelDomain:
    h_mm: float
    nx: int
    ny_half: int
    nz: int
    x0_mm: float
    y0_mm: float  # always 0.0 for half-model (y >= 0)
    z0_mm: float
    # Boolean masks on half-model (nx, ny_half, nz)
    active: np.ndarray        # allowable domain (design + non_design)
    non_design: np.ndarray    # fixed solid (rho = 1)
    design: np.ndarray        # optimizable region (active & ~non_design)
    case_a_solid: np.ndarray  # initial conventional baseline (Case A)
    # Named surface / volume subsets for BCs & loads
    knee_boss: np.ndarray
    ankle_boss: np.ndarray
    actuator_boss: np.ndarray
    # Cell centers in mm
    xc: np.ndarray
    yc: np.ndarray
    zc: np.ndarray


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_half_voxel_domain(h_mm: float = 3.0) -> VoxelDomain:
    """
    Build the exact half-model (Y >= 0) voxel discretization of the humanoid lower leg.
    Full model is obtained by mirroring across Y = 0.
    Bounding box: X in [-54, 48] (102 mm), Y_half in [0, 36] (36 mm), Z in [-24, 426] (450 mm).
    Wait: choose dimensions divisible by 4 (and 8 for multigrid!) at h=3.0 mm:
      At h=3.0 mm: nx=32 (96 mm, [-51, 45]), ny_half=12 (36 mm, [0, 36]), nz=148 -> make nz=152 (456 mm, [-28, 428])
      Check multigrid divisibility: 32 = 4*8, 12 = 4*3, 152 = 4*38 (2 coarsening levels cleanly, or 144 = 16*9 -> 432 mm [-16, 416] no, knee boss goes to 424).
      Better: let's choose exact physical bounds X in [-51, 45] (96 mm), Y_half in [0, 36] (36 mm), Z in [-24, 424] (448 mm)!
      At h=4.0 mm: nx=24, ny_half=9  -> let's pad Y_half to [0, 36] or [0, 40]:
      Wait: if we fix bounding box to X in [-52, 44] (96 mm), Y_half in [0, 36] (36 mm), Z in [-24, 424] (448 mm):
        h=4.0 mm -> nx=24, ny_half=9 (pad to 10->40mm), nz=112
        h=3.0 mm -> nx=32, ny_half=12, nz=150 (pad to 152 -> 456mm)
        h=2.5 mm -> nx=38 (pad to 40->100mm), ny_half=15 (pad to 16->40mm), nz=180 (pad to 184->460mm)
      Making nx, ny_half, nz multiples of 4 guarantees 3-level geometric multigrid (fine -> mid -> coarse)!
    """
    x_min, x_max = -52.0, 44.0
    y_min, y_max = 0.0, 36.0
    z_min, z_max = -24.0, 426.0

    def round_up_mult4(val: float) -> int:
        n = int(np.ceil(val))
        return ((n + 3) // 4) * 4

    nx = round_up_mult4((x_max - x_min) / h_mm)
    ny_half = round_up_mult4((y_max - y_min) / h_mm)
    nz = round_up_mult4((z_max - z_min) / h_mm)

    # Center padding symmetrically in X and Z; keep Y=0 exact on symmetry plane!
    x0 = 0.5 * (x_min + x_max) - 0.5 * nx * h_mm
    y0 = 0.0
    z0 = 0.5 * (z_min + z_max) - 0.5 * nz * h_mm

    xc = x0 + (np.arange(nx) + 0.5) * h_mm
    yc = y0 + (np.arange(ny_half) + 0.5) * h_mm
    zc = z0 + (np.arange(nz) + 0.5) * h_mm
    X, Y, Z = np.meshgrid(xc, yc, zc, indexing="ij")

    # Normalized height s in [0, 1] from ankle (z=0) to knee (z=400)
    s = np.clip(Z / 400.0, 0.0, 1.0)
    sm = _smoothstep(s)

    # Contoured ergonomic outer envelope (mm):
    # Anterior boundary: +30 mm at ankle -> +40 mm at knee, slight anatomical shin curve
    x_ant = 29.0 + 11.0 * sm + 3.0 * np.sin(np.pi * s)
    # Posterior boundary: -28 mm at ankle -> -42 mm near actuator/knee zone
    # Slope from ankle (-28 mm at z=0) to actuator (-42 mm at z=235) is 14 mm / 235 mm (~86.6 deg, self-supporting!)
    act_bulge = 5.5 * np.exp(-0.5 * ((Z - 240.0) / 65.0) ** 2)
    x_post = -(28.0 + 11.0 * sm + act_bulge)
    # Medial-lateral half-width: 24 mm at ankle -> 33 mm at knee
    y_lat = 24.0 + 9.0 * sm

    # Rounded-rectangle (superellipse p=4) cross-section inside [x_post, x_ant] x [0, y_lat]
    x_mid = 0.5 * (x_ant + x_post)
    x_half = 0.5 * (x_ant - x_post)
    u = (X - x_mid) / np.maximum(x_half, 1.0)
    v = Y / np.maximum(y_lat, 1.0)
    in_shaft = ((u ** 4 + v ** 4) <= 1.0) & (Z >= 0.0) & (Z <= 400.0)

    # Distance to joint centers in XZ plane
    r_knee = np.sqrt(X ** 2 + (Z - 400.0) ** 2)
    r_ankle = np.sqrt(X ** 2 + Z ** 2)
    r_act = np.sqrt((X + 28.0) ** 2 + (Z - 240.0) ** 2)

    # Twin-ear clevis geometry:
    # 1) Knee clevis ears: |y| in [13, 33], r_knee in [13, 24]
    knee_ear_outer = (r_knee <= 24.0) & (Y >= 13.0) & (Y <= 33.0)
    knee_ear_ring = knee_ear_outer & (r_knee >= 13.0)
    # Knee saddle bridge linking left/right ears below clevis slot (z in [356, 372])
    knee_saddle = (Z >= 356.0) & (Z <= 372.0) & (X >= -28.0) & (X <= 28.0) & (Y <= 32.0)
    # Knee clevis central slot keep-out (thigh tang enters here)
    knee_slot_void = (Y < 13.0) & (Z > 372.0)
    knee_bore_void = (r_knee < 13.0) & (Y <= 35.0)

    # 2) Ankle clevis ears: |y| in [11, 24], r_ankle in [10, 20]
    ankle_ear_outer = (r_ankle <= 20.0) & (Y >= 11.0) & (Y <= 24.0)
    ankle_ear_ring = ankle_ear_outer & (r_ankle >= 10.0)
    # Ankle saddle bridge linking left/right ears above clevis slot (z in [24, 38])
    ankle_saddle = (Z >= 24.0) & (Z <= 38.0) & (X >= -22.0) & (X <= 22.0) & (Y <= 24.0)
    ankle_slot_void = (Y < 11.0) & (Z < 24.0)
    ankle_bore_void = (r_ankle < 10.0) & (Y <= 26.0)

    # 3) Mid-shin posterior ankle pushrod actuator twin-ear clevis mount at (-28, y in [14, 29], 240)
    # Fully integrated inside contoured posterior calf profile so external pushrod clears cleanly aft of x_post(z)
    act_ear_outer = (r_act <= 14.0) & (Y >= 14.0) & (Y <= 29.5)
    act_ear_ring = act_ear_outer & (r_act >= 7.0)
    act_bore_void = (r_act < 7.0) & (Y >= 11.0) & (Y <= 32.0)

    # Combine active envelope: shaft + clevis outer volumes - keep-out voids
    active = (in_shaft | knee_ear_outer | ankle_ear_outer | act_ear_outer)
    active &= ~(knee_slot_void | knee_bore_void | ankle_slot_void | ankle_bore_void | act_bore_void)
    # Also trim everything above z=424 or below z=-20
    active &= (Z >= -20.5) & (Z <= 424.5)

    # Non-design solid regions (functional interfaces preserved identically across Cases A/B/C/D)
    knee_boss = (knee_ear_ring | knee_saddle) & active
    ankle_boss = (ankle_ear_ring | ankle_saddle) & active
    actuator_boss = act_ear_ring & active

    # Ensure build-plate flat seating base at ankle clevis ears (for Z-up build, or small bridge)
    non_design = knee_boss | ankle_boss | actuator_boss
    design = active & (~non_design)

    # ------------------------------------------------------------------
    # Case A: Conventional Machined / Hollow Empirically Pocketed Baseline
    # ------------------------------------------------------------------
    # Outer hollow structural shell (wall thickness 8.5 mm) + 3 internal transverse ribs
    # + standard oblong CNC weight-reduction side pockets along the shaft
    wall_t = 8.5
    x_ant_in = x_ant - wall_t
    x_post_in = x_post + wall_t
    y_lat_in = y_lat - wall_t
    x_mid_in = 0.5 * (x_ant_in + x_post_in)
    x_half_in = np.maximum(0.5 * (x_ant_in - x_post_in), 1.0)
    u_in = (X - x_mid_in) / x_half_in
    v_in = Y / np.maximum(y_lat_in, 1.0)
    hollow_core = ((u_in ** 4 + v_in ** 4) <= 1.0) & (Z > 42.0) & (Z < 354.0)

    # Transverse internal stiffening bulkheads at z = 115, 235, 300 mm (thickness 8 mm)
    bulkheads = (
        (np.abs(Z - 115.0) <= 4.5)
        | (np.abs(Z - 235.0) <= 5.5)
        | (np.abs(Z - 300.0) <= 4.5)
    )

    # Conventional lateral CNC weight-reduction windows (3 bays between bulkheads)
    pocket1 = (Z > 58.0) & (Z < 100.0) & (np.abs(X) < 11.0)
    pocket2 = (Z > 132.0) & (Z < 216.0) & (np.abs(X - 2.0) < 14.0)
    pocket3 = (Z > 252.0) & (Z < 286.0) & (np.abs(X - 2.0) < 12.0)
    pocket4 = (Z > 316.0) & (Z < 344.0) & (np.abs(X) < 11.0)
    side_pockets = pocket1 | pocket2 | pocket3 | pocket4

    case_a_solid = active & (~hollow_core | bulkheads) & (~side_pockets)
    case_a_solid |= non_design

    return VoxelDomain(
        h_mm=h_mm,
        nx=nx,
        ny_half=ny_half,
        nz=nz,
        x0_mm=x0,
        y0_mm=y0,
        z0_mm=z0,
        active=active,
        non_design=non_design,
        design=design,
        case_a_solid=case_a_solid,
        knee_boss=knee_boss,
        ankle_boss=ankle_boss,
        actuator_boss=actuator_boss,
        xc=xc,
        yc=yc,
        zc=zc,
    )


def compute_inertial_properties(
    domain: VoxelDomain,
    density_field: np.ndarray,
    rho_kg_m3: float = RHO_ALSI10MG,
) -> dict:
    """
    Compute exact full-3D mass, CoM, and inertia tensors (about CoM and about knee joint (0,0,400 mm))
    from a half-model density field (nx, ny_half, nz) mirrored across Y = 0.
    Returns values in SI units (kg, m, kg*m^2) plus engineering summary units.
    """
    h_m = domain.h_mm * 1e-3
    dv = h_m ** 3
    # Cell mass in half-model
    dm_half = np.where(domain.active, np.clip(density_field, 0.0, 1.0), 0.0) * rho_kg_m3 * dv
    mass_full = 2.0 * float(np.sum(dm_half))
    vol_cm3 = (mass_full / rho_kg_m3) * 1e6

    X = domain.xc[:, None, None] * 1e-3
    Y = domain.yc[None, :, None] * 1e-3
    Z = domain.zc[None, None, :] * 1e-3

    # By Y-symmetry, CoM_y = 0 identically
    com_x = 2.0 * float(np.sum(dm_half * X)) / mass_full
    com_y = 0.0
    com_z = 2.0 * float(np.sum(dm_half * Z)) / mass_full

    # Voxel self-inertia (cube of side h_m): (1/6) dm h^2
    i_cube = (1.0 / 6.0) * h_m ** 2

    # Inertia about CoM (mirroring +Y and -Y doubles xx, yy, zz, xz; cancels xy, yz)
    dx = X - com_x
    dy = Y  # since com_y = 0, (+Y)^2 == (-Y)^2
    dz = Z - com_z

    Ixx_com = 2.0 * float(np.sum(dm_half * (dy ** 2 + dz ** 2 + i_cube)))
    Iyy_com = 2.0 * float(np.sum(dm_half * (dx ** 2 + dz ** 2 + i_cube)))
    Izz_com = 2.0 * float(np.sum(dm_half * (dx ** 2 + dy ** 2 + i_cube)))
    Ixz_com = -2.0 * float(np.sum(dm_half * (dx * dz)))

    # Inertia about knee joint axis (0, 0, 0.400 m) — primary pitch rotation axis is Y!
    z_knee = 0.400
    dx_k = X - 0.0
    dz_k = Z - z_knee
    Ixx_knee = 2.0 * float(np.sum(dm_half * (dy ** 2 + dz_k ** 2 + i_cube)))
    Iyy_knee = 2.0 * float(np.sum(dm_half * (dx_k ** 2 + dz_k ** 2 + i_cube)))
    Izz_knee = 2.0 * float(np.sum(dm_half * (dx_k ** 2 + dy ** 2 + i_cube)))

    return {
        "mass_kg": mass_full,
        "volume_cm3": vol_cm3,
        "com_m": [com_x, com_y, com_z],
        "com_mm": [com_x * 1e3, com_y * 1e3, com_z * 1e3],
        "dist_com_from_knee_mm": (z_knee - com_z) * 1e3,
        "I_com_kg_m2": {
            "Ixx": Ixx_com,
            "Iyy": Iyy_com,
            "Izz": Izz_com,
            "Ixz": Ixz_com,
        },
        "I_knee_kg_m2": {
            "Ixx": Ixx_knee,
            "Iyy": Iyy_knee,
            "Izz": Izz_knee,
        },
    }


if __name__ == "__main__":
    dom = build_half_voxel_domain(h_mm=3.0)
    full_active_vox = 2 * int(dom.active.sum())
    full_design_vox = 2 * int(dom.design.sum())
    full_nd_vox = 2 * int(dom.non_design.sum())
    full_caseA_vox = 2 * int(dom.case_a_solid.sum())
    dv_cm3 = (dom.h_mm * 0.1) ** 3

    props_full = compute_inertial_properties(dom, dom.active.astype(float))
    props_nd = compute_inertial_properties(dom, dom.non_design.astype(float))
    props_A = compute_inertial_properties(dom, dom.case_a_solid.astype(float))

    print(f"Grid (half-model): {dom.nx} x {dom.ny_half} x {dom.nz} (h = {dom.h_mm} mm)")
    print(f"Full-model voxels: active={full_active_vox:,}, design={full_design_vox:,}, non_design={full_nd_vox:,}")
    print(f"Active envelope volume: {full_active_vox * dv_cm3:.1f} cm^3 ({props_full['mass_kg']:.3f} kg solid)")
    print(f"Non-design volume:      {full_nd_vox * dv_cm3:.1f} cm^3 ({props_nd['mass_kg']:.3f} kg)")
    print(f"Case A (Baseline):      {full_caseA_vox * dv_cm3:.1f} cm^3, mass={props_A['mass_kg']:.3f} kg, "
          f"CoM_z={props_A['com_mm'][2]:.1f} mm, Iyy_knee={props_A['I_knee_kg_m2']['Iyy']*1e3:.2f} g*m^2")
    # Save baseline properties
    out_path = Path("data/case_a_baseline_props.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "grid_half": [dom.nx, dom.ny_half, dom.nz],
                "h_mm": dom.h_mm,
                "active_voxels_full": full_active_vox,
                "design_voxels_full": full_design_vox,
                "non_design_voxels_full": full_nd_vox,
                "active_envelope": props_full,
                "non_design": props_nd,
                "case_a_baseline": props_A,
            },
            f,
            indent=2,
        )
    print(f"Saved -> {out_path}")
