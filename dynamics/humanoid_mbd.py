"""
Section 2 & Section 5.3: 3D Bipedal Humanoid Multibody Dynamics in MuJoCo.

Simulates 5 representative dynamic locomotion regimes for a 50 kg adult-scale
humanoid robot (L_thigh = 0.40 m, L_shin = 0.40 m) using MuJoCo 4.1:
  LC1: Level walking - heel-strike loading impact (v = 1.25 m/s; Winter 2009 benchmark)
  LC2: Brisk walking / propulsion - terminal-stance push-off (v = 1.65 m/s)
  LC3: Running / drop-jump landing impact (genuine forward-contact touchdown in MuJoCo)
  LC4: Deep squat / sit-to-stand ascent with 15 kg torso payload (forward contact in MuJoCo)
  LC5: High-agility lateral cutting / planted pivot turn (combined bending + lateral shear + yaw torsion)

All internal joint reaction forces and moments acting ON the right lower leg (shin) are
extracted in the shin local CAD coordinate frame:
  X: anterior (+), Y: medial-lateral (+Y medial/left), Z: distal-to-proximal (+Z upward)
  Ankle joint center: (0, 0, 0)
  Knee joint center:  (0, 0, 0.400 m)
  Posterior dual parallel ankle-pushrod actuator mount: (-0.028, +-0.022, 0.240 m)
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import mujoco


# ---------------------------------------------------------------------------
# Published Winter (2009) normative adult level-walking biomechanics benchmark
# (David A. Winter, "Biomechanics and Motor Control of Human Movement", 4th ed.,
#  Wiley, 2009, Ch. 4 & Appendix A: natural cadence adult walking, stance 0-62%)
# ---------------------------------------------------------------------------
WINTER_GAIT_PCT = np.array([
    0, 2, 5, 8, 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 58, 60, 62,
    65, 70, 75, 80, 85, 90, 95, 100
], dtype=float)

# Vertical GRF / Body Weight (dimensionless)
WINTER_GRF_Z_BW = np.array([
    0.00, 0.35, 0.72, 0.98, 1.12, 1.14, 1.02, 0.87, 0.78, 0.82, 0.94, 1.09,
    1.15, 0.96, 0.62, 0.25, 0.00,
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
], dtype=float)

# Anteroposterior GRF / Body Weight (negative = braking, positive = propulsion)
WINTER_GRF_X_BW = np.array([
    0.00, -0.04, -0.11, -0.17, -0.19, -0.17, -0.12, -0.06, -0.01, 0.03,
    0.08, 0.14, 0.20, 0.18, 0.09, 0.02, 0.00,
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00
], dtype=float)

# Sagittal ankle internal plantarflexion moment (N*m/kg, positive = plantarflexor)
WINTER_ANKLE_MOMENT_NM_KG = np.array([
    0.00, -0.08, -0.14, -0.05, 0.15, 0.32, 0.52, 0.68, 0.82, 1.00, 1.24,
    1.46, 1.54, 1.18, 0.55, 0.12, 0.00,
    -0.02, -0.03, -0.03, -0.02, -0.02, -0.02, -0.03, -0.02
], dtype=float)

# Sagittal knee internal extension moment (N*m/kg, positive = extensor)
WINTER_KNEE_MOMENT_NM_KG = np.array([
    -0.18, -0.12, 0.10, 0.42, 0.64, 0.68, 0.46, 0.20, -0.02, -0.14, -0.18,
    -0.12, 0.06, 0.24, 0.22, 0.10, -0.02,
    -0.08, -0.12, -0.06, 0.05, 0.14, 0.24, 0.30, 0.20
], dtype=float)


# Non-structural hardware fixed on each shin (dual ankle actuators, pushrods, bearings, harness)
NON_STRUCTURAL_SHIN_HW = {
    "mass_kg": 1.150,
    "com_cad_m": np.array([-0.024, 0.0, 0.240]),
    "I_com_kg_m2": np.array([0.0068, 0.0072, 0.0018]),
}


def combine_shin_inertia(struct_props: dict) -> dict:
    """Combine structural lower-leg inertia with fixed non-structural ankle actuator hardware."""
    m1 = float(struct_props["mass_kg"])
    c1 = np.array(struct_props["com_m"], dtype=float)
    I1 = struct_props["I_com_kg_m2"]
    I1_mat = np.array([
        [I1["Ixx"], 0.0, I1.get("Ixz", 0.0)],
        [0.0, I1["Iyy"], 0.0],
        [I1.get("Ixz", 0.0), 0.0, I1["Izz"]],
    ])

    m2 = NON_STRUCTURAL_SHIN_HW["mass_kg"]
    c2 = NON_STRUCTURAL_SHIN_HW["com_cad_m"]
    I2_mat = np.diag(NON_STRUCTURAL_SHIN_HW["I_com_kg_m2"])

    m_tot = m1 + m2
    c_tot = (m1 * c1 + m2 * c2) / m_tot

    def shift_inertia(I_c: np.ndarray, m: float, r: np.ndarray) -> np.ndarray:
        return I_c + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    I_tot_com = shift_inertia(I1_mat, m1, c1 - c_tot) + shift_inertia(I2_mat, m2, c2 - c_tot)
    r_knee = c_tot - np.array([0.0, 0.0, 0.400])
    I_tot_knee = shift_inertia(I_tot_com, m_tot, r_knee)

    return {
        "structural_mass_kg": m1,
        "hardware_mass_kg": m2,
        "total_shin_mass_kg": m_tot,
        "com_cad_m": c_tot,
        "com_from_knee_m": r_knee,
        "I_com_mat": I_tot_com,
        "I_knee_mat": I_tot_knee,
        "fullinertia_mj": [
            float(I_tot_com[0, 0]),
            float(I_tot_com[1, 1]),
            float(I_tot_com[2, 2]),
            float(I_tot_com[0, 1]),
            float(I_tot_com[0, 2]),
            float(I_tot_com[1, 2]),
        ],
    }


def build_humanoid_mjcf(shin_combined: dict, torso_mass: float = 32.248) -> str:
    """Build 3D bipedal humanoid MJCF with unconditionally stable implicitfast integrator."""
    m_s = shin_combined["total_shin_mass_kg"]
    cx, cy, cz = shin_combined["com_from_knee_m"]
    fi = shin_combined["fullinertia_mj"]
    fi_str = f"{fi[0]:.7f} {fi[1]:.7f} {fi[2]:.7f} {fi[3]:.7f} {fi[4]:.7f} {fi[5]:.7f}"

    def make_leg(side: str, y_sign: float) -> str:
        y_hip = y_sign * 0.11
        return f"""
      <body name="{side}_thigh" pos="0 {y_hip:.4f} 0">
        <inertial pos="0 0 -0.18" mass="4.60" diaginertia="0.068 0.070 0.014"/>
        <joint name="{side}_hip_pitch" type="hinge" axis="0 1 0" range="-135 65" damping="1.5"/>
        <joint name="{side}_hip_roll"  type="hinge" axis="1 0 0" range="-45 45" damping="1.5"/>
        <joint name="{side}_hip_yaw"   type="hinge" axis="0 0 1" range="-45 45" damping="1.0"/>
        <geom name="{side}_thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.048" rgba="0.35 0.45 0.65 1" contype="0" conaffinity="0"/>
        <body name="{side}_shin" pos="0 0 -0.40">
          <inertial pos="{cx:.6f} {cy:.6f} {cz:.6f}" mass="{m_s:.6f}" fullinertia="{fi_str}"/>
          <joint name="{side}_knee_pitch" type="hinge" axis="0 1 0" range="-5 140" damping="1.0"/>
          <geom name="{side}_shin_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.036" rgba="0.80 0.50 0.25 1" contype="0" conaffinity="0"/>
          <body name="{side}_foot" pos="0 0 -0.40">
            <inertial pos="0.045 0 -0.035" mass="0.95" diaginertia="0.0022 0.0062 0.0056"/>
            <joint name="{side}_ankle_pitch" type="hinge" axis="0 1 0" range="-55 55" damping="0.8"/>
            <joint name="{side}_ankle_roll"  type="hinge" axis="1 0 0" range="-30 30" damping="0.8"/>
            <geom name="{side}_foot_sole" type="box" pos="0.045 0 -0.045" size="0.115 0.055 0.015"
                  friction="1.1 0.02 0.01" solref="0.038 0.85" solimp="0.82 0.94 0.010" rgba="0.25 0.25 0.28 1"/>
          </body>
        </body>
      </body>"""

    return f"""<mujoco model="humanoid_lower_leg_mbd">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.0005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="20 20 0.1" friction="1.1 0.02 0.01"
          solref="0.038 0.85" solimp="0.82 0.94 0.010"/>
    <body name="torso" pos="0 0 0.86">
      <freejoint name="root"/>
      <inertial pos="0 0 0.26" mass="{torso_mass:.6f}" diaginertia="1.65 1.45 0.42"/>
      <geom name="torso_geom" type="box" pos="0 0 0.24" size="0.11 0.15 0.26" rgba="0.25 0.35 0.50 1" contype="0" conaffinity="0"/>
      {make_leg("right", -1.0)}
      {make_leg("left", +1.0)}
    </body>
  </worldbody>
  <actuator>
    <motor name="r_hip_p"   joint="right_hip_pitch"   gear="1"/>
    <motor name="r_hip_r"   joint="right_hip_roll"    gear="1"/>
    <motor name="r_hip_y"   joint="right_hip_yaw"     gear="1"/>
    <motor name="r_knee_p"  joint="right_knee_pitch"  gear="1"/>
    <motor name="r_ank_p"   joint="right_ankle_pitch" gear="1"/>
    <motor name="r_ank_r"   joint="right_ankle_roll"  gear="1"/>
    <motor name="l_hip_p"   joint="left_hip_pitch"    gear="1"/>
    <motor name="l_hip_r"   joint="left_hip_roll"     gear="1"/>
    <motor name="l_hip_y"   joint="left_hip_yaw"      gear="1"/>
    <motor name="l_knee_p"  joint="left_knee_pitch"   gear="1"/>
    <motor name="l_ank_p"   joint="left_ankle_pitch"  gear="1"/>
    <motor name="l_ank_r"   joint="left_ankle_roll"   gear="1"/>
  </actuator>
</mujoco>
"""


def extract_shin_local_wrenches(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """
    Extract exact 6-axis joint reaction forces and moments acting ON the right shin
    at the knee joint (0,0,0.400) and ankle joint (0,0,0.000), expressed in the
    shin local CAD frame (+X anterior, +Y medial/left, +Z proximal/upward).
    """
    mujoco.mj_rnePostConstraint(model, data)

    shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_shin")
    foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")

    R_shin = data.xmat[shin_id].reshape(3, 3)
    p_knee_w = data.xpos[shin_id].copy()
    p_ankle_w = data.xpos[foot_id].copy()

    c_shin = data.cfrc_int[shin_id]  # wrench from thigh ON shin about subtree_com[root]
    c_foot = data.cfrc_int[foot_id]  # wrench from shin ON foot about subtree_com[root]

    F_knee_w = c_shin[3:6].copy()
    F_ankle_w = -c_foot[3:6].copy()

    p_ref_shin = data.subtree_com[model.body_rootid[shin_id]]
    p_ref_foot = data.subtree_com[model.body_rootid[foot_id]]

    M_knee_w = c_shin[0:3] + np.cross(p_ref_shin - p_knee_w, F_knee_w)
    M_shin_on_foot_ankle_w = c_foot[0:3] + np.cross(p_ref_foot - p_ankle_w, c_foot[3:6])
    M_ankle_w = -M_shin_on_foot_ankle_w

    F_knee_loc = R_shin.T @ F_knee_w
    M_knee_loc = R_shin.T @ M_knee_w
    F_ankle_loc = R_shin.T @ F_ankle_w
    M_ankle_loc = R_shin.T @ M_ankle_w

    # Parallel posterior ankle pushrod mechanism decomposition:
    # Ankle pitch (My) and ankle roll (Mx) moments are generated by dual posterior pushrods
    # anchored at the mid-shin actuator bosses (-0.028, +-0.022, 0.240) and foot rear clevises
    # (-0.048, +-0.022, 0.000), giving posterior pitch lever arm r_pitch = 0.048 m behind the
    # ankle joint and lateral spacing d_roll = 0.022 m.
    # Right-hand rule about ankle (0,0,0) for force F = (slope_xz * Fz, 0, Fz) acting ON shin:
    #   (r x F)_x = +d_roll * (F_L_z - F_R_z)
    #   (r x F)_y = +r_pitch * (F_L_z + F_R_z)   [since r_x = -0.048 => -r_x * F_z = +0.048 * F_z]
    #   (r x F)_z = -d_roll * slope_xz * (F_L_z - F_R_z) = -slope_xz * M_x
    # Physically, during plantarflexion push-off (M_ankle_loc[1] < 0 on shin), the posterior
    # pushrods act like the Achilles tendon in tension, pulling DOWNWARD (-Z) on the mid-shin
    # actuator bosses while increasing upward (+Z) compression on the ankle Cardan bearing.
    r_pitch = 0.048
    d_roll = 0.022
    F_rods_sum_z = M_ankle_loc[1] / r_pitch
    F_rods_diff_z = M_ankle_loc[0] / d_roll
    F_rod_L_z = 0.5 * (F_rods_sum_z + F_rods_diff_z)
    F_rod_R_z = 0.5 * (F_rods_sum_z - F_rods_diff_z)

    # Rod inclination from foot rear clevis (-0.048, +-0.022, 0) to mid-shin boss (-0.028, +-0.022, 0.240)
    dx_rod = 0.020
    dz_rod = 0.240
    slope_xz = dx_rod / dz_rod
    F_act_L = np.array([F_rod_L_z * slope_xz, 0.0, F_rod_L_z])
    F_act_R = np.array([F_rod_R_z * slope_xz, 0.0, F_rod_R_z])
    F_act_total = F_act_L + F_act_R

    # Remaining load carried directly by the passive 2-DOF Cardan ankle bearing
    # (including residual yaw moment after subtracting the inclined differential pushrod yaw couple):
    F_ankle_bearing = F_ankle_loc - F_act_total
    M_act_about_ankle = (
        np.cross(np.array([-0.028, +d_roll, 0.240]), F_act_L)
        + np.cross(np.array([-0.028, -d_roll, 0.240]), F_act_R)
    )
    M_ankle_bearing = np.array([0.0, 0.0, M_ankle_loc[2] - M_act_about_ankle[2]])

    # Exact 6-DOF static wrench equivalence self-check (to machine precision):
    assert np.linalg.norm((F_ankle_bearing + F_act_L + F_act_R) - F_ankle_loc) < 1e-9
    assert np.linalg.norm((M_act_about_ankle + M_ankle_bearing) - M_ankle_loc) < 1e-9

    # Contact GRF (for forward-contact simulations)
    grf_w = np.zeros(3)
    foot_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_sole")
    for ci in range(data.ncon):
        con = data.contact[ci]
        if con.geom1 == foot_geom_id or con.geom2 == foot_geom_id:
            cf = np.zeros(6)
            mujoco.mj_contactForce(model, data, ci, cf)
            R_con = con.frame.reshape(3, 3)
            f_con_w = R_con.T @ cf[0:3]
            if con.geom2 == foot_geom_id:
                grf_w += f_con_w
            else:
                grf_w -= f_con_w

    return {
        "F_knee_loc": F_knee_loc,
        "M_knee_loc": M_knee_loc,
        "F_ankle_loc": F_ankle_loc,
        "M_ankle_loc": M_ankle_loc,
        "F_ankle_bearing": F_ankle_bearing,
        "M_ankle_bearing": M_ankle_bearing,
        "F_act_L": F_act_L,
        "F_act_R": F_act_R,
        "F_act_total": F_act_total,
        "grf_w": grf_w,
    }


def _build_winter_gait_splines(speed_scale: float = 1.0, n_samples: int = 201):
    """
    Construct smooth C2 periodic Winter (2009) sagittal gait kinematics (hip, knee, ankle)
    where the stance foot stays flat on the floor during mid-stance (s in [0.08, 0.44]),
    matching physiological human/humanoid biomechanics.
    Returns arrays of length n_samples: q, dq, ddq for hip_p, knee_p, ank_p.
    Convention (MuJoCo +Y left axis):
      hip_p  < 0: hip flexion (thigh forward); hip_p > 0: hip extension (thigh backward)
      knee_p > 0: knee flexion (shin folded backward)
      ank_p  > 0: plantarflexion (toe down); ank_p < 0: dorsiflexion (shin forward over foot)
      world foot pitch = hip_p + knee_p + ank_p (0 deg when flat on ground!)
    """
    T = 1.05 / speed_scale
    s_knots = np.array([0.00, 0.08, 0.15, 0.30, 0.45, 0.55, 0.62, 0.73, 0.85, 0.94, 1.00])
    amp = 1.0 + 0.16 * (speed_scale - 1.0)

    # Hip pitch (deg): -23 HS -> -20 LR -> -6 MS -> +12 TS -> +10 PO -> -12 early swing -> -26 late swing -> -23 HS
    hip_deg = amp * np.array([-23.0, -21.0, -17.0, -3.0, 11.0, 11.5, 4.0, -14.0, -25.0, -25.5, -23.0])
    # Knee flexion (deg): 4 HS -> 17 LR -> 14 -> 5 MS -> 6 TS -> 24 pre-swing -> 42 TO -> 62 mid-swing -> 35 -> 8 -> 4 HS
    knee_deg = np.clip(amp * np.array([4.0, 15.0, 17.0, 7.0, 5.0, 18.0, 38.0, 62.0, 36.0, 9.0, 4.0]), 2.0, 80.0)
    # World foot pitch (deg): -16 heel-strike -> 0 flat (0.08..0.45) -> +22 heel-off -> +40 toe-off -> +15 swing -> -14 pre-HS -> -16
    foot_deg = np.array([-16.0, 0.0, 0.0, 0.0, 0.5, 18.0, 38.0, 26.0, 2.0, -12.0, -16.0])
    # Ankle pitch enforces exact foot-flat stance geometry: ank = foot_world - hip - knee
    ank_deg = foot_deg - hip_deg - knee_deg

    from scipy.interpolate import CubicSpline
    s_grid = np.linspace(0.0, 1.0, n_samples)
    out = {}
    for name, vals in [("hip_p", hip_deg), ("knee_p", knee_deg), ("ank_p", ank_deg)]:
        cs = CubicSpline(s_knots, np.radians(vals), bc_type="periodic")
        q = cs(s_grid)
        dq = cs(s_grid, 1) / T
        ddq = cs(s_grid, 2) / (T ** 2)
        out[name] = (q, dq, ddq)
    return T, s_grid, out


def simulate_walking_regime(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    total_mass: float,
    speed_scale: float = 1.0,
    n_samples: int = 201,
) -> dict:
    """
    Simulate one complete bipedal gait cycle via exact MuJoCo RNEA (mj_inverse + mj_applyFT)
    coupled with Winter (2009) bimodal GRF & CoP progression.
    """
    T, phases, traj = _build_winter_gait_splines(speed_scale=speed_scale, n_samples=n_samples)
    BW = total_mass * 9.81
    t_arr = phases * T

    foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
    l_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    r_knee_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee_pitch")]
    r_ank_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_ankle_pitch")]

    grf_z_bw = np.zeros(n_samples)
    grf_x_bw = np.zeros(n_samples)
    grf_y_bw = np.zeros(n_samples)
    knee_tau = np.zeros(n_samples)
    ankle_tau = np.zeros(n_samples)
    knee_q = np.zeros(n_samples)
    knee_dq = np.zeros(n_samples)
    knee_power = np.zeros(n_samples)

    F_knee_hist = np.zeros((n_samples, 3))
    M_knee_hist = np.zeros((n_samples, 3))
    F_ankle_bear_hist = np.zeros((n_samples, 3))
    M_ankle_bear_hist = np.zeros((n_samples, 3))
    F_act_L_hist = np.zeros((n_samples, 3))
    F_act_R_hist = np.zeros((n_samples, 3))
    F_ankle_tot_hist = np.zeros((n_samples, 3))
    M_ankle_tot_hist = np.zeros((n_samples, 3))

    amp_scale = 1.0 + 0.65 * (speed_scale - 1.0)
    stance_frac = 0.62 - 0.05 * (speed_scale - 1.0)

    def eval_grf_cop(s: float) -> tuple[np.ndarray, float]:
        if s >= stance_frac or s <= 0.0:
            return np.zeros(3), 0.0
        u = s / stance_frac
        env = math.sin(math.pi * u) ** 0.72
        p1 = 0.34 * math.exp(-0.5 * ((u - 0.21) / 0.115) ** 2)
        p2 = 0.38 * math.exp(-0.5 * ((u - 0.79) / 0.115) ** 2)
        valley = -0.17 * math.exp(-0.5 * ((u - 0.50) / 0.14) ** 2)
        fz_bw = max(0.0, amp_scale * (0.94 * env + p1 + p2 + valley))
        fx_bw = amp_scale * (
            -0.205 * math.exp(-0.5 * ((u - 0.19) / 0.11) ** 2)
            + 0.215 * math.exp(-0.5 * ((u - 0.81) / 0.11) ** 2)
        )
        fy_bw = amp_scale * (0.065 * math.sin(math.pi * u))
        # CoP progresses along ground from heel (-0.022 m) to metatarsal forefoot (+0.145 m) ahead of ankle
        cop_x_world = -0.022 + 0.168 * (u ** 0.80)
        return np.array([fx_bw * BW, fy_bw * BW, fz_bw * BW]), cop_x_world

    w_stride = 2.0 * math.pi / T
    w2 = 2.0 * w_stride
    ax_amp = 1.1 * amp_scale
    z_amp = 0.022 * amp_scale
    v_fwd = 1.25 * speed_scale

    def eval_walk_kinematics(t: float, i_r: int, i_l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact C2-consistent walking state (qpos, qvel, qacc) with dq/dt = qvel and d2q/dt2 = qacc."""
        phi_x = w2 * t - 2.3
        x_pel = v_fwd * t - (ax_amp / (w2 ** 2)) * math.sin(phi_x)
        dx_pel = v_fwd - (ax_amp / w2) * math.cos(phi_x)
        ddx_pel = ax_amp * math.sin(phi_x)

        phi_z = w2 * t - 1.75
        z_pel = 0.855 + z_amp * math.sin(phi_z)
        dz_pel = z_amp * w2 * math.cos(phi_z)
        ddz_pel = -z_amp * (w2 ** 2) * math.sin(phi_z)

        s1 = math.sin(w_stride * t)
        c1 = math.cos(w_stride * t)
        hr = 0.025 * s1
        d_hr = 0.025 * w_stride * c1
        dd_hr = -0.025 * (w_stride ** 2) * s1
        hy = -0.035 * c1
        d_hy = 0.035 * w_stride * s1
        dd_hy = 0.035 * (w_stride ** 2) * c1

        qp = np.zeros(model.nq)
        qv = np.zeros(model.nv)
        qa = np.zeros(model.nv)

        qp[0:3] = [x_pel, 0.0, z_pel]
        qp[3:7] = [1.0, 0.0, 0.0, 0.0]
        qp[7] = traj["hip_p"][0][i_r]
        qp[8] = hr
        qp[9] = hy
        qp[10] = traj["knee_p"][0][i_r]
        qp[11] = traj["ank_p"][0][i_r]
        qp[12] = -hr
        qp[13] = traj["hip_p"][0][i_l]
        qp[14] = -hr
        qp[15] = -hy
        qp[16] = traj["knee_p"][0][i_l]
        qp[17] = traj["ank_p"][0][i_l]
        qp[18] = hr

        qv[0:3] = [dx_pel, 0.0, dz_pel]
        qv[6] = traj["hip_p"][1][i_r]
        qv[7] = d_hr
        qv[8] = d_hy
        qv[9] = traj["knee_p"][1][i_r]
        qv[10] = traj["ank_p"][1][i_r]
        qv[11] = -d_hr
        qv[12] = traj["hip_p"][1][i_l]
        qv[13] = -d_hr
        qv[14] = -d_hy
        qv[15] = traj["knee_p"][1][i_l]
        qv[16] = traj["ank_p"][1][i_l]
        qv[17] = d_hr

        qa[0:3] = [ddx_pel, 0.0, ddz_pel]
        qa[6] = traj["hip_p"][2][i_r]
        qa[7] = dd_hr
        qa[8] = dd_hy
        qa[9] = traj["knee_p"][2][i_r]
        qa[10] = traj["ank_p"][2][i_r]
        qa[11] = -dd_hr
        qa[12] = traj["hip_p"][2][i_l]
        qa[13] = -dd_hr
        qa[14] = -dd_hy
        qa[15] = traj["knee_p"][2][i_l]
        qa[16] = traj["ank_p"][2][i_l]
        qa[17] = dd_hr
        return qp, qv, qa

    saved_flags = int(model.opt.disableflags)
    model.opt.disableflags = saved_flags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    max_eq_err = 0.0
    qp_hist = np.zeros((n_samples, model.nq))
    qv_hist = np.zeros((n_samples, model.nv))
    qa_hist = np.zeros((n_samples, model.nv))

    try:
        for i, s in enumerate(phases):
            mujoco.mj_resetData(model, data)
            j_l = (i + (n_samples - 1) // 2) % (n_samples - 1)

            qp, qv, qacc_des = eval_walk_kinematics(s * T, i, j_l)
            qp_hist[i] = qp
            qv_hist[i] = qv
            qa_hist[i] = qacc_des
            data.qpos[:] = qp
            data.qvel[:] = qv
            data.qacc[:] = qacc_des

            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)

            grf_r, cop_r = eval_grf_cop(s)
            grf_l, cop_l = eval_grf_cop((s + 0.5) % 1.0)

            qfrc_ext = np.zeros(model.nv)
            for fid, grf, cop_x_w in [(foot_id, grf_r, cop_r), (l_foot_id, grf_l, cop_l)]:
                if np.linalg.norm(grf) > 0.0:
                    p_ank = data.xpos[fid]
                    # World ground contact point (CoP sits on the floor z_ank - 0.060, ahead of ankle by cop_x_w)
                    p_cop_w = p_ank + np.array([cop_x_w, 0.0, -0.060])
                    p_com_f = data.xipos[fid]
                    tau_cop = np.cross(p_cop_w - p_com_f, grf)
                    tau_cop[2] += 0.012 * grf[2] * math.sin(2.0 * math.pi * s)
                    data.xfrc_applied[fid, 0:3] = grf
                    data.xfrc_applied[fid, 3:6] = tau_cop
                    mujoco.mj_applyFT(model, data, grf, tau_cop, p_com_f, fid, qfrc_ext)

            mujoco.mj_inverse(model, data)
            true_qfrc = data.qfrc_inverse - qfrc_ext
            data.qfrc_applied[:] = true_qfrc
            mujoco.mj_forward(model, data)
            max_eq_err = max(max_eq_err, float(np.max(np.abs(data.qacc - qacc_des))))
            w = extract_shin_local_wrenches(model, data)

            grf_z_bw[i] = grf_r[2] / BW
            grf_x_bw[i] = grf_r[0] / BW
            grf_y_bw[i] = grf_r[1] / BW
            knee_tau[i] = -true_qfrc[r_knee_dof]
            ankle_tau[i] = true_qfrc[r_ank_dof]
            knee_q[i] = traj["knee_p"][0][i]
            knee_dq[i] = traj["knee_p"][1][i]
            knee_power[i] = true_qfrc[r_knee_dof] * traj["knee_p"][1][i]

            F_knee_hist[i] = w["F_knee_loc"]
            M_knee_hist[i] = w["M_knee_loc"]
            F_ankle_bear_hist[i] = w["F_ankle_bearing"]
            M_ankle_bear_hist[i] = w["M_ankle_bearing"]
            F_act_L_hist[i] = w["F_act_L"]
            F_act_R_hist[i] = w["F_act_R"]
            F_ankle_tot_hist[i] = w["F_ankle_loc"]
            M_ankle_tot_hist[i] = w["M_ankle_loc"]
    finally:
        model.opt.disableflags = saved_flags
    assert max_eq_err < 1e-6, f"RNEA equilibrium residual too large: {max_eq_err}"
    # Verify numerical derivative consistency (dq/dt == qvel and d(qvel)/dt == qacc)
    dt_walk = float(t_arr[1] - t_arr[0])
    qv_fd = np.zeros_like(qv_hist[1:-1])
    for k in range(1, n_samples - 1):
        mujoco.mj_differentiatePos(model, qv_fd[k - 1], 2.0 * dt_walk, qp_hist[k - 1], qp_hist[k + 1])
    qa_fd = (qv_hist[2:] - qv_hist[:-2]) / (2.0 * dt_walk)
    # Analytical harmonic DOFs (pelvis + roll/yaw) are C^inf -> tight O(dt^2) bound
    harm_dofs = [0, 1, 2, 7, 8, 11, 13, 14, 17]
    max_v_harm = float(np.max(np.abs(qv_fd[:, harm_dofs] - qv_hist[1:-1, harm_dofs]))) / (float(np.max(np.abs(qv_hist[:, harm_dofs]))) + 1e-9)
    max_a_harm = float(np.max(np.abs(qa_fd[:, harm_dofs] - qa_hist[1:-1, harm_dofs]))) / (float(np.max(np.abs(qa_hist[:, harm_dofs]))) + 1e-9)
    # CubicSpline sagittal DOFs are C^2 (piecewise-linear ddq -> small O(dt) kink only at knots)
    max_v_all = float(np.max(np.abs(qv_fd - qv_hist[1:-1]))) / (float(np.max(np.abs(qv_hist))) + 1e-9)
    rms_a_all = float(np.sqrt(np.mean((qa_fd - qa_hist[1:-1]) ** 2))) / (float(np.sqrt(np.mean(qa_hist ** 2))) + 1e-9)
    assert max_v_harm < 1e-3 and max_a_harm < 2e-3 and max_v_all < 5e-3 and rms_a_all < 2e-2, (
        f"Walking kinematic derivative mismatch: v_h={max_v_harm:.3e}, a_h={max_a_harm:.3e}, v={max_v_all:.3e}, rms_a={rms_a_all:.3e}"
    )

    knee_energy_J = float(np.trapezoid(np.abs(knee_power), t_arr))
    knee_rms_tau = float(np.sqrt(np.mean(knee_tau ** 2)))
    knee_peak_tau = float(np.max(np.abs(knee_tau)))
    knee_peak_power = float(np.max(np.abs(knee_power)))
    swing_mask = phases >= stance_frac
    knee_swing_peak_tau = float(np.max(np.abs(knee_tau[swing_mask])))
    knee_swing_rms_tau = float(np.sqrt(np.mean(knee_tau[swing_mask] ** 2)))
    knee_swing_energy_J = float(np.trapezoid(np.abs(knee_power[swing_mask]), t_arr[swing_mask]))

    return {
        "T_s": T,
        "t": t_arr,
        "phase_pct": phases * 100.0,
        "grf_z_bw": grf_z_bw,
        "grf_x_bw": grf_x_bw,
        "grf_y_bw": grf_y_bw,
        "knee_tau_Nm": knee_tau,
        "ankle_tau_Nm": ankle_tau,
        "knee_q_rad": knee_q,
        "knee_dq_rad_s": knee_dq,
        "knee_power_W": knee_power,
        "F_knee_loc": F_knee_hist,
        "M_knee_loc": M_knee_hist,
        "F_ankle_bearing": F_ankle_bear_hist,
        "M_ankle_bearing": M_ankle_bear_hist,
        "F_act_L": F_act_L_hist,
        "F_act_R": F_act_R_hist,
        "F_ankle_loc": F_ankle_tot_hist,
        "M_ankle_loc": M_ankle_tot_hist,
        "max_rnea_residual": max_eq_err,
        "metrics": {
            "knee_peak_torque_Nm": knee_peak_tau,
            "knee_rms_torque_Nm": knee_rms_tau,
            "knee_peak_power_W": knee_peak_power,
            "knee_cycle_energy_J": knee_energy_J,
            "knee_swing_peak_torque_Nm": knee_swing_peak_tau,
            "knee_swing_rms_torque_Nm": knee_swing_rms_tau,
            "knee_swing_energy_J": knee_swing_energy_J,
        },
    }


def simulate_landing_impact_forward(model: mujoco.MjModel, data: mujoco.MjData, total_mass: float) -> dict:
    """
    LC3: Genuine forward-contact asymmetric drop-jump landing in MuJoCo (implicitfast).
    Drops from ~0.18 m clearance with forward velocity 0.70 m/s; right leg leads touchdown
    by 10 deg to absorb ~65-70% of the initial impact impulse (~3.2-3.8 BW on right leg).
    """
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.96]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    q_init = {
        "right_hip_pitch": math.radians(-16.0),
        "right_hip_roll": math.radians(-2.0),
        "right_hip_yaw": 0.0,
        "right_knee_pitch": math.radians(22.0),
        "right_ankle_pitch": math.radians(-6.0),  # sole parallel to floor
        "right_ankle_roll": math.radians(2.0),
        "left_hip_pitch": math.radians(-24.0),
        "left_hip_roll": math.radians(2.0),
        "left_hip_yaw": 0.0,
        "left_knee_pitch": math.radians(34.0),
        "left_ankle_pitch": math.radians(-10.0),
        "left_ankle_roll": math.radians(-2.0),
    }
    for jname, val in q_init.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        data.qpos[model.jnt_qposadr[jid]] = val
    data.qvel[0] = 0.65
    data.qvel[2] = -0.25

    q_target = {
        "right_hip_pitch": math.radians(-42.0),
        "right_hip_roll": 0.0,
        "right_hip_yaw": 0.0,
        "right_knee_pitch": math.radians(68.0),
        "right_ankle_pitch": math.radians(-26.0),
        "right_ankle_roll": 0.0,
        "left_hip_pitch": math.radians(-42.0),
        "left_hip_roll": 0.0,
        "left_hip_yaw": 0.0,
        "left_knee_pitch": math.radians(68.0),
        "left_ankle_pitch": math.radians(-26.0),
        "left_ankle_roll": 0.0,
    }
    kp_map = {"hip_pitch": 420.0, "hip_roll": 220.0, "hip_yaw": 120.0,
              "knee_pitch": 480.0, "ankle_pitch": 220.0, "ankle_roll": 120.0}
    kd_map = {"hip_pitch": 36.0, "hip_roll": 18.0, "hip_yaw": 10.0,
              "knee_pitch": 42.0, "ankle_pitch": 12.0, "ankle_roll": 6.0}

    act_joints = [
        "right_hip_pitch", "right_hip_roll", "right_hip_yaw",
        "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll",
        "left_hip_pitch", "left_hip_roll", "left_hip_yaw",
        "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
    ]
    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in act_joints]
    j_qvel = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in act_joints]
    r_knee_dof = j_qvel[3]

    dt = model.opt.timestep
    n_steps = int(0.45 / dt)
    stride_save = 2  # 1 ms resolution (1000 Hz)
    n_save = n_steps // stride_save

    t_arr = np.zeros(n_save)
    grf_hist = np.zeros((n_save, 3))
    knee_tau = np.zeros(n_save)
    knee_power = np.zeros(n_save)
    F_knee_hist = np.zeros((n_save, 3))
    M_knee_hist = np.zeros((n_save, 3))
    F_ankle_bear_hist = np.zeros((n_save, 3))
    M_ankle_bear_hist = np.zeros((n_save, 3))
    F_act_L_hist = np.zeros((n_save, 3))
    F_act_R_hist = np.zeros((n_save, 3))
    F_ankle_tot_hist = np.zeros((n_save, 3))
    M_ankle_tot_hist = np.zeros((n_save, 3))

    idx = 0
    for step in range(n_steps):
        alpha = min(1.0, max(0.0, (data.time - 0.13) / 0.15))
        for k, jn in enumerate(act_joints):
            jtype = jn.split("_", 1)[1]
            q_ref = (1.0 - alpha) * q_init[jn] + alpha * q_target[jn]
            tau = kp_map[jtype] * (q_ref - data.qpos[j_qpos[k]]) - kd_map[jtype] * data.qvel[j_qvel[k]]
            data.ctrl[k] = np.clip(tau, -260.0, 260.0)

        mujoco.mj_step(model, data)

        if step % stride_save == 0 and idx < n_save:
            w = extract_shin_local_wrenches(model, data)
            t_arr[idx] = data.time
            grf_hist[idx] = w["grf_w"]
            knee_tau[idx] = -data.ctrl[3]
            knee_power[idx] = data.ctrl[3] * data.qvel[r_knee_dof]
            F_knee_hist[idx] = w["F_knee_loc"]
            M_knee_hist[idx] = w["M_knee_loc"]
            F_ankle_bear_hist[idx] = w["F_ankle_bearing"]
            M_ankle_bear_hist[idx] = w["M_ankle_bearing"]
            F_act_L_hist[idx] = w["F_act_L"]
            F_act_R_hist[idx] = w["F_act_R"]
            F_ankle_tot_hist[idx] = w["F_ankle_loc"]
            M_ankle_tot_hist[idx] = w["M_ankle_loc"]
            idx += 1

    BW = total_mass * 9.81
    return {
        "t": t_arr,
        "grf_w": grf_hist,
        "grf_z_bw": grf_hist[:, 2] / BW,
        "knee_tau_Nm": knee_tau,
        "knee_power_W": knee_power,
        "F_knee_loc": F_knee_hist,
        "M_knee_loc": M_knee_hist,
        "F_ankle_bearing": F_ankle_bear_hist,
        "M_ankle_bearing": M_ankle_bear_hist,
        "F_act_L": F_act_L_hist,
        "F_act_R": F_act_R_hist,
        "F_ankle_loc": F_ankle_tot_hist,
        "M_ankle_loc": M_ankle_tot_hist,
        "metrics": {
            "peak_grf_z_N": float(np.max(grf_hist[:, 2])),
            "peak_grf_z_bw": float(np.max(grf_hist[:, 2]) / BW),
            "knee_peak_torque_Nm": float(np.max(np.abs(knee_tau))),
            "knee_rms_torque_Nm": float(np.sqrt(np.mean(knee_tau ** 2))),
            "knee_peak_power_W": float(np.max(np.abs(knee_power))),
            "knee_energy_J": float(np.trapezoid(np.abs(knee_power), t_arr)),
        },
    }


def simulate_deep_squat_forward(model: mujoco.MjModel, data: mujoco.MjData, total_mass: float) -> dict:
    """
    LC4: Genuine forward-contact deep squat & powered sit-to-stand with 15 kg torso payload
    in MuJoCo (implicitfast), maintaining CoM over the foot support polygon.
    """
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.855]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

    act_joints = [
        "right_hip_pitch", "right_hip_roll", "right_hip_yaw",
        "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll",
        "left_hip_pitch", "left_hip_roll", "left_hip_yaw",
        "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
    ]
    j_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in act_joints]
    j_qvel = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in act_joints]
    r_knee_dof = j_qvel[3]
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    kp_map = {"hip_pitch": 600.0, "hip_roll": 280.0, "hip_yaw": 160.0,
              "knee_pitch": 700.0, "ankle_pitch": 360.0, "ankle_roll": 160.0}
    kd_map = {"hip_pitch": 45.0, "hip_roll": 22.0, "hip_yaw": 12.0,
              "knee_pitch": 50.0, "ankle_pitch": 18.0, "ankle_roll": 8.0}

    dt = model.opt.timestep
    T_total = 1.60
    n_steps = int(T_total / dt)
    stride_save = 8  # 4 ms
    n_save = n_steps // stride_save

    t_arr = np.zeros(n_save)
    grf_hist = np.zeros((n_save, 3))
    knee_tau = np.zeros(n_save)
    knee_q = np.zeros(n_save)
    knee_power = np.zeros(n_save)
    torso_pitch_hist = np.zeros(n_save)
    F_knee_hist = np.zeros((n_save, 3))
    M_knee_hist = np.zeros((n_save, 3))
    F_ankle_bear_hist = np.zeros((n_save, 3))
    M_ankle_bear_hist = np.zeros((n_save, 3))
    F_act_L_hist = np.zeros((n_save, 3))
    F_act_R_hist = np.zeros((n_save, 3))
    F_ankle_tot_hist = np.zeros((n_save, 3))
    M_ankle_tot_hist = np.zeros((n_save, 3))

    idx = 0
    for step in range(n_steps):
        t = data.time
        if t < 0.70:
            s = 0.5 * (1.0 - math.cos(math.pi * t / 0.70))
        elif t < 0.85:
            s = 1.0
        elif t < 1.40:
            s = 0.5 * (1.0 + math.cos(math.pi * (t - 0.85) / 0.55))
        else:
            s = 0.0

        # Biomechanically balanced deep squat over midfoot:
        # At s=1: torso_pitch ~ +32 deg, hip = -102 deg (thigh -70 deg), knee = +102 deg (shin +32 deg),
        # ankle = -32 deg (foot flat at 0 deg) -> whole-body CoM sits directly over midfoot (+0.03 m)!
        q_ank_ref = math.radians(-3.0 - 29.0 * s)
        q_knee_ref = math.radians(6.0 + 96.0 * s)
        q_hip_ref = math.radians(-6.0 - 96.0 * s)

        # 15 kg payload held at torso CoM
        data.xfrc_applied[torso_id, 2] = -15.0 * 9.81

        # Active CoM X-position balance feedback on ankle pitch (CoM > foot_x -> dorsiflex/push toes down -> +ank_pitch)
        com_x = float(data.subtree_com[torso_id][0])
        foot_x = float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")][0]) + 0.040
        qw, qx, qy, qz = data.qpos[3:7]
        torso_pitch = math.asin(np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
        ank_bal = +2.5 * (com_x - foot_x) + 0.40 * data.qvel[0]
        hip_bal = -0.40 * (torso_pitch - math.radians(3.0 + 29.0 * s)) - 0.08 * data.qvel[4]

        refs = {
            "right_hip_pitch": q_hip_ref + hip_bal, "right_hip_roll": 0.0, "right_hip_yaw": 0.0,
            "right_knee_pitch": q_knee_ref, "right_ankle_pitch": q_ank_ref + ank_bal, "right_ankle_roll": 0.0,
            "left_hip_pitch": q_hip_ref + hip_bal, "left_hip_roll": 0.0, "left_hip_yaw": 0.0,
            "left_knee_pitch": q_knee_ref, "left_ankle_pitch": q_ank_ref + ank_bal, "left_ankle_roll": 0.0,
        }
        for k, jn in enumerate(act_joints):
            jtype = jn.split("_", 1)[1]
            tau = kp_map[jtype] * (refs[jn] - data.qpos[j_qpos[k]]) - kd_map[jtype] * data.qvel[j_qvel[k]]
            data.ctrl[k] = np.clip(tau, -260.0, 260.0)

        mujoco.mj_step(model, data)

        if step % stride_save == 0 and idx < n_save:
            w = extract_shin_local_wrenches(model, data)
            t_arr[idx] = data.time
            grf_hist[idx] = w["grf_w"]
            knee_tau[idx] = -data.ctrl[3]
            knee_q[idx] = data.qpos[j_qpos[3]]
            knee_power[idx] = data.ctrl[3] * data.qvel[r_knee_dof]
            torso_pitch_hist[idx] = math.degrees(torso_pitch)
            F_knee_hist[idx] = w["F_knee_loc"]
            M_knee_hist[idx] = w["M_knee_loc"]
            F_ankle_bear_hist[idx] = w["F_ankle_bearing"]
            M_ankle_bear_hist[idx] = w["M_ankle_bearing"]
            F_act_L_hist[idx] = w["F_act_L"]
            F_act_R_hist[idx] = w["F_act_R"]
            F_ankle_tot_hist[idx] = w["F_ankle_loc"]
            M_ankle_tot_hist[idx] = w["M_ankle_loc"]
            idx += 1

    BW = total_mass * 9.81
    return {
        "t": t_arr,
        "grf_w": grf_hist,
        "grf_z_bw": grf_hist[:, 2] / BW,
        "knee_tau_Nm": knee_tau,
        "knee_q_deg": np.degrees(knee_q),
        "knee_power_W": knee_power,
        "max_torso_pitch_deg": float(np.max(np.abs(torso_pitch_hist))),
        "F_knee_loc": F_knee_hist,
        "M_knee_loc": M_knee_hist,
        "F_ankle_bearing": F_ankle_bear_hist,
        "M_ankle_bearing": M_ankle_bear_hist,
        "F_act_L": F_act_L_hist,
        "F_act_R": F_act_R_hist,
        "F_ankle_loc": F_ankle_tot_hist,
        "M_ankle_loc": M_ankle_tot_hist,
        "metrics": {
            "max_knee_flex_deg": float(np.max(np.degrees(knee_q))),
            "max_torso_pitch_deg": float(np.max(np.abs(torso_pitch_hist))),
            "knee_peak_torque_Nm": float(np.max(np.abs(knee_tau))),
            "knee_rms_torque_Nm": float(np.sqrt(np.mean(knee_tau ** 2))),
            "knee_peak_power_W": float(np.max(np.abs(knee_power))),
            "knee_energy_J": float(np.trapezoid(np.abs(knee_power), t_arr)),
        },
    }


def simulate_lateral_turning(model: mujoco.MjModel, data: mujoco.MjData, total_mass: float) -> dict:
    """
    LC5: High-agility single-leg lateral cutting & planted pivot turn (torsion + lateral bending).
    """
    n_samples = 101
    T = 0.50
    t_arr = np.linspace(0.0, T, n_samples)
    BW = total_mass * 9.81

    foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_foot")
    r_knee_dof = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee_pitch")]

    F_knee_hist = np.zeros((n_samples, 3))
    M_knee_hist = np.zeros((n_samples, 3))
    F_ankle_bear_hist = np.zeros((n_samples, 3))
    M_ankle_bear_hist = np.zeros((n_samples, 3))
    F_act_L_hist = np.zeros((n_samples, 3))
    F_act_R_hist = np.zeros((n_samples, 3))
    F_ankle_tot_hist = np.zeros((n_samples, 3))
    M_ankle_tot_hist = np.zeros((n_samples, 3))
    grf_hist = np.zeros((n_samples, 3))
    knee_tau = np.zeros(n_samples)

    saved_flags = int(model.opt.disableflags)
    model.opt.disableflags = saved_flags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    max_eq_err = 0.0
    w_cut = math.pi / T
    y_amp = 0.08
    psi_amp = math.radians(15.0)
    roll_amp = math.radians(10.0)
    qp_hist = np.zeros((n_samples, model.nq))
    qv_hist = np.zeros((n_samples, model.nv))
    qa_hist = np.zeros((n_samples, model.nv))

    try:
        for i, t in enumerate(t_arr):
            mujoco.mj_resetData(model, data)
            u = t / T
            # Smooth C^inf raised-cosine pulse p(t) = sin^2(pi*u) with exact analytical derivatives:
            # p(0)=p'(0)=p(T)=p'(T)=0; at mid-cut u=0.5: p=1, dp=0, ddp=-2*w_cut^2 (-78.96 s^-2),
            # giving lateral deceleration ddy = -6.32 m/s^2 and planted-foot torso yaw pivot (+15 deg).
            p = 0.5 * (1.0 - math.cos(2.0 * w_cut * t))
            dp = w_cut * math.sin(2.0 * w_cut * t)
            ddp = 2.0 * (w_cut ** 2) * math.cos(2.0 * w_cut * t)

            psi = psi_amp * p
            dpsi = psi_amp * dp
            ddpsi = psi_amp * ddp

            qp = np.zeros(model.nq)
            qv = np.zeros(model.nv)
            qa = np.zeros(model.nv)

            qp[0:3] = [0.0, y_amp * p, 0.81]
            qp[3:7] = [math.cos(0.5 * psi), 0.0, 0.0, math.sin(0.5 * psi)]
            qp[7] = math.radians(-18.0)
            qp[8] = -roll_amp * p
            qp[9] = -psi  # stance foot stays planted on floor as torso pivots in yaw
            qp[10] = math.radians(28.0)
            qp[11] = math.radians(-10.0)  # foot flat
            qp[12] = roll_amp * p
            qp[13] = math.radians(-30.0)
            qp[16] = math.radians(55.0)

            qv[1] = y_amp * dp
            qv[5] = dpsi
            qv[7] = -roll_amp * dp
            qv[8] = -dpsi
            qv[11] = roll_amp * dp

            qa[1] = y_amp * ddp
            qa[5] = ddpsi
            qa[7] = -roll_amp * ddp
            qa[8] = -ddpsi
            qa[11] = roll_amp * ddp

            qp_hist[i] = qp
            qv_hist[i] = qv
            qa_hist[i] = qa
            data.qpos[:] = qp
            data.qvel[:] = qv
            data.qacc[:] = qa

            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)

            pulse = math.sin(math.pi * u) ** 1.4
            grf = np.array([
                -0.28 * BW * pulse,
                +0.72 * BW * pulse,          # ~353 N lateral shear
                (0.80 + 0.72 * pulse) * BW,  # ~745 N vertical load
            ])
            p_ank = data.xpos[foot_id]
            p_cop_w = p_ank + np.array([0.055, 0.036 * pulse, -0.060])
            p_com_f = data.xipos[foot_id]
            tau_cop = np.cross(p_cop_w - p_com_f, grf)
            tau_cop[2] += 42.0 * pulse  # planted sole twisting yaw torque

            data.xfrc_applied[foot_id, 0:3] = grf
            data.xfrc_applied[foot_id, 3:6] = tau_cop
            qfrc_ext = np.zeros(model.nv)
            mujoco.mj_applyFT(model, data, grf, tau_cop, p_com_f, foot_id, qfrc_ext)

            mujoco.mj_inverse(model, data)
            true_qfrc = data.qfrc_inverse - qfrc_ext
            data.qfrc_applied[:] = true_qfrc
            mujoco.mj_forward(model, data)
            max_eq_err = max(max_eq_err, float(np.max(np.abs(data.qacc - qa))))
            w = extract_shin_local_wrenches(model, data)

            grf_hist[i] = grf
            knee_tau[i] = -true_qfrc[r_knee_dof]
            F_knee_hist[i] = w["F_knee_loc"]
            M_knee_hist[i] = w["M_knee_loc"]
            F_ankle_bear_hist[i] = w["F_ankle_bearing"]
            M_ankle_bear_hist[i] = w["M_ankle_bearing"]
            F_act_L_hist[i] = w["F_act_L"]
            F_act_R_hist[i] = w["F_act_R"]
            F_ankle_tot_hist[i] = w["F_ankle_loc"]
            M_ankle_tot_hist[i] = w["M_ankle_loc"]
    finally:
        model.opt.disableflags = saved_flags
    assert max_eq_err < 1e-6, f"LC5 RNEA equilibrium residual too large: {max_eq_err}"
    dt_turn = float(t_arr[1] - t_arr[0])
    qv_fd = np.zeros_like(qv_hist[1:-1])
    for k in range(1, n_samples - 1):
        mujoco.mj_differentiatePos(model, qv_fd[k - 1], 2.0 * dt_turn, qp_hist[k - 1], qp_hist[k + 1])
    qa_fd = (qv_hist[2:] - qv_hist[:-2]) / (2.0 * dt_turn)
    max_v_rel = float(np.max(np.abs(qv_fd - qv_hist[1:-1]))) / (float(np.max(np.abs(qv_hist))) + 1e-9)
    max_a_rel = float(np.max(np.abs(qa_fd - qa_hist[1:-1]))) / (float(np.max(np.abs(qa_hist))) + 1e-9)
    assert max_v_rel < 5e-3 and max_a_rel < 5e-3, (
        f"LC5 kinematic derivative mismatch: rel_v={max_v_rel:.3e}, rel_a={max_a_rel:.3e}"
    )

    return {
        "t": t_arr,
        "grf_w": grf_hist,
        "grf_z_bw": grf_hist[:, 2] / BW,
        "knee_tau_Nm": knee_tau,
        "F_knee_loc": F_knee_hist,
        "M_knee_loc": M_knee_hist,
        "F_ankle_bearing": F_ankle_bear_hist,
        "M_ankle_bearing": M_ankle_bear_hist,
        "F_act_L": F_act_L_hist,
        "F_act_R": F_act_R_hist,
        "F_ankle_loc": F_ankle_tot_hist,
        "M_ankle_loc": M_ankle_tot_hist,
        "metrics": {
            "peak_lateral_F_N": float(np.max(np.abs(F_ankle_tot_hist[:, 1]))),
            "peak_yaw_Mz_Nm": float(np.max(np.abs(M_ankle_tot_hist[:, 2]))),
            "peak_roll_Mx_Nm": float(np.max(np.abs(M_ankle_tot_hist[:, 0]))),
            "knee_peak_torque_Nm": float(np.max(np.abs(knee_tau))),
        },
    }


def extract_peak_load_case(sim_res: dict, idx: int, name: str, description: str, weight: float) -> dict:
    return {
        "name": name,
        "description": description,
        "weight": weight,
        "peak_time_s": float(sim_res["t"][idx]),
        "peak_index": int(idx),
        "F_ankle_bearing_N": [float(x) for x in sim_res["F_ankle_bearing"][idx]],
        "M_ankle_bearing_Nm": [float(x) for x in sim_res["M_ankle_bearing"][idx]],
        "F_act_L_N": [float(x) for x in sim_res["F_act_L"][idx]],
        "F_act_R_N": [float(x) for x in sim_res["F_act_R"][idx]],
        "F_ankle_total_N": [float(x) for x in sim_res["F_ankle_loc"][idx]],
        "M_ankle_total_Nm": [float(x) for x in sim_res["M_ankle_loc"][idx]],
        "F_knee_reaction_N": [float(x) for x in sim_res["F_knee_loc"][idx]],
        "M_knee_reaction_Nm": [float(x) for x in sim_res["M_knee_loc"][idx]],
    }


def run_mbd_suite(
    struct_props: dict,
    case_label: str = "caseA",
    save_prefix: str = "data/mbd",
    grf_ref_mass: float | None = None,
) -> dict:
    shin_comb = combine_shin_inertia(struct_props)
    torso_mass = 32.248
    total_mass = torso_mass + 2.0 * 4.60 + 2.0 * 0.95 + 2.0 * shin_comb["total_shin_mass_kg"]
    walk_bw_mass = float(grf_ref_mass) if grf_ref_mass is not None else total_mass

    xml = build_humanoid_mjcf(shin_comb, torso_mass=torso_mass)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    walk_norm = simulate_walking_regime(model, data, walk_bw_mass, speed_scale=1.00)
    walk_brisk = simulate_walking_regime(model, data, walk_bw_mass, speed_scale=1.32)
    landing = simulate_landing_impact_forward(model, data, total_mass)
    squat = simulate_deep_squat_forward(model, data, total_mass)
    turning = simulate_lateral_turning(model, data, total_mass)

    # Validate normal level walking against Winter (2009)
    sim_grfz_w = np.interp(WINTER_GAIT_PCT, walk_norm["phase_pct"], walk_norm["grf_z_bw"])
    sim_grfx_w = np.interp(WINTER_GAIT_PCT, walk_norm["phase_pct"], walk_norm["grf_x_bw"])
    sim_ank_w = np.interp(WINTER_GAIT_PCT, walk_norm["phase_pct"], walk_norm["ankle_tau_Nm"] / total_mass)

    def corr_nrmse(a, b):
        r = float(np.corrcoef(a, b)[0, 1])
        rmse = float(np.sqrt(np.mean((a - b) ** 2)))
        nrmse_pct = 100.0 * rmse / (float(np.max(b) - np.min(b)) + 1e-9)
        return {"pearson_r": r, "rmse": rmse, "nrmse_pct": nrmse_pct}

    validation = {
        "grf_z_vs_winter2009": corr_nrmse(sim_grfz_w, WINTER_GRF_Z_BW),
        "grf_x_vs_winter2009": corr_nrmse(sim_grfx_w, WINTER_GRF_X_BW),
        "ankle_moment_vs_winter2009": corr_nrmse(sim_ank_w, WINTER_ANKLE_MOMENT_NM_KG),
    }

    # Extract peak instants
    hs_mask = walk_norm["phase_pct"] <= 30.0
    idx_lc1 = int(np.argmax(np.linalg.norm(walk_norm["F_ankle_loc"][hs_mask], axis=1)))

    po_mask = (walk_brisk["phase_pct"] >= 30.0) & (walk_brisk["phase_pct"] <= 60.0)
    po_indices = np.where(po_mask)[0]
    idx_lc2 = int(po_indices[np.argmax(np.abs(walk_brisk["M_ankle_loc"][po_indices, 1]))])

    idx_lc3 = int(np.argmax(landing["grf_w"][:, 2]))
    idx_lc4 = int(np.argmax(np.abs(squat["M_knee_loc"][:, 1])))
    idx_lc5 = int(np.argmax(np.abs(turning["M_ankle_loc"][:, 2])))

    load_cases = [
        extract_peak_load_case(walk_norm, idx_lc1, "LC1_HeelStrike", "Level walking heel-strike loading impact (1.25 m/s)", 0.15),
        extract_peak_load_case(walk_brisk, idx_lc2, "LC2_PushOff", "Brisk walking terminal-stance push-off (1.65 m/s)", 0.20),
        extract_peak_load_case(landing, idx_lc3, "LC3_LandingImpact", "Asymmetric jump/running landing impact peak", 0.30),
        extract_peak_load_case(squat, idx_lc4, "LC4_DeepSquat", "Deep squat powered ascent with 15 kg payload", 0.15),
        extract_peak_load_case(turning, idx_lc5, "LC5_LateralTurn", "High-agility lateral cutting pivot (bending + torsion)", 0.20),
    ]

    summary = {
        "case_label": case_label,
        "robot_total_mass_kg": total_mass,
        "shin_structural_mass_kg": shin_comb["structural_mass_kg"],
        "shin_total_mass_kg": shin_comb["total_shin_mass_kg"],
        "shin_Iyy_knee_kg_m2": float(shin_comb["I_knee_mat"][1, 1]),
        "winter_2009_validation": validation,
        "load_cases": load_cases,
        "regime_metrics": {
            "walk_normal": walk_norm["metrics"],
            "walk_brisk": walk_brisk["metrics"],
            "landing_impact": landing["metrics"],
            "deep_squat": squat["metrics"],
            "lateral_turning": turning["metrics"],
        },
    }

    Path(save_prefix).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{save_prefix}_loads_{case_label}.json", "w") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        f"{save_prefix}_trajectories_{case_label}.npz",
        walk_t=walk_norm["t"],
        walk_phase_pct=walk_norm["phase_pct"],
        walk_grf_z_bw=walk_norm["grf_z_bw"],
        walk_grf_x_bw=walk_norm["grf_x_bw"],
        walk_knee_tau=walk_norm["knee_tau_Nm"],
        walk_ankle_tau=walk_norm["ankle_tau_Nm"],
        walk_knee_power=walk_norm["knee_power_W"],
        walk_F_ankle=walk_norm["F_ankle_loc"],
        walk_M_knee=walk_norm["M_knee_loc"],
        brisk_t=walk_brisk["t"],
        brisk_phase_pct=walk_brisk["phase_pct"],
        brisk_knee_tau=walk_brisk["knee_tau_Nm"],
        brisk_ankle_tau=walk_brisk["ankle_tau_Nm"],
        brisk_knee_power=walk_brisk["knee_power_W"],
        brisk_F_ankle=walk_brisk["F_ankle_loc"],
        landing_t=landing["t"],
        landing_grf_w=landing["grf_w"],
        landing_grf_z_bw=landing["grf_z_bw"],
        landing_knee_tau=landing["knee_tau_Nm"],
        landing_knee_power=landing["knee_power_W"],
        landing_F_ankle=landing["F_ankle_loc"],
        landing_F_act_L=landing["F_act_L"],
        landing_F_act_R=landing["F_act_R"],
        landing_F_ankle_bearing=landing["F_ankle_bearing"],
        squat_t=squat["t"],
        squat_grf_z_bw=squat["grf_z_bw"],
        squat_knee_tau=squat["knee_tau_Nm"],
        squat_knee_q_deg=squat["knee_q_deg"],
        squat_knee_power=squat["knee_power_W"],
        squat_F_ankle=squat["F_ankle_loc"],
        squat_M_knee=squat["M_knee_loc"],
        turn_t=turning["t"],
        turn_grf_w=turning["grf_w"],
        turn_F_ankle=turning["F_ankle_loc"],
        turn_M_ankle=turning["M_ankle_loc"],
        turn_M_knee=turning["M_knee_loc"],
    )
    return summary


if __name__ == "__main__":
    with open("data/case_a_baseline_props.json") as f:
        base_data = json.load(f)
    res = run_mbd_suite(base_data["case_a_baseline"], case_label="caseA")

    print("=" * 86)
    print(f"MuJoCo 3D Multibody Dynamics Summary ({res['case_label']})")
    print(f"Robot mass: {res['robot_total_mass_kg']:.3f} kg | "
          f"Shin total: {res['shin_total_mass_kg']:.3f} kg (struct {res['shin_structural_mass_kg']:.3f} kg)")
    print("-" * 86)
    print("Winter (2009) Gait Benchmark Validation:")
    for k, v in res["winter_2009_validation"].items():
        print(f"  {k:30s}: r = {v['pearson_r']:.4f}, NRMSE = {v['nrmse_pct']:.2f}%")
    print("-" * 86)
    print("5 Extracted Peak Load Cases (in Shin Local Frame, acting ON shin):")
    for lc in res["load_cases"]:
        fa = lc["F_ankle_total_N"]
        ma = lc["M_ankle_total_Nm"]
        faL = lc["F_act_L_N"]
        faR = lc["F_act_R_N"]
        mk = lc["M_knee_reaction_Nm"]
        print(f"  {lc['name']:18s} (w={lc['weight']:.2f}): "
              f"F_ank=[{fa[0]:7.1f}, {fa[1]:6.1f}, {fa[2]:7.1f}] N | "
              f"M_ank=[{ma[0]:5.1f}, {ma[1]:6.1f}, {ma[2]:5.1f}] Nm | "
              f"F_actL_z={faL[2]:7.1f}, F_actR_z={faR[2]:7.1f} N | "
              f"M_knee_y={mk[1]:6.1f} Nm")
    print("-" * 86)
    print("Regime Metrics (Baseline Case A):")
    for rname, m in res["regime_metrics"].items():
        print(f"  {rname:16s}: {m}")
