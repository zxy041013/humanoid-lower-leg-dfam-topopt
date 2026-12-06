"""
Section 5.3: Closed-Loop Multibody Dynamics Verification (Case A Baseline vs. Case D Optimized).

Plugs the exact reconstructed continuous-CAD inertial properties (mass, CoM, full 3x3 inertia
tensor) of Case D (and Case A for exact CAD consistency) back into the Chapter 2 3D MuJoCo
bipedal humanoid model, keeping all non-structural hardware (1.15 kg ankle actuators/bearings)
and all other body segments identical.

Quantifies closed-loop reductions in:
  - Knee peak driving torque (N*m) [full cycle & swing phase]
  - Knee RMS driving torque (N*m)
  - Knee peak mechanical power (W)
  - Knee mechanical energy per stride / maneuver (J)
across Level Walking (1.25 m/s), Brisk Walking (1.65 m/s), Jump Landing Impact, and Deep Squat!
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import json
from pathlib import Path
import numpy as np

from dynamics.humanoid_mbd import run_mbd_suite


def run_closed_loop_comparison():
    cad_path = Path("results/cad_reconstruction_summary.json")
    with open(cad_path) as f:
        cad = json.load(f)

    res_A = run_mbd_suite(cad["CaseA"], case_label="closed_CaseA", save_prefix="results/closed_loop/mbd")
    res_D = run_mbd_suite(cad["CaseD"], case_label="closed_CaseD", save_prefix="results/closed_loop/mbd")
    # Secondary comparison holding foot-force profiles matched to Case A's body weight:
    res_D_matched = run_mbd_suite(
        cad["CaseD"],
        case_label="closed_CaseD_matchedGRF",
        save_prefix="results/closed_loop/mbd",
        grf_ref_mass=res_A["robot_total_mass_kg"],
    )

    comparison = {
        "CaseA_CAD": {
            "structural_mass_kg": cad["CaseA"]["mass_kg"],
            "total_shin_mass_kg": res_A["shin_total_mass_kg"],
            "Iyy_knee_struct_kg_m2": cad["CaseA"]["I_knee_kg_m2"]["Iyy"],
            "Iyy_knee_total_kg_m2": res_A["shin_Iyy_knee_kg_m2"],
        },
        "CaseD_CAD": {
            "structural_mass_kg": cad["CaseD"]["mass_kg"],
            "total_shin_mass_kg": res_D["shin_total_mass_kg"],
            "Iyy_knee_struct_kg_m2": cad["CaseD"]["I_knee_kg_m2"]["Iyy"],
            "Iyy_knee_total_kg_m2": res_D["shin_Iyy_knee_kg_m2"],
        },
        "regimes": {},
        "regimes_matched_foot_force": {},
    }

    print("=" * 90)
    print("SECTION 5.3: CLOSED-LOOP MULTIBODY DYNAMICS VERIFICATION (Case A vs. Case D)")
    print("=" * 90)
    mA, mD = cad["CaseA"]["mass_kg"], cad["CaseD"]["mass_kg"]
    IA, ID = cad["CaseA"]["I_knee_kg_m2"]["Iyy"], cad["CaseD"]["I_knee_kg_m2"]["Iyy"]
    print(f"Structural mass:     {mA:.3f} -> {mD:.3f} kg ({100*(mD-mA)/mA:+.2f}%)")
    print(f"Total shin assembly: {res_A['shin_total_mass_kg']:.3f} -> {res_D['shin_total_mass_kg']:.3f} kg "
          f"({100*(res_D['shin_total_mass_kg']-res_A['shin_total_mass_kg'])/res_A['shin_total_mass_kg']:+.2f}%)")
    print(f"Struct Iyy_knee:     {IA*1e3:.2f} -> {ID*1e3:.2f} g*m^2 ({100*(ID-IA)/IA:+.2f}%)")
    print(f"Assembly Iyy_knee:   {res_A['shin_Iyy_knee_kg_m2']*1e3:.2f} -> {res_D['shin_Iyy_knee_kg_m2']*1e3:.2f} g*m^2 "
          f"({100*(res_D['shin_Iyy_knee_kg_m2']-res_A['shin_Iyy_knee_kg_m2'])/res_A['shin_Iyy_knee_kg_m2']:+.2f}%)")
    print("-" * 90)

    for reg in ["walk_normal", "walk_brisk", "landing_impact", "deep_squat"]:
        m_a = res_A["regime_metrics"][reg]
        m_d = res_D["regime_metrics"][reg]
        reg_cmp = {}
        print(f"Regime: {reg}")
        for key in m_a:
            va, vd = float(m_a[key]), float(m_d[key])
            pct = 100.0 * (vd - va) / max(abs(va), 1e-9)
            reg_cmp[key] = {"CaseA": va, "CaseD": vd, "change_pct": pct}
            if "knee" in key:
                print(f"  {key:28s}: {va:8.3f} -> {vd:8.3f} ({pct:+6.2f}%)")
        comparison["regimes"][reg] = reg_cmp

    print("-" * 90)
    print("Secondary Comparison (Matched Foot-Force Profiles, BW fixed to Case A):")
    for reg in ["walk_normal", "walk_brisk"]:
        m_a = res_A["regime_metrics"][reg]
        m_dm = res_D_matched["regime_metrics"][reg]
        reg_cmp = {}
        print(f"Regime (matched GRF): {reg}")
        for key in m_a:
            va, vd = float(m_a[key]), float(m_dm[key])
            pct = 100.0 * (vd - va) / max(abs(va), 1e-9)
            reg_cmp[key] = {"CaseA": va, "CaseD": vd, "change_pct": pct}
            if "knee" in key:
                print(f"  {key:28s}: {va:8.3f} -> {vd:8.3f} ({pct:+6.2f}%)")
        comparison["regimes_matched_foot_force"][reg] = reg_cmp

    out_path = Path("results/closed_loop/closed_loop_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nSaved closed-loop comparison -> {out_path}")


if __name__ == "__main__":
    run_closed_loop_comparison()
