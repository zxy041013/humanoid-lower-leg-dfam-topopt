"""
Section 3.3 Experiment Runner:
  Stage 1 (`ablation`):
    - Reference bounds (full solid C_min, uniform fv=0.28 C_max) & Case A baseline evaluation
    - Case B: Single-load-case optimization (LC3 LandingImpact only, no DfAM, fv=0.28)
    - Case C: Multi-load-case optimization (LC1-LC5 compromise programming, no DfAM, fv=0.28)
    - Case D: Proposed DfAM method (LC1-LC5 compromise + Langelaar 45 deg AM filter, fv=0.28)
  Stage 2 (`pareto`):
    - Volume fraction Pareto sweep: fv in {0.25, 0.30, 0.35, 0.40} at theta=45 deg
    - Overhang threshold sweep: theta in {35, 55} deg at fv=0.28
    - Voxel mesh convergence study: coarse h=4.0 mm & fine h=2.5 mm (comparing with h=3.0 mm Case D)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path
import numpy as np

from cad.domain_geometry import build_half_voxel_domain, compute_inertial_properties
from topopt.mg_solver import hex8_unit_stiffness
from topopt.optimizer import (
    NU_ALSI10MG,
    build_density_filter_matrix,
    build_am_base_mask,
    build_bcs_and_loads,
    evaluate_design_compliances,
    run_topology_optimization,
)


MBD_JSON = "data/mbd_loads_caseA.json"
OUT_DIR = Path("results/topopt")


def compute_reference_and_case_a(dom, bc_data, ref_fv: float = 0.28) -> dict:
    Ke = hex8_unit_stiffness(dom.h_mm * 1e-3, NU_ALSI10MG)
    C_min, _, _, _ = evaluate_design_compliances(dom, Ke, bc_data, dom.active.astype(float), tol=1e-6)
    xi_unif = np.where(dom.non_design, 1.0, np.where(dom.design, ref_fv, 0.0))
    C_max, _, _, _ = evaluate_design_compliances(dom, Ke, bc_data, xi_unif, tol=1e-6)
    C_caseA, _, _, _ = evaluate_design_compliances(dom, Ke, bc_data, dom.case_a_solid.astype(float), tol=1e-6)

    w = np.array([lc["weight"] for lc in bc_data["cases"]])
    w /= np.sum(w)
    F_caseA = float(sum((w[k] ** 2) * (max((C_caseA[k] - C_min[k]) / (C_max[k] - C_min[k]), 1e-9) ** 2) for k in range(5)) ** 0.5)
    props_A = compute_inertial_properties(dom, dom.case_a_solid.astype(float))

    ref = {
        "h_mm": dom.h_mm,
        "grid_half": [dom.nx, dom.ny_half, dom.nz],
        "C_min_solid_J": [float(c) for c in C_min],
        "C_max_unif_J": [float(c) for c in C_max],
        "CaseA_C_all5_J": [float(c) for c in C_caseA],
        "CaseA_F_all5": F_caseA,
        "CaseA_inertial": props_A,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"reference_h{dom.h_mm:.1f}.json", "w") as f:
        json.dump(ref, f, indent=2)

    # Also save Case A binary field for unified downstream CAD / FEA / DfAM processing
    np.savez_compressed(
        OUT_DIR / "CaseA_baseline.npz",
        xi_continuous=dom.case_a_solid.astype(np.float64),
        xi_binary=dom.case_a_solid.astype(np.float64),
        threshold=0.5,
        h_mm=dom.h_mm,
        x0_mm=dom.x0_mm,
        z0_mm=dom.z0_mm,
    )
    print(f"Reference bounds (h={dom.h_mm} mm):")
    print(f"  C_min (solid)   : {[round(c, 5) for c in C_min]}")
    print(f"  C_max (fv=0.28) : {[round(c, 5) for c in C_max]}")
    print(f"  Case A (base)   : {[round(c, 5) for c in C_caseA]} | F5={F_caseA:.4f} | Mass={props_A['mass_kg']:.3f} kg")
    return ref


def run_ablation():
    dom = build_half_voxel_domain(h_mm=3.0)
    bc_data = build_bcs_and_loads(dom, MBD_JSON)
    H_filt = build_density_filter_matrix(dom, r_min_vox=1.8)
    base_mask = build_am_base_mask(dom)

    ref = compute_reference_and_case_a(dom, bc_data, ref_fv=0.28)
    C_min, C_max = ref["C_min_solid_J"], ref["C_max_unif_J"]

    sched_85 = [(0, 1.0), (20, 2.0), (38, 4.0), (55, 8.0), (70, 16.0)]

    # Case B: Single-load-case optimization (LC3 LandingImpact = index 2, no AM)
    res_B = run_topology_optimization(
        run_name="CaseB_singleLC_noAM",
        dom=dom, bc_data=bc_data, H_filt=H_filt, base_mask=base_mask,
        C_min_ref=C_min, C_max_ref=C_max,
        target_fv=0.28, use_am_filter=False, active_case_indices=[2],
        n_iters=85, beta_schedule=sched_85, out_dir=OUT_DIR,
    )

    # Case C: Multi-load-case optimization (LC1-LC5, no AM -> stiffness upper bound)
    res_C = run_topology_optimization(
        run_name="CaseC_multiLC_noAM",
        dom=dom, bc_data=bc_data, H_filt=H_filt, base_mask=base_mask,
        C_min_ref=C_min, C_max_ref=C_max,
        target_fv=0.28, use_am_filter=False, active_case_indices=[0, 1, 2, 3, 4],
        n_iters=85, beta_schedule=sched_85, out_dir=OUT_DIR,
    )

    # Case D: Proposed DfAM method (LC1-LC5 + Langelaar 45 deg AM filter)
    res_D = run_topology_optimization(
        run_name="CaseD_multiLC_AM45",
        dom=dom, bc_data=bc_data, H_filt=H_filt, base_mask=base_mask,
        C_min_ref=C_min, C_max_ref=C_max,
        target_fv=0.28, use_am_filter=True, am_angle=45, active_case_indices=[0, 1, 2, 3, 4],
        n_iters=90, beta_schedule=[(0, 1.0), (22, 2.0), (42, 4.0), (60, 8.0), (75, 16.0)],
        out_dir=OUT_DIR,
    )

    summary = {
        "reference": ref,
        "CaseB": {k: v for k, v in res_B.items() if k != "history"},
        "CaseC": {k: v for k, v in res_C.items() if k != "history"},
        "CaseD": {k: v for k, v in res_D.items() if k != "history"},
    }
    with open(OUT_DIR / "ablation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 86)
    print("FOUR-CASE ABLATION SUMMARY (h = 3.0 mm, Voxel Solver)")
    print("=" * 86)
    mA = ref["CaseA_inertial"]["mass_kg"]
    IA = ref["CaseA_inertial"]["I_knee_kg_m2"]["Iyy"]
    rows = [
        ("Case A (Baseline)", mA, IA, ref["CaseA_F_all5"], ref["CaseA_C_all5_J"]),
        ("Case B (Single-LC)", res_B["inertial_binary"]["mass_kg"], res_B["inertial_binary"]["I_knee_kg_m2"]["Iyy"], res_B["final_F_all5_binary"], res_B["C_all5_binary_J"]),
        ("Case C (Multi-LC)",  res_C["inertial_binary"]["mass_kg"], res_C["inertial_binary"]["I_knee_kg_m2"]["Iyy"], res_C["final_F_all5_binary"], res_C["C_all5_binary_J"]),
        ("Case D (Proposed)",  res_D["inertial_binary"]["mass_kg"], res_D["inertial_binary"]["I_knee_kg_m2"]["Iyy"], res_D["final_F_all5_binary"], res_D["C_all5_binary_J"]),
    ]
    for name, mass, Iyy, F5, C5 in rows:
        dm = 100.0 * (mass - mA) / mA
        dI = 100.0 * (Iyy - IA) / IA
        print(f"  {name:18s} | Mass={mass:.3f} kg ({dm:+5.1f}%) | Iyy_k={Iyy*1e3:5.2f} g*m2 ({dI:+5.1f}%) | "
              f"F5={F5:.4f} | C5={[round(c, 4) for c in C5]}")


def run_pareto_and_mesh_conv():
    # 1. Pareto sweeps at baseline resolution h = 3.0 mm
    dom = build_half_voxel_domain(h_mm=3.0)
    bc_data = build_bcs_and_loads(dom, MBD_JSON)
    H_filt = build_density_filter_matrix(dom, r_min_vox=1.8)
    base_mask = build_am_base_mask(dom)
    with open(OUT_DIR / "reference_h3.0.json") as f:
        ref = json.load(f)
    C_min, C_max = ref["C_min_solid_J"], ref["C_max_unif_J"]

    sched_65 = [(0, 1.0), (16, 2.0), (30, 4.0), (44, 8.0), (54, 16.0)]
    pareto_results = {}

    # Volume fraction sweep: 25%, 30%, 35%, 40% at theta=45 deg
    for fv in [0.25, 0.30, 0.35, 0.40]:
        rname = f"Pareto_fv{int(round(fv*100))}_AM45"
        res = run_topology_optimization(
            run_name=rname,
            dom=dom, bc_data=bc_data, H_filt=H_filt, base_mask=base_mask,
            C_min_ref=C_min, C_max_ref=C_max,
            target_fv=fv, use_am_filter=True, am_angle=45, active_case_indices=[0, 1, 2, 3, 4],
            n_iters=65, beta_schedule=sched_65, out_dir=OUT_DIR,
        )
        pareto_results[rname] = {k: v for k, v in res.items() if k != "history"}

    # Overhang angle threshold sweep: 35 deg and 55 deg at fv=0.28
    for ang in [35, 55]:
        rname = f"Pareto_fv28_AM{ang}"
        res = run_topology_optimization(
            run_name=rname,
            dom=dom, bc_data=bc_data, H_filt=H_filt, base_mask=base_mask,
            C_min_ref=C_min, C_max_ref=C_max,
            target_fv=0.28, use_am_filter=True, am_angle=ang, active_case_indices=[0, 1, 2, 3, 4],
            n_iters=65, beta_schedule=sched_65, out_dir=OUT_DIR,
        )
        pareto_results[rname] = {k: v for k, v in res.items() if k != "history"}

    # 2. Voxel mesh resolution convergence study (h=4.0 mm coarse & h=2.5 mm fine, keeping physical filter radius 5.4 mm!)
    mesh_conv = {}
    for h_val, label, nit in [(4.0, "MeshConv_h4.0_coarse", 65), (2.5, "MeshConv_h2.5_fine", 60)]:
        dom_m = build_half_voxel_domain(h_mm=h_val)
        bc_m = build_bcs_and_loads(dom_m, MBD_JSON)
        H_m = build_density_filter_matrix(dom_m, r_min_vox=5.4 / h_val)
        bm_m = build_am_base_mask(dom_m)
        ref_m = compute_reference_and_case_a(dom_m, bc_m, ref_fv=0.28)
        sched_m = [(0, 1.0), (15, 2.0), (28, 4.0), (40, 8.0), (50, 16.0)]
        res_m = run_topology_optimization(
            run_name=label,
            dom=dom_m, bc_data=bc_m, H_filt=H_m, base_mask=bm_m,
            C_min_ref=ref_m["C_min_solid_J"], C_max_ref=ref_m["C_max_unif_J"],
            target_fv=0.28, use_am_filter=True, am_angle=45, active_case_indices=[0, 1, 2, 3, 4],
            n_iters=nit, beta_schedule=sched_m, out_dir=OUT_DIR,
        )
        mesh_conv[label] = {
            "h_mm": h_val,
            "grid_half": [dom_m.nx, dom_m.ny_half, dom_m.nz],
            "active_voxels_full": int(2 * dom_m.active.sum()),
            "mass_kg": res_m["inertial_binary"]["mass_kg"],
            "Iyy_knee_kg_m2": res_m["inertial_binary"]["I_knee_kg_m2"]["Iyy"],
            "F5_cont": res_m["final_F_all5_continuous"],
            "F5_bin": res_m["final_F_all5_binary"],
            "C_all5_bin_J": res_m["C_all5_binary_J"],
            "runtime_s": res_m["runtime_s"],
        }

    with open(OUT_DIR / "pareto_and_meshconv_summary.json", "w") as f:
        json.dump({"pareto": pareto_results, "mesh_convergence": mesh_conv}, f, indent=2)
    print("\nSaved Pareto & Mesh Convergence results -> results/topopt/pareto_and_meshconv_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["ablation", "pareto", "all"], default="ablation")
    args = parser.parse_args()
    if args.stage in ("ablation", "all"):
        run_ablation()
    if args.stage in ("pareto", "all"):
        run_pareto_and_mesh_conv()
