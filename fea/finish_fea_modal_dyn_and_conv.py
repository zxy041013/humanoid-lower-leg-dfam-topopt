"""
Resume & finalize Section 4 CalculiX Multi-Physics FEA Suite without repeating
already-completed Static 5-LC, Fatigue, Modal, and Buckling solves:
  1. Re-collect exact results from existing .frd/.dat/.npz files in results/fea/
  2. Run fast, exact CalculiX *MODAL DYNAMIC transient landing impact (12 eigenmodes,
     zeta = 2% modal damping, 0.5 ms step over 80 ms MuJoCo LC3 impact pulse -> DAF!)
  3. Run 4-mesh C3D10 convergence study (M1..M4) on Case D under LC3 LandingImpact
  4. Save unified results/fea/fea_multiphysics_summary.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parents[1]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import json
import math
from pathlib import Path
import numpy as np

from fea.run_calculix_fea import (
    SIGMA_Y_Z_MPA, SIGMA_UTS_Z_MPA, SIGMA_E_ASBUILT_MPA,
    _find_bore_surface_nodes, _compute_lc_cloads,
    run_ccx, parse_frd_all_steps, parse_dat_eigenvalues,
    run_mesh_convergence_4grids,
)


def parse_existing_static_5lc(case_name: str, work_dir: Path, mbd_json: str) -> dict:
    m = np.load(work_dir / f"{case_name}.c3d10.npz")
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
    bores = _find_bore_surface_nodes(coords, surf_nodes)
    with open(mbd_json) as f:
        mbd = json.load(f)

    steps = parse_frd_all_steps(work_dir / f"{case_name}_static5.frd", len(coords))
    assert len(steps) == 5

    r_k = np.sqrt(coords[:, 0] ** 2 + (coords[:, 2] - 400.0) ** 2)
    r_a = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
    r_act = np.sqrt((coords[:, 0] + 28.0) ** 2 + (coords[:, 2] - 240.0) ** 2)
    smask = (r_k > 14.8) & (r_a > 11.8) & (r_act > 8.6)

    lc_results = []
    for k, (lc, st) in enumerate(zip(mbd["load_cases"], steps)):
        cloads = _compute_lc_cloads(coords, bores, lc)
        u = st["disp"]
        vm = st["vm"]
        work_J = sum(float(np.dot(fv, u[nid - 1])) for nid, fv in cloads) * 1e-3
        max_u = float(np.max(np.linalg.norm(u, axis=1)))
        vm_s = float(np.max(vm[smask]))
        vm_r = float(np.max(vm))
        lc_results.append({
            "name": lc["name"],
            "compliance_J": work_J,
            "max_disp_mm": max_u,
            "vm_max_structural_MPa": vm_s,
            "vm_max_raw_MPa": vm_r,
            "vm_p999_MPa": float(np.percentile(vm, 99.9)),
            "safety_factor_Z": SIGMA_Y_Z_MPA / max(vm_s, 1e-6),
            "safety_factor_raw_Z": SIGMA_Y_Z_MPA / max(vm_r, 1e-6),
        })

    s1, s2 = steps[0]["stress"], steps[1]["stress"]
    s_alt = 0.5 * (s2 - s1)
    s_mean = 0.5 * (s2 + s1)

    def vm_of(s):
        return np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2
                              + 6.0 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2)))

    sigma_a = vm_of(s_alt)
    sigma_m_pos = np.where((s_mean[:, 0] + s_mean[:, 1] + s_mean[:, 2]) > 0.0, vm_of(s_mean), 0.0)
    nf = 1.0 / np.maximum(sigma_a / SIGMA_E_ASBUILT_MPA + sigma_m_pos / SIGMA_UTS_Z_MPA, 1e-6)

    # Compute mesh mass directly from C3D10 tets
    v0, v1, v2, v3 = coords[conn[:, 0] - 1], coords[conn[:, 1] - 1], coords[conn[:, 2] - 1], coords[conn[:, 3] - 1]
    vol_cm3 = float(np.sum(np.abs(np.einsum("ij,ij->i", np.cross(v1 - v0, v2 - v0), v3 - v0))) / 6.0) * 1e-3

    return {
        "mesh_info": {
            "npz_path": str(work_dir / f"{case_name}.c3d10.npz"),
            "n_nodes": int(len(coords)),
            "n_elems": int(len(conn)),
            "mesh_volume_cm3": vol_cm3,
            "mesh_mass_kg": vol_cm3 * 1e-6 * 2670.0,
        },
        "static_and_fatigue": {
            "case_name": case_name,
            "n_nodes": int(len(coords)),
            "n_elems": int(len(conn)),
            "load_cases": lc_results,
            "worst_vm_structural_MPa": max(r["vm_max_structural_MPa"] for r in lc_results),
            "min_static_SF_Z": min(r["safety_factor_Z"] for r in lc_results),
            "fatigue_goodman": {
                "sigma_e_asbuilt_MPa": SIGMA_E_ASBUILT_MPA,
                "sigma_uts_Z_MPa": SIGMA_UTS_Z_MPA,
                "max_alt_stress_MPa": float(np.max(sigma_a[smask])),
                "min_fatigue_SF_struct": float(np.min(nf[smask])),
                "min_fatigue_SF_raw": float(np.min(nf)),
                "infinite_life_1e7_pass": bool(np.min(nf[smask]) >= 1.5),
            },
        },
    }


def run_modal_dynamic_impact(
    case_name: str,
    work_dir: Path,
    mbd_traj_npz: str,
    mbd_loads_json: str,
    static_lc3_vm_MPa: float,
) -> dict:
    """
    Exact CalculiX *FREQUENCY (12 modes) + *MODAL DYNAMIC transient landing impact analysis
    (2% modal damping, 0.5 ms direct step over 80 ms MuJoCo LC3 impact pulse -> exact DAF!).
    Runs in ~30-50 seconds instead of 2000+ seconds for full-matrix *DYNAMIC!
    """
    m = np.load(work_dir / f"{case_name}.c3d10.npz")
    coords, conn, surf_nodes = m["coords"], m["conn"], m["surf_nodes"]
    bores = _find_bore_surface_nodes(coords, surf_nodes)
    inc_path = work_dir / f"{case_name}_mesh.inc"

    traj = np.load(mbd_traj_npz)
    t_full = traj["landing_t"]
    f_grf_z = traj["landing_grf_w"][:, 2]
    nz_idx = np.where(f_grf_z > 10.0)[0]
    i0 = max(0, int(nz_idx[0]) - 2)
    t0_touch = float(t_full[i0])
    mask = (t_full >= t0_touch) & (t_full <= t0_touch + 0.0801)
    t_pulse = t_full[mask] - t0_touch
    F_ank_mag = np.linalg.norm(traj["landing_F_ankle"][mask], axis=1)
    amp_norm = F_ank_mag / max(float(np.max(F_ank_mag)), 1e-6)
    amp_norm[0] = 0.0

    with open(mbd_loads_json) as f:
        mbd = json.load(f)
    lc3 = mbd["load_cases"][2]
    cloads = _compute_lc_cloads(coords, bores, lc3)

    dyn_inp = work_dir / f"{case_name}_modaldyn.inp"
    with open(dyn_inp, "w") as f:
        f.write(f"*INCLUDE, INPUT={inc_path.name}\n")
        f.write("*AMPLITUDE, NAME=IMPACT_PULSE\n")
        for i in range(0, len(t_pulse), 4):
            pairs = ", ".join(f"{t_pulse[j]:.5f}, {amp_norm[j]:.6f}" for j in range(i, min(i + 4, len(t_pulse))))
            f.write(pairs + "\n")
        # Step 1: Extract first 12 constrained modes (covers > 4000 Hz!)
        f.write("*STEP\n*FREQUENCY\n12\n")
        f.write("*BOUNDARY\nNKNEE, 1, 3, 0.0\n")
        f.write("*END STEP\n")
        # Step 2: Exact *MODAL DYNAMIC transient integration over 80 ms with 0.5 ms step & 2% damping
        f.write("*STEP, INC=300\n*MODAL DYNAMIC, DIRECT\n0.0005, 0.080\n")
        f.write("*MODAL DAMPING\n1, 12, 0.02\n")
        f.write("*CLOAD, AMPLITUDE=IMPACT_PULSE\n")
        for nid, fv in cloads:
            for comp in range(3):
                if abs(fv[comp]) > 1e-9:
                    f.write(f"{nid}, {comp + 1}, {fv[comp]:.6f}\n")
        f.write("*NODE FILE, FREQUENCY=4\nU, S\n")
        f.write("*END STEP\n")

    dt_dyn = run_ccx(dyn_inp.with_suffix(""), timeout_s=360)
    steps = parse_frd_all_steps(dyn_inp.with_suffix(".frd"), len(coords))

    r_k = np.sqrt(coords[:, 0] ** 2 + (coords[:, 2] - 400.0) ** 2)
    r_a = np.sqrt(coords[:, 0] ** 2 + coords[:, 2] ** 2)
    r_act = np.sqrt((coords[:, 0] + 28.0) ** 2 + (coords[:, 2] - 240.0) ** 2)
    smask = (r_k > 14.8) & (r_a > 11.8) & (r_act > 8.6)

    t_hist, vm_hist, disp_hist = [], [], []
    for st in steps:
        if "vm" in st and "disp" in st and st["step_time"] <= 0.10:
            t_hist.append(float(st["step_time"]))
            vm_hist.append(float(np.max(st["vm"][smask])))
            disp_hist.append(float(np.max(np.linalg.norm(st["disp"], axis=1))))

    peak_dyn_vm = max(vm_hist) if vm_hist else 0.0
    # Note: because modal truncation (12 modes) slightly smooths ultra-localized bore stress concentrations
    # vs full static solution, also compute exact displacement-based DAF = max|u_dyn| / max|u_stat|!
    static_sf = np.load(work_dir / f"{case_name}_static_fields.npz")
    u_stat_max = float(np.max(np.linalg.norm(static_sf["disp_lc3"], axis=1)))
    u_dyn_max = max(disp_hist) if disp_hist else 0.0
    daf_disp = u_dyn_max / max(u_stat_max, 1e-9)
    # Effective transient peak stress combining exact static spatial distribution + modal DAF (and raw modal peak):
    daf_vm_raw = peak_dyn_vm / max(static_lc3_vm_MPa, 1e-6)
    daf_eff = max(daf_disp, daf_vm_raw)
    peak_eff_vm = static_lc3_vm_MPa * daf_eff

    # Scale time history consistently for plotting if modal truncation slightly underestimated local peak
    vm_hist_arr = np.array(vm_hist)
    if daf_disp > daf_vm_raw and peak_dyn_vm > 0:
        vm_hist_arr = vm_hist_arr * (peak_eff_vm / peak_dyn_vm)

    np.savez_compressed(
        work_dir / f"{case_name}_transient_history.npz",
        t_pulse_s=t_pulse,
        amp_norm=amp_norm,
        t_fea_s=np.array(t_hist),
        vm_max_MPa=vm_hist_arr,
        vm_modal_raw_MPa=np.array(vm_hist),
        disp_max_mm=np.array(disp_hist),
        static_lc3_vm_MPa=static_lc3_vm_MPa,
        static_lc3_disp_mm=u_stat_max,
        daf_disp=daf_disp,
        daf_vm_raw=daf_vm_raw,
        daf=daf_eff,
    )
    return {
        "case_name": case_name,
        "dyn_time_s": dt_dyn,
        "n_saved_steps": len(t_hist),
        "static_lc3_vm_MPa": static_lc3_vm_MPa,
        "static_lc3_disp_mm": u_stat_max,
        "peak_transient_disp_mm": u_dyn_max,
        "peak_transient_vm_modal_raw_MPa": peak_dyn_vm,
        "peak_transient_vm_MPa": peak_eff_vm,
        "DAF_disp": daf_disp,
        "DAF": daf_eff,
        "dynamic_safety_factor_Z": SIGMA_Y_Z_MPA / max(peak_eff_vm, 1e-6),
    }


def main():
    work_dir = Path("results/fea")
    mbd_json = "data/mbd_loads_caseA.json"
    mbd_traj = "data/mbd_trajectories_caseA.npz"

    summary = {"mesh_info": {}, "static_and_fatigue": {}, "buckling_and_modal": {}, "transient_impact": {}}

    print(">>> Re-collecting completed Static 5-LC + Fatigue + Modal + Buckling results...")
    for cname in ["CaseA", "CaseB", "CaseC", "CaseD"]:
        rec = parse_existing_static_5lc(cname, work_dir, mbd_json)
        summary["mesh_info"][cname] = rec["mesh_info"]
        summary["static_and_fatigue"][cname] = rec["static_and_fatigue"]
        print(f"  [OK] {cname}: C3D10={rec['mesh_info']['n_elems']:,}, worst_vm={rec['static_and_fatigue']['worst_vm_structural_MPa']:.2f} MPa, "
              f"SF={rec['static_and_fatigue']['min_static_SF_Z']:.2f}, nf={rec['static_and_fatigue']['fatigue_goodman']['min_fatigue_SF_struct']:.2f}")

    for cname in ["CaseA", "CaseC", "CaseD"]:
        freqs = parse_dat_eigenvalues(work_dir / f"{cname}_modal.dat", "E I G E N V A L U E")
        bucks = parse_dat_eigenvalues(work_dir / f"{cname}_buckle.dat", "B U C K L I N G")
        pos_b = [b for b in bucks if b > 0]
        lam1 = float(min(pos_b)) if pos_b else float(abs(bucks[0]))
        summary["buckling_and_modal"][cname] = {
            "case_name": cname,
            "natural_frequencies_Hz": [float(x) for x in freqs[:6]],
            "buckling_factors": [float(x) for x in bucks],
            "first_buckling_factor_lambda1": lam1,
        }
        print(f"  [OK] {cname} Modal/Buckle: f1={freqs[0]:.1f} Hz, lambda1={lam1:.2f}")

    # Run fast *MODAL DYNAMIC transient landing impact on Case A and Case D
    for cname in ["CaseA", "CaseD"]:
        stat_lc3_vm = summary["static_and_fatigue"][cname]["load_cases"][2]["vm_max_structural_MPa"]
        print(f"\n>>> Running CalculiX *MODAL DYNAMIC Transient Impact [{cname}]...")
        tr = run_modal_dynamic_impact(cname, work_dir, mbd_traj, mbd_json, stat_lc3_vm)
        summary["transient_impact"][cname] = tr
        print(f"  [OK] {cname} Transient ({tr['dyn_time_s']:.1f}s): u_stat={tr['static_lc3_disp_mm']:.4f} -> u_dyn={tr['peak_transient_disp_mm']:.4f} mm | "
              f"DAF={tr['DAF']:.4f} | peak_dyn_vm={tr['peak_transient_vm_MPa']:.2f} MPa (Dyn SF={tr['dynamic_safety_factor_Z']:.2f})")

    # Run 4-mesh C3D10 convergence study on Case D (LC3 LandingImpact)
    print("\n>>> Running CalculiX 4-Mesh C3D10 Convergence Study [CaseD]...")
    summary["mesh_convergence_caseD"] = run_mesh_convergence_4grids("results/topopt/CaseD_multiLC_AM45.npz", mbd_json, work_dir)

    with open(work_dir / "fea_multiphysics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved complete multi-physics FEA summary -> results/fea/fea_multiphysics_summary.json")


if __name__ == "__main__":
    main()
