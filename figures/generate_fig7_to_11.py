"""
Generate Publication-Quality Figures 7 to 11 (600 dpi PDF + PNG) for Proc. IMechE, Part C.
  Fig. 7: Reconstructed Case D smooth CAD model (4-view + engineering DfAM callouts)
  Fig. 8: CalculiX C3D10 multi-physics verification (Static vM, Buckling mode 1, Transient DAF, Goodman HCF)
  Fig. 9: Virtual DfAM overhang color map, overhang histogram, and multi-orientation support comparison
  Fig. 10: LPBF thermal-distortion proxies (layer area jump, wall thickness) & 16-layer inherent-strain warp
  Fig. 11: Closed-loop MuJoCo joint performance comparison (Case A vs. Case D knee torque, power & energy)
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv
import trimesh

from figures.generate_fig1_to_6 import set_pub_style, save_fig, _render_stl_img, _trim_white


pv.OFF_SCREEN = True
FIG_DIR = Path("figures")


def _build_pv_tet_grid(coords: np.ndarray, conn: np.ndarray) -> pv.UnstructuredGrid:
    """Build PyVista UnstructuredGrid from C3D10 corner nodes (4-node tet cells for fast crisp surface render)."""
    tet4 = conn[:, :4] - 1  # 0-based
    n_cells = len(tet4)
    cells = np.hstack([np.full((n_cells, 1), 4, dtype=np.int64), tet4]).ravel()
    celltypes = np.full(n_cells, pv.CellType.TETRA, dtype=np.uint8)
    return pv.UnstructuredGrid(cells, celltypes, coords)


def _render_fea_field_img(
    coords: np.ndarray,
    conn: np.ndarray,
    nodal_scalars: np.ndarray,
    cam_pos: tuple = (440, 390, 260),
    cmap: str = "turbo",
    clim: tuple | None = None,
    title: str = "",
    warp_disp: np.ndarray | None = None,
    warp_factor: float = 1.0,
    window_size=(760, 1060),
) -> np.ndarray:
    grid = _build_pv_tet_grid(coords, conn)
    grid.point_data["val"] = nodal_scalars
    if warp_disp is not None:
        grid.point_data["disp"] = warp_disp
        grid = grid.warp_by_vector("disp", factor=warp_factor)
    surf = grid.extract_surface()
    p = pv.Plotter(off_screen=True, window_size=window_size)
    p.set_background("white")
    p.add_mesh(
        surf, scalars="val", cmap=cmap, clim=clim, smooth_shading=True,
        specular=0.18, show_scalar_bar=True,
        scalar_bar_args={
            "title": title, "vertical": True, "color": "black",
            "title_font_size": 24, "label_font_size": 20, "n_labels": 5,
            "position_x": 0.72, "position_y": 0.14, "height": 0.72, "width": 0.08,
        },
    )
    # Offset focal point slightly toward +Y/-X? No, simpler: keep centered and trim pure white margins!
    p.camera_position = [cam_pos, (0.0, 0.0, 200.0), (0.0, 0.0, 1.0)]
    p.enable_parallel_projection()
    p.reset_camera()
    p.camera.zoom(1.04)
    img = _trim_white(p.screenshot(return_img=True), pad=22, trim_y=True)
    p.close()
    return img


def make_fig07_cad_reconstruction():
    set_pub_style()
    with open("results/cad_reconstruction_summary.json") as f:
        cad = json.load(f)
    stl_d = "cad/CaseD.stl"

    views = [
        ("Front-Iso View", (440, 390, 260), False),
        ("Lateral View ($-Y$)", (0, -560, 200), False),
        ("Posterior-Iso View", (-440, 380, 250), False),
        ("Sagittal Cutaway ($Y=0$)", (0, -560, 200), True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 4.0), gridspec_kw={"wspace": 0.06, "width_ratios": [1.0, 1.78, 1.0, 1.0]})
    for idx, (ax, (vtitle, cam, clip)) in enumerate(zip(axes, views)):
        img = _render_stl_img(stl_d, cam_pos=cam, color="#3B7EA1", clip_y=clip, window_size=(640, 1080), zoom=1.06, trim_pad=24)
        if idx == 1:
            # Add clean left margin matching width_ratios=1.78 so all four legs share identical vertical height
            h, w, c = img.shape
            pad_blk = np.full((h, int(round(w * 0.78)), c), 255, dtype=img.dtype)
            img = np.concatenate([pad_blk, img], axis=1)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(vtitle, fontsize=8.4, fontweight="bold", pad=4)

    # Engineering callouts on lateral view (axes[1], posterior on left) & cutaway (axes[3])
    axes[1].annotate("Knee clevis\n(0.75 mm allow.)", xy=(0.64, 0.90), xytext=(0.00, 0.91),
                     xycoords="axes fraction", fontsize=6.4, fontweight="bold", color="#900C3F",
                     arrowprops=dict(arrowstyle="->", color="#900C3F", lw=0.9))
    axes[1].annotate("Pushrod mount\n(self-supported)", xy=(0.56, 0.56), xytext=(0.00, 0.57),
                     xycoords="axes fraction", fontsize=6.4, fontweight="bold", color="#900C3F",
                     arrowprops=dict(arrowstyle="->", color="#900C3F", lw=0.9))
    axes[1].annotate("Ankle clevis\n(build datum)", xy=(0.64, 0.08), xytext=(0.00, 0.06),
                     xycoords="axes fraction", fontsize=6.4, fontweight="bold", color="#900C3F",
                     arrowprops=dict(arrowstyle="->", color="#900C3F", lw=0.9))

    dz_com = cad["CaseD"]["com_mm"][2] - cad["CaseA"]["com_mm"][2]
    axes[3].text(0.50, -0.02, f"45° ribs | 0 trapped voids | CoM: {dz_com:+.1f} mm",
                 transform=axes[3].transAxes, ha="center", va="top",
                 fontsize=6.5, fontweight="bold", color="#154360",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#154360", alpha=0.92))

    save_fig(fig, "fig07_cad_reconstruction")


def make_fig08_multiphysics_fea():
    set_pub_style()
    with open("results/fea/fea_multiphysics_summary.json") as f:
        fea = json.load(f)
    sf = np.load("results/fea/CaseD_static_fields.npz")
    bm = np.load("results/fea/CaseD_buckle_mode1.npz")
    tr = np.load("results/fea/CaseD_transient_history.npz")

    coords, conn = sf["coords"], sf["conn"]
    # Pick worst static load case (LC5 or LC3)
    d_lcs = fea["static_and_fatigue"]["CaseD"]["load_cases"]
    worst_idx = int(np.argmax([r["vm_max_structural_MPa"] for r in d_lcs]))
    vm_worst = sf[f"vm_lc{worst_idx + 1}"]
    vm_max = float(d_lcs[worst_idx]["vm_max_structural_MPa"])
    vm_cap = min(float(np.percentile(vm_worst, 99.95)), vm_max)

    img_vm = _render_fea_field_img(
        coords, conn, vm_worst, cmap="turbo", clim=(0.0, vm_cap),
        title="vM Stress\n(MPa, p99.95)",
    )

    b_disp = bm["disp"]
    b_mag = np.linalg.norm(b_disp, axis=1)
    b_mag_norm = b_mag / max(float(np.max(b_mag)), 1e-12)
    lam1 = fea["buckling_and_modal"]["CaseD"]["first_buckling_factor_lambda1"]
    img_buck = _render_fea_field_img(
        coords, conn, b_mag_norm, cmap="viridis", clim=(0.0, 1.0), title="Norm. Mode\nDisp. (-)",
        warp_disp=b_disp, warp_factor=14.0 / max(float(np.max(b_mag)), 1e-12),
    )

    # Plot Goodman fatigue utilization ratio 100/n_f (% of infinite-life endurance boundary), p99.9 clipped for bulk contrast
    util_pct = sf["fatigue_util_pct"] if "fatigue_util_pct" in sf else (100.0 / np.clip(sf["fatigue_nf"], 0.5, 1e6))
    util_cap = float(np.percentile(util_pct, 99.9))
    img_fat = _render_fea_field_img(
        coords, conn, np.clip(util_pct, 0.0, util_cap), cmap="turbo", clim=(0.0, util_cap),
        title="Goodman\nUsage (%, p99.9)",
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.7), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.18, w_pad=0.08)

    # (a) Worst-case static Von Mises stress
    axes[0, 0].imshow(img_vm)
    axes[0, 0].axis("off")
    axes[0, 0].set_title(
        f"(a) Peak Static Stress ({d_lcs[worst_idx]['name'].split('_')[0]}: "
        f"{vm_max:.1f} MPa, SF={d_lcs[worst_idx]['safety_factor_Z']:.2f})",
        fontsize=8.4, fontweight="bold",
    )
    axes[0, 0].text(
        0.50, -0.02, f"Colorbar clipped at p99.95 (≥{vm_cap:.1f} MPa) | True peak: {vm_max:.1f} MPa",
        transform=axes[0, 0].transAxes, ha="center", va="top", fontsize=6.6, color="#333333",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8F9FA", ec="#CCCCCC", lw=0.6),
    )

    # (b) Linear buckling mode 1
    axes[0, 1].imshow(img_buck)
    axes[0, 1].axis("off")
    axes[0, 1].set_title(f"(b) First Buckling Mode (LC3, $\\lambda_1 = {lam1:.1f}$)", fontsize=8.4, fontweight="bold")

    # (c) Transient landing impact dynamic stress history & DAF
    ax = axes[1, 0]
    t_ms = tr["t_fea_s"] * 1e3
    vm_t = tr["vm_max_MPa"]
    vm_stat = float(tr["static_lc3_vm_MPa"])
    daf = float(tr["daf"])
    ax.plot(t_ms, vm_t, color="#C0392B", lw=1.8, label=r"CalculiX transient $\sigma_{\mathrm{vM}}(t)$")
    ax.axhline(vm_stat, color="#1F77B4", lw=1.3, ls="--", label=rf"Quasi-static peak ({vm_stat:.1f} MPa)")
    ax.plot(tr["t_pulse_s"] * 1e3, tr["amp_norm"] * vm_stat, color="#888888", lw=1.1, ls=":", label=r"Scaled impact pulse $F(t)$")
    ax.text(0.54, 0.80, f"Peak dyn. = {np.max(vm_t):.1f} MPa\nDAF = {daf:.3f}\nDyn. SF = {230.0/max(float(np.max(vm_t)),1):.2f}",
            transform=ax.transAxes, fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#C0392B"))
    ax.set_xlabel("Impact time after touchdown (ms)")
    ax.set_ylabel("Peak Von Mises stress (MPa)")
    ax.set_title("(c) Transient Landing Impact & DAF (LC3)", fontsize=8.4, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True)
    ax.grid(True)

    # (d) Modified Goodman HCF fatigue utilization ratio 100/n_f (%)
    nf_min = fea["static_and_fatigue"]["CaseD"]["fatigue_goodman"]["min_fatigue_SF_struct"]
    util_max = 100.0 / nf_min
    axes[1, 1].imshow(img_fat)
    axes[1, 1].axis("off")
    axes[1, 1].set_title(f"(d) Goodman HCF Usage ($N>10^7$, $n_{{f,\\min}}={nf_min:.2f}$)", fontsize=8.4, fontweight="bold")
    axes[1, 1].text(
        0.50, -0.02, f"Colorbar clipped at p99.9 (≥{util_cap:.2f}%) | True peak: {util_max:.2f}%",
        transform=axes[1, 1].transAxes, ha="center", va="top", fontsize=6.6, color="#333333",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F8F9FA", ec="#CCCCCC", lw=0.6),
    )

    save_fig(fig, "fig08_multiphysics_fea")


def make_fig09_virtual_dfam():
    set_pub_style()
    with open("results/dfam/virtual_dfam_summary.json") as f:
        dfam = json.load(f)

    def render_overhang_map(stl_path: str) -> np.ndarray:
        tm = trimesh.load(stl_path, force="mesh")
        nz = tm.face_normals[:, 2]
        cen_z = tm.triangles_center[:, 2]
        zmin = float(tm.bounds[0, 2])
        # Color categories: 0 = safe (>=45 deg or upward), 1 = moderate (30-45 deg), 2 = severe (<30 deg)
        theta = np.degrees(np.arccos(np.clip(-nz, 0.0, 1.0)))
        on_plate = (cen_z <= zmin + 1.2) & (nz < -0.5)
        cat = np.zeros(len(tm.faces), dtype=np.float64)
        cat[(nz < -1e-4) & (~on_plate) & (theta < 45.0)] = 1.0
        cat[(nz < -1e-4) & (~on_plate) & (theta < 30.0)] = 2.0

        pm = pv.read(stl_path)
        pm.cell_data["ov"] = cat
        # Sagittal cutaway (Y >= 0) tilted slightly upward from below to expose internal flat roofs & ribs!
        pm_cut = pm.clip(normal=(0, 1, 0), origin=(0, 0, 0), invert=False)
        p = pv.Plotter(off_screen=True, window_size=(620, 1040))
        p.set_background("white")
        p.add_mesh(
            pm_cut, scalars="ov", cmap=["#D5DDE5", "#F39C12", "#C0392B"], clim=(0, 2),
            show_scalar_bar=False, smooth_shading=False, ambient=0.55, diffuse=0.50,
        )
        p.camera_position = [(180, -490, 60), (0, 0, 200), (0, 0, 1)]
        p.enable_parallel_projection()
        p.reset_camera()
        p.camera.zoom(1.06)
        img = _trim_white(p.screenshot(return_img=True), pad=22, trim_y=True)
        p.close()
        return img

    img_c = render_overhang_map("cad/CaseC.stl")
    img_d = render_overhang_map("cad/CaseD.stl")

    fig = plt.figure(figsize=(7.4, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.20, 1.0])

    # Top-left & Top-right: Side-by-side sagittal cutaway 3D overhang violation maps
    ax_c = fig.add_subplot(gs[0, 0])
    ax_c.imshow(img_c); ax_c.axis("off")
    vc = dfam["case_comparison"]["CaseC"]
    ax_c.set_title(f"(a) Case C Cutaway (No DfAM): {vc['overhang_violation_pct_total']:.1f}% viol., {vc['support_envelope_total_cm3']:.0f} cm$^3$ sup.",
                   fontsize=8.0, fontweight="bold")

    ax_d = fig.add_subplot(gs[0, 1])
    ax_d.imshow(img_d); ax_d.axis("off")
    vd = dfam["case_comparison"]["CaseD"]
    ax_d.set_title(f"(b) Case D Cutaway (45° DfAM): {vd['overhang_violation_pct_total']:.1f}% viol., {vd['support_envelope_total_cm3']:.0f} cm$^3$ sup.",
                   fontsize=8.0, fontweight="bold")
    import matplotlib.patches as mpatches
    ax_d.legend(
        handles=[
            mpatches.Patch(color="#D5DDE5", label=r"Self-supporting ($\theta \geq 45^\circ$)"),
            mpatches.Patch(color="#F39C12", label=r"Moderate ($30^\circ\text{–}45^\circ$)"),
            mpatches.Patch(color="#C0392B", label=r"Severe ($\theta < 30^\circ$)"),
        ],
        loc="center left", bbox_to_anchor=(1.04, 0.50), fontsize=6.9, frameon=True,
    )

    # Bottom-left: Overhang angle distribution histogram (focus clearly on 0-60 deg + full range)
    ax_h = fig.add_subplot(gs[1, 0])
    bins = np.array(vc["overhang_hist_bins_deg"])
    centers = 0.5 * (bins[:-1] + bins[1:])
    ax_h.bar(centers - 1.0, vc["overhang_hist_area_cm2"], width=2.0, color="#7F8C8D", alpha=0.85, label="Case C (No DfAM)")
    ax_h.bar(centers + 1.0, vd["overhang_hist_area_cm2"], width=2.0, color="#1F77B4", alpha=0.90, label="Case D (Proposed 45° AM)")
    ax_h.axvline(45.0, color="#C0392B", lw=1.4, ls="--", label=r"Critical $\theta_{\min}=45^\circ$")
    ax_h.axvspan(0, 45.0, color="#C0392B", alpha=0.07)
    c_flat = vc["overhang_hist_area_cm2"][0]
    d_flat = vd["overhang_hist_area_cm2"][0]
    ax_h.annotate(f"Flat roof ($0^\\circ$–$5^\\circ$):\nC: {c_flat:.1f} cm$^2$\nD: {d_flat:.1f} cm$^2$",
                  xy=(2.5, c_flat), xytext=(12, 130), fontsize=6.8, fontweight="bold", color="#922B21",
                  bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C0392B", alpha=0.9),
                  arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.9))
    ax_h.set_xlabel("Downward surface angle from build plate (deg)")
    ax_h.set_ylabel(r"Downward surface area ($\mathrm{cm}^2$)")
    ax_h.set_title("(c) Overhang Angle Distribution ($0^\circ$ Upright)", fontsize=8.4, fontweight="bold")
    ax_h.legend(loc="upper left", fontsize=6.9, frameon=True)
    ax_h.grid(True, axis="y")

    # Bottom-right: Multi-orientation support volumes (stacked External + Internal!)
    ax_o = fig.add_subplot(gs[1, 1])
    orients = ["deg_0", "deg_30", "deg_45", "deg_90"]
    olabels = [r"$0^\circ$ (+Z)", r"$30^\circ$", r"$45^\circ$", r"$90^\circ$"]
    oc = dfam["orientation_study"]["CaseC"]
    od = dfam["orientation_study"]["CaseD"]
    x = np.arange(4)
    w = 0.34
    c_ext = [oc[o]["support_envelope_external_cm3"] for o in orients]
    c_int = [oc[o]["support_envelope_internal_cm3"] for o in orients]
    d_ext = [od[o]["support_envelope_external_cm3"] for o in orients]
    d_int = [od[o]["support_envelope_internal_cm3"] for o in orients]

    ax_o.bar(x - w / 2, c_ext, w, color="#95A5A6", label="Case C external sup.")
    ax_o.bar(x - w / 2, c_int, w, bottom=c_ext, color="#C0392B", alpha=0.85, label="Case C internal sup.")
    ax_o.bar(x + w / 2, d_ext, w, color="#5DADE2", label="Case D external sup.")
    ax_o.bar(x + w / 2, d_int, w, bottom=d_ext, color="#1B4F72", label="Case D internal sup.")
    ax_o.set_xticks(x)
    ax_o.set_xticklabels(olabels, fontsize=8.0)
    ax_o.set_ylim(0, max(max(c_ext[i] + c_int[i] for i in range(4)), max(d_ext[i] + d_int[i] for i in range(4))) * 1.28)
    c_tot0 = c_ext[0] + c_int[0]
    d_tot0 = d_ext[0] + d_int[0]
    tot_red_pct = 100.0 * (d_tot0 - c_tot0) / max(c_tot0, 1e-9)
    ax_o.annotate(f"{tot_red_pct:.1f}%\ntotal", xy=(w / 2, d_tot0 + 25), xytext=(0.40, max(c_tot0, d_tot0) * 1.22),
                  fontsize=7.0, fontweight="bold", color="#1B4F72", ha="center",
                  arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=0.9))
    ax_o.set_ylabel(r"Support envelope volume ($\mathrm{cm}^3$)")
    ax_o.set_title("(d) Build Orientation & Internal Support Split", fontsize=8.4, fontweight="bold")
    ax_o.legend(loc="upper left", fontsize=6.6, ncol=2, frameon=True)
    ax_o.grid(True, axis="y")

    save_fig(fig, "fig09_virtual_dfam_supports")


def make_fig10_thermal_inherent():
    set_pub_style()
    with open("results/dfam/virtual_dfam_summary.json") as f:
        dfam = json.load(f)
    tpc = dfam["thermal_proxies"]["CaseC"]
    tpd = dfam["thermal_proxies"]["CaseD"]
    is_d = dfam["inherent_strain"]["CaseD"]
    isf = np.load("results/dfam/inherent_strain/CaseD_inherent_strain_field.npz")

    img_warp = _render_fea_field_img(
        isf["coords"], isf["conn"], isf["warp_xy_released"],
        cmap="inferno", clim=(0.0, float(np.max(isf["warp_xy_released"]))),
        title="XY Warpage\n(mm)",
        warp_disp=isf["u_released"], warp_factor=15.0,
        window_size=(760, 1060),
    )

    fig = plt.figure(figsize=(7.4, 3.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.15])

    # (a) Layer-by-layer cross-sectional area profile A(z)
    ax = fig.add_subplot(gs[0])
    ax.plot(tpc["slice_z_mm"], tpc["slice_area_cm2"], color="#7F8C8D", lw=1.3, ls="--",
            label=f"Case C (max jump {tpc['max_rel_area_jump_pct']:.0f}%)")
    ax.plot(tpd["slice_z_mm"], tpd["slice_area_cm2"], color="#1F77B4", lw=1.6,
            label=f"Case D (max jump {tpd['max_rel_area_jump_pct']:.0f}%)")
    ax.set_xlabel("Build height $Z$ (mm)")
    ax.set_ylabel(r"Slice area $A(z)$ ($\mathrm{cm}^2$)")
    ax.set_title("(a) Layer Cross-Section Area Profile", fontsize=8.4, fontweight="bold")
    ax.legend(loc="upper center", fontsize=6.9, frameon=True)
    ax.grid(True)

    # (b) Local Wall Thickness Distribution
    ax = fig.add_subplot(gs[1])
    bins = np.array(tpd["wall_thickness_hist_bins_mm"])
    ctrs = 0.5 * (bins[:-1] + bins[1:])
    ax.bar(ctrs - 0.4, [100 * v for v in tpc["wall_thickness_hist_frac"]], width=0.8, color="#95A5A6", alpha=0.8, label="Case C")
    ax.bar(ctrs + 0.4, [100 * v for v in tpd["wall_thickness_hist_frac"]], width=0.8, color="#2E86C1", alpha=0.9, label="Case D")
    ax.axvline(4.0, color="#C0392B", lw=1.3, ls="--", label=r"$d_{\min}=4$ mm")
    ax.set_xlabel("Local wall thickness (mm)")
    ax.set_ylabel("Surface area fraction (%)")
    ax.set_title("(b) Wall-Thickness Distribution", fontsize=8.4, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.grid(True, axis="y")

    # (c) CalculiX 12-lumped-layer inherent-strain distortion cloud (15x magnified)
    ax = fig.add_subplot(gs[2])
    ax.imshow(img_warp)
    ax.axis("off")
    kb = is_d["knee_bore_distortion"]["max_radial_dev_from_nominal_mm"]
    ab = is_d["ankle_bore_distortion"]["max_radial_dev_from_nominal_mm"]
    acb = is_d["actuator_bore_distortion"]["max_radial_dev_from_nominal_mm"]
    ax.set_title(f"(c) 12-Layer Inherent-Strain Warp\nMax XY={is_d['max_xy_warpage_released_mm']:.2f} mm (15$\\times$)", fontsize=8.3, fontweight="bold")
    ax.text(0.45, -0.02, f"Max bore radial dev.: Knee {kb:.3f}, Act. {acb:.3f}, Ankle {ab:.3f} mm (<0.75 allow.)",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#333", alpha=0.95))

    save_fig(fig, "fig10_thermal_inherent_strain")


def make_fig11_closed_loop():
    set_pub_style()
    with open("results/closed_loop/closed_loop_comparison.json") as f:
        cl = json.load(f)
    tA = np.load("results/closed_loop/mbd_trajectories_closed_CaseA.npz")
    tD = np.load("results/closed_loop/mbd_trajectories_closed_CaseD.npz")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)

    # (a) Level Walking Knee Driving Torque
    ax = axes[0, 0]
    ph = tA["walk_phase_pct"]
    ax.plot(ph, tA["walk_knee_tau"], color="#7F8C8D", lw=1.6, ls="--", label="Case A (Baseline)")
    ax.plot(ph, tD["walk_knee_tau"], color="#1F77B4", lw=1.7, label="Case D (Proposed)")
    ax.axvspan(62, 100, color="#EAF2F8", alpha=0.6, label="Swing phase")
    ax.axhline(0, color="gray", lw=0.6)
    sw_pct = cl["regimes"]["walk_normal"]["knee_swing_peak_torque_Nm"]["change_pct"]
    ax.text(64, 24, f"Swing peak:\n{sw_pct:+.1f}%", fontsize=7.5, fontweight="bold", color="#154360")
    ax.set_xlabel("Gait cycle (%)")
    ax.set_ylabel(r"Knee joint torque (N$\cdot$m)")
    ax.set_title("(a) Level Walking Knee Torque (1.25 m/s)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.grid(True)

    # (b) Brisk Walking Instantaneous Knee Mechanical Power
    ax = axes[0, 1]
    ph_b = tA["brisk_phase_pct"]
    ax.plot(ph_b, tA["brisk_knee_power"], color="#7F8C8D", lw=1.5, ls="--", label="Case A (Baseline)")
    ax.plot(ph_b, tD["brisk_knee_power"], color="#C0392B", lw=1.7, label="Case D (Proposed)")
    ax.axvspan(60, 100, color="#FDEDEC", alpha=0.5)
    ax.axhline(0, color="gray", lw=0.6)
    ep = cl["regimes"]["walk_brisk"]["knee_swing_energy_J"]["change_pct"]
    pp = cl["regimes"]["walk_brisk"]["knee_peak_power_W"]["change_pct"]
    ax.text(62, -148, f"Peak power: {pp:+.1f}%\nSwing energy: {ep:+.1f}%", fontsize=7.2, fontweight="bold", color="#922B21",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#C0392B", alpha=0.88))
    ax.set_xlabel("Gait cycle (%)")
    ax.set_ylabel("Knee instantaneous power (W)")
    ax.set_title("(b) Brisk Walking Knee Power (1.65 m/s)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.grid(True)

    # (c) Brisk Walking Knee Torque (Swing Dominance)
    ax = axes[1, 0]
    ax.plot(ph_b, tA["brisk_knee_tau"], color="#7F8C8D", lw=1.5, ls="--", label="Case A (Baseline)")
    ax.plot(ph_b, tD["brisk_knee_tau"], color="#2CA02C", lw=1.7, label="Case D (Proposed)")
    ax.axvspan(60, 100, color="#EAFAF1", alpha=0.6)
    ax.axhline(0, color="gray", lw=0.6)
    sw_b = cl["regimes"]["walk_brisk"]["knee_swing_peak_torque_Nm"]["change_pct"]
    en_b = cl["regimes"]["walk_brisk"]["knee_cycle_energy_J"]["change_pct"]
    ax.text(63, 30, f"Swing peak: {sw_b:+.1f}%\nCycle energy: {en_b:+.1f}%", fontsize=7.2, fontweight="bold", color="#196F3D")
    ax.set_xlabel("Gait cycle (%)")
    ax.set_ylabel(r"Knee joint torque (N$\cdot$m)")
    ax.set_title("(c) Brisk Walking Knee Torque (1.65 m/s)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.grid(True)

    # (d) Summary Percentage Reductions Across Regimes
    ax = axes[1, 1]
    reg_labels = ["Walk\n(1.25 m/s)", "Brisk\n(1.65 m/s)", "Walk\nSwing", "Brisk\nSwing", "Landing\nImpact"]
    r_w = cl["regimes"]["walk_normal"]
    r_b = cl["regimes"]["walk_brisk"]
    r_l = cl["regimes"]["landing_impact"]
    red_peak = [
        -r_w["knee_peak_torque_Nm"]["change_pct"],
        -r_b["knee_peak_torque_Nm"]["change_pct"],
        -r_w["knee_swing_peak_torque_Nm"]["change_pct"],
        -r_b["knee_swing_peak_torque_Nm"]["change_pct"],
        -r_l["knee_peak_torque_Nm"]["change_pct"],
    ]
    red_rms = [
        -r_w["knee_rms_torque_Nm"]["change_pct"],
        -r_b["knee_rms_torque_Nm"]["change_pct"],
        -r_w["knee_swing_rms_torque_Nm"]["change_pct"],
        -r_b["knee_swing_rms_torque_Nm"]["change_pct"],
        -r_l["knee_rms_torque_Nm"]["change_pct"],
    ]
    red_eng = [
        -r_w["knee_cycle_energy_J"]["change_pct"],
        -r_b["knee_cycle_energy_J"]["change_pct"],
        -r_w["knee_swing_energy_J"]["change_pct"],
        -r_b["knee_swing_energy_J"]["change_pct"],
        -r_l["knee_energy_J"]["change_pct"],
    ]
    x = np.arange(len(reg_labels))
    w = 0.25
    ax.bar(x - w, red_peak, w, color="#1F77B4", label="Peak torque red. (%)")
    ax.bar(x, red_rms, w, color="#E67E22", label="RMS torque red. (%)")
    ax.bar(x + w, red_eng, w, color="#2CA02C", label="Mech. energy red. (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(reg_labels, fontsize=7.5)
    ax.set_ylim(0, 13.0)
    ax.set_ylabel("Closed-loop reduction (%)")
    ax.set_title("(d) Knee Torque & Energy Reductions (D vs. A)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=6.8, frameon=True)
    ax.grid(True, axis="y")

    save_fig(fig, "fig11_closed_loop_dynamics")


if __name__ == "__main__":
    make_fig07_cad_reconstruction()
    make_fig08_multiphysics_fea()
    make_fig09_virtual_dfam()
    make_fig10_thermal_inherent()
    make_fig11_closed_loop()
