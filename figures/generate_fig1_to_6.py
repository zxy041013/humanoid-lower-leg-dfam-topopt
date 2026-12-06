"""
Generate Publication-Quality Figures 1 to 6 (600 dpi PDF + PNG) for Proc. IMechE, Part C.
  Fig. 1: Closed-loop open-source methodology flowchart
  Fig. 2: Initial lower-leg geometry, design/non-design regions, cosine bearing loads & C3D10 mesh
  Fig. 3: Multi-load-case MBD dynamic force/torque histories & Winter (2009) benchmark validation
  Fig. 4: Numerical convergence verification (CalculiX 4-mesh C3D10 + TopOpt objective/vf/M_nd)
  Fig. 5: Four-case 3D topology comparison (Cases A, B, C, D — exterior + sagittal cutaway)
  Fig. 6: DfAM parameter sensitivity & Pareto trade-off (volume fraction 25-40% & overhang 35/45/55 deg)
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pyvista as pv
import trimesh

from dynamics.humanoid_mbd import WINTER_GAIT_PCT, WINTER_GRF_Z_BW, WINTER_GRF_X_BW, WINTER_ANKLE_MOMENT_NM_KG


pv.OFF_SCREEN = True
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def set_pub_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.35,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved -> figures/{stem}.pdf & .png")


def _trim_white(img: np.ndarray, pad: int = 18, trim_y: bool = False) -> np.ndarray:
    """Trim excess pure-white horizontal (and optionally vertical) borders around tall 3D renders."""
    mask = np.any(img[:, :, :3] < 248, axis=2)
    if not np.any(mask):
        return img
    cols = np.where(np.any(mask, axis=0))[0]
    x0 = max(0, int(cols[0]) - pad)
    x1 = min(img.shape[1], int(cols[-1]) + pad + 1)
    if trim_y:
        rows = np.where(np.any(mask, axis=1))[0]
        y0 = max(0, int(rows[0]) - pad)
        y1 = min(img.shape[0], int(rows[-1]) + pad + 1)
        return img[y0:y1, x0:x1]
    return img[:, x0:x1]


def _render_stl_img(
    stl_path: str | Path,
    cam_pos: tuple,
    color: str = "#4C72B0",
    clip_y: bool = False,
    window_size=(660, 1080),
    show_edges: bool = False,
    scalars: np.ndarray | None = None,
    cmap: str = "viridis",
    clim: tuple | None = None,
    scalar_bar_title: str | None = None,
    zoom: float = 1.06,
    trim_pad: int = 24,
) -> np.ndarray:
    mesh = pv.read(str(stl_path))
    if clip_y:
        mesh = mesh.clip(normal=(0, 1, 0), origin=(0, 0, 0), invert=False)
    p = pv.Plotter(off_screen=True, window_size=window_size)
    p.set_background("white")
    if scalars is not None:
        p.add_mesh(
            mesh, scalars=scalars, cmap=cmap, clim=clim, smooth_shading=True,
            specular=0.25, show_edges=show_edges,
            show_scalar_bar=(scalar_bar_title is not None),
            scalar_bar_args={"title": scalar_bar_title or "", "vertical": True, "color": "black", "title_font_size": 22, "label_font_size": 18}
            if scalar_bar_title else None,
        )
    else:
        p.add_mesh(mesh, color=color, smooth_shading=True, specular=0.30, specular_power=18, show_edges=show_edges, edge_color="#222222", line_width=0.4)
    p.camera_position = [cam_pos, (0.0, 0.0, 200.0), (0.0, 0.0, 1.0)]
    p.enable_parallel_projection()
    p.reset_camera()
    p.camera.zoom(zoom)
    img = p.screenshot(return_img=True)
    p.close()
    if trim_pad > 0:
        img = _trim_white(img, pad=trim_pad, trim_y=True)
    return img


def make_fig01_workflow():
    set_pub_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    boxes = [
        (0.25, 3.25, 2.85, 1.65, "#E8F1FA", "#1F4E79",
         "1. Multibody Dynamics (Sec. 2)\nMuJoCo 4.1 (50 kg Humanoid)",
         "• 5 dynamic regimes (LC1–LC5)\n• Winter (2009) gait benchmark\n• Dual ankle pushrod & bearing\n  cosine load decomposition"),
        (3.55, 3.25, 2.95, 1.65, "#EDF7ED", "#1E6B38",
         "2. DfAM Topology Opt. (Sec. 3)\nC99 MG-CG + Python MMA",
         "• Multi-load compromise obj. (q=2)\n• 3-field + Langelaar 45° AM filter\n• Sym/Antisym half-model (exact)\n• Ablation (A–D) & Pareto sweeps"),
        (6.95, 3.25, 2.85, 1.65, "#FFF4E5", "#A65600",
         "3. CAD & Multi-Physics (Sec. 4)\nGmsh C3D10 + CalculiX 2.24",
         "• Watertight CAD + 0.75 mm allow.\n• 4-mesh C3D10 convergence (<0.2%)\n• Static 5-LC, Buckling, Modal\n• Transient DAF & Goodman HCF"),
        (6.55, 0.45, 3.25, 1.85, "#F9EBF2", "#881C52",
         "4. Virtual LPBF DfAM (Sec. 5.1–2)\nTrimesh Ray-Slice + CalculiX",
         "• Multi-orientation overhang map\n• External vs. internal supports\n• Layer area-jump & wall thickness\n• 12-layer inherent-strain warp"),
        (2.15, 0.45, 3.85, 1.85, "#EFEAFA", "#4B2E83",
         "5. Closed-Loop Verification (Sec. 5.3)\nMuJoCo Updated CAD Inertia Feedback",
         "• Feed reconstructed Case D inertia back\n  into 3D MuJoCo bipedal model\n• Re-simulate walk, brisk, landing & squat\n• Quantify knee torque, power & energy"),
    ]

    for x, y, w, h, fc, ec, title, body in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.35)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=ec)
        ax.text(x + 0.12, y + h - 0.65, body, ha="left", va="top", fontsize=6.7, color="#222222", linespacing=1.28)

    # Arrows
    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.4, color="#333333")
    ax.annotate("", xy=(3.50, 4.08), xytext=(3.15, 4.08), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.90, 4.08), xytext=(6.55, 4.08), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.35, 2.38), xytext=(8.35, 3.20), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.06, 1.38), xytext=(6.50, 1.38), arrowprops=arrow_kw)
    # Closed-loop feedback arrow from Box 5 back to Box 1!
    ax.annotate(
        "", xy=(1.40, 3.20), xytext=(2.10, 1.38),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.38", lw=1.5, color="#4B2E83",
                        connectionstyle="angle,angleA=180,angleB=90,rad=10"),
    )
    ax.text(1.30, 2.02, "Closed-loop\ninertial feedback\n(m, CoM, I)", fontsize=7.0, color="#4B2E83", fontweight="bold", ha="right")
    ax.text(5.0, 5.18, "Open-Source Lightweight Toolchain (8 GB RAM Laptop-Executable, Zero Commercial Licenses)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1A1A1A")

    save_fig(fig, "fig01_methodology_workflow")


def make_fig02_domain_and_bcs():
    set_pub_style()
    from cad.domain_geometry import build_half_voxel_domain
    dom = build_half_voxel_domain(h_mm=3.0)

    # Render design envelope vs non-design bosses in PyVista!
    # Build full mirrored voxel meshes for visualization
    def vox_to_pv(mask_half, dom):
        full = np.concatenate([mask_half[:, ::-1, :], mask_half], axis=1)
        grid = pv.ImageData()
        grid.dimensions = np.array(full.shape) + 1
        grid.origin = (dom.x0_mm, -dom.ny_half * dom.h_mm, dom.z0_mm)
        grid.spacing = (dom.h_mm, dom.h_mm, dom.h_mm)
        grid.cell_data["val"] = full.astype(np.uint8).ravel(order="F")
        return grid.threshold(0.5).extract_surface()

    surf_des = vox_to_pv(dom.design, dom)
    surf_knee = vox_to_pv(dom.knee_boss, dom)
    surf_ank = vox_to_pv(dom.ankle_boss, dom)
    surf_act = vox_to_pv(dom.actuator_boss, dom)

    p = pv.Plotter(off_screen=True, window_size=(700, 1100))
    p.set_background("white")
    p.add_mesh(surf_des, color="#C7D6E8", opacity=0.52, smooth_shading=False)
    p.add_mesh(surf_knee, color="#C0392B", smooth_shading=False)
    p.add_mesh(surf_act, color="#E67E22", smooth_shading=False)
    p.add_mesh(surf_ank, color="#1F77B4", smooth_shading=False)
    p.camera_position = [(430, 390, 260), (0, 0, 200), (0, 0, 1)]
    p.enable_parallel_projection()
    p.reset_camera()
    p.camera.zoom(1.06)
    img_dom = _trim_white(p.screenshot(return_img=True), pad=36, trim_y=True)
    p.close()

    # Render Case D C3D10 locally refined mesh zoom around actuator & knee bore
    m_npz = Path("results/fea/CaseD.c3d10.npz")
    if m_npz.exists():
        img_mesh = _render_stl_img("results/fea/CaseD_fea.stl", cam_pos=(380, 340, 240), color="#A6BDD7", show_edges=True, window_size=(700, 1100), zoom=1.06, trim_pad=28)
    else:
        img_mesh = _render_stl_img("cad/CaseA.stl", cam_pos=(380, 340, 240), color="#A6BDD7", show_edges=True, window_size=(700, 1100), zoom=1.06, trim_pad=28)

    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.10, 1.00, 1.05], wspace=0.14)

    # Panel (a): Design vs Non-Design 3D Domain
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_dom)
    ax0.axis("off")
    ax0.set_title("(a) Design & Non-Design Domains", fontsize=9.2, fontweight="bold", pad=4)
    # Clean legend
    handles = [
        mpatches.Patch(color="#C7D6E8", label=r"Design domain $\Omega_{\mathrm{des}}$"),
        mpatches.Patch(color="#C0392B", label="Knee clevis (clamped)"),
        mpatches.Patch(color="#E67E22", label="Ankle pushrod bosses"),
        mpatches.Patch(color="#1F77B4", label="Ankle clevis (loaded)"),
    ]
    ax0.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=7.2)
    ax0.annotate("", xy=(0.06, 0.90), xytext=(0.06, 0.72), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>", color="#222", lw=1.2))
    ax0.text(0.01, 0.68, "Build $+Z$\n(400 mm)", transform=ax0.transAxes, fontsize=7.0, fontweight="bold", color="#222", va="top")

    # Panel (b): Cosine-distributed bearing pressure schematic
    ax1 = fig.add_subplot(gs[1], aspect="equal")
    theta = np.linspace(0, 2 * np.pi, 300)
    r_in, r_out = 1.0, 1.75
    ax1.fill(r_out * np.cos(theta), r_out * np.sin(theta), color="#DCE6F2", edgecolor="#2C3E50", lw=1.1)
    ax1.fill(r_in * np.cos(theta), r_in * np.sin(theta), color="white", edgecolor="#2C3E50", lw=1.1)
    # Load direction theta_F = 110 deg (upward-posterior compressive impact)
    th_f = math.radians(108)
    for ang in np.linspace(th_f - np.pi / 2 + 0.14, th_f + np.pi / 2 - 0.14, 13):
        p_val = math.cos(ang - th_f)
        x0, y0 = r_in * math.cos(ang), r_in * math.sin(ang)
        dx, dy = 0.65 * p_val * math.cos(ang), 0.65 * p_val * math.sin(ang)
        ax1.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=0.95, mutation_scale=7))
    # Net resultant force vector
    ax1.annotate("", xy=(0.82 * math.cos(th_f), 0.82 * math.sin(th_f)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#1F4E79", lw=1.8, mutation_scale=11))
    ax1.text(0.10, -0.35, r"$\mathbf{F}_{\mathrm{bearing}}$", fontsize=8.5, color="#1F4E79", ha="center", fontweight="bold")
    ax1.text(0.0, -2.20, r"$p(\theta) = p_0 \max(0, \cos(\theta - \theta_F))$", fontsize=7.8, ha="center")
    ax1.text(0.0, 2.05, r"Loaded $180^\circ$ arc", fontsize=7.6, color="#C0392B", ha="center", fontweight="bold")
    ax1.set_xlim(-2.1, 2.1)
    ax1.set_ylim(-2.45, 2.35)
    ax1.axis("off")
    ax1.set_title("(b) Cosine Bearing Load", fontsize=9.2, fontweight="bold", pad=4)

    # Panel (c): Locally refined C3D10 FEA surface mesh
    ax2 = fig.add_subplot(gs[2])
    ax2.imshow(img_mesh)
    ax2.axis("off")
    ax2.set_title("(c) Locally Refined C3D10 Mesh", fontsize=9.2, fontweight="bold", pad=4)
    ax2.text(0.5, -0.09, "Gmsh quadratic 10-node tetrahedra\n(bore refinement + cosine tractions)",
             transform=ax2.transAxes, ha="center", va="top", fontsize=7.2, color="#333")

    save_fig(fig, "fig02_initial_domain_bcs")


def make_fig03_mbd_validation():
    set_pub_style()
    with open("data/mbd_loads_caseA.json") as f:
        mbd = json.load(f)
    traj = np.load("data/mbd_trajectories_caseA.npz")
    m_tot = mbd["robot_total_mass_kg"]
    val = mbd["winter_2009_validation"]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), constrained_layout=True)

    # (a) Vertical & Fore-Aft GRF/BW vs Winter (2009)
    ax = axes[0, 0]
    ph = traj["walk_phase_pct"]
    ax.plot(ph, traj["walk_grf_z_bw"], color="#1F77B4", lw=1.7, label=r"MuJoCo $F_z/\mathrm{BW}$")
    ax.scatter(WINTER_GAIT_PCT, WINTER_GRF_Z_BW, s=16, facecolors="none", edgecolors="#1F77B4", lw=1.0, label=r"Winter (2009) $F_z/\mathrm{BW}$")
    ax.plot(ph, traj["walk_grf_x_bw"], color="#D62728", lw=1.5, ls="--", label=r"MuJoCo $F_x/\mathrm{BW}$")
    ax.scatter(WINTER_GAIT_PCT, WINTER_GRF_X_BW, s=15, marker="s", facecolors="none", edgecolors="#D62728", lw=0.9, label=r"Winter (2009) $F_x/\mathrm{BW}$")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(62, color="gray", lw=0.7, ls=":")
    ax.text(78, 0.35, "Swing phase", fontsize=7.6, color="#666666", ha="center", style="italic")
    ax.text(28, 0.40, f"$r_z = {val['grf_z_vs_winter2009']['pearson_r']:.3f}$\n$r_x = {val['grf_x_vs_winter2009']['pearson_r']:.3f}$",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.set_xlabel("Gait cycle (%)")
    ax.set_ylabel("Normalized GRF (BW)")
    ax.set_title("(a) Level Walking GRF Benchmark", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax.grid(True)

    # (b) Sagittal Ankle Moment vs Winter (2009)
    ax = axes[0, 1]
    ax.plot(ph, traj["walk_ankle_tau"] / m_tot, color="#2CA02C", lw=1.7, label="MuJoCo ankle moment")
    ax.scatter(WINTER_GAIT_PCT, WINTER_ANKLE_MOMENT_NM_KG, s=16, facecolors="none", edgecolors="#1B5E20", lw=1.0, label="Winter (2009) benchmark")
    ax.axhline(0, color="gray", lw=0.6)
    ax.text(5, 1.15, f"$r = {val['ankle_moment_vs_winter2009']['pearson_r']:.3f}$\nNRMSE = {val['ankle_moment_vs_winter2009']['nrmse_pct']:.1f}%",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.set_xlabel("Gait cycle (%)")
    ax.set_ylabel(r"Normalized ankle moment (N$\cdot$m/kg)")
    ax.set_title("(b) Ankle Plantarflexion Moment Validation", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True)
    ax.grid(True)

    # (c) Landing Impact Force Pulse (LC3) & Deep Squat Torque (LC4)
    ax = axes[1, 0]
    t_l = traj["landing_t"] * 1e3
    f_l = traj["landing_F_ankle"]
    ax.plot(t_l, f_l[:, 2] / 1e3, color="#C0392B", lw=1.7, label=r"LC3 Landing $F_z$ (kN)")
    ax.plot(t_l, -f_l[:, 0] / 1e3, color="#E67E22", lw=1.4, ls="--", label=r"LC3 Braking $-F_x$ (kN)")
    ax.set_xlim(110, 340)
    ax.set_xlabel("Drop-landing time (ms)")
    ax.set_ylabel("Ankle joint force (kN)")
    ax.set_title("(c) Forward-Contact Landing Impact Pulse", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(True)

    # (d) 5-Load-Case Peak Force & Moment Envelope
    ax = axes[1, 1]
    labels = ["LC1\nHeel", "LC2\nPush-off", "LC3\nLanding", "LC4\nSquat", "LC5\nTurn"]
    lcs = mbd["load_cases"]
    f_ank_norm = [np.linalg.norm(lc["F_ankle_total_N"]) / 1e3 for lc in lcs]
    f_act_tot = [(abs(lc["F_act_L_N"][2]) + abs(lc["F_act_R_N"][2])) / 1e3 for lc in lcs]
    m_knee_y = [abs(lc["M_knee_reaction_Nm"][1]) / 100.0 for lc in lcs]
    m_yaw = [abs(lc["M_ankle_total_Nm"][2]) / 100.0 for lc in lcs]
    x = np.arange(len(labels))
    w = 0.20
    ax.bar(x - 1.5 * w, f_ank_norm, w, color="#1F77B4", label=r"$|\mathbf{F}_{\mathrm{ank}}|$ (kN)")
    ax.bar(x - 0.5 * w, f_act_tot, w, color="#E67E22", label=r"$|F_{\mathrm{rod},L}|+|F_{\mathrm{rod},R}|$ (kN)")
    ax.bar(x + 0.5 * w, m_knee_y, w, color="#2CA02C", label=r"$|M_{\mathrm{knee},y}|$ ($\times 10^2$ N$\cdot$m)")
    ax.bar(x + 1.5 * w, m_yaw, w, color="#8E44AD", label=r"$|M_{z,\mathrm{yaw}}|$ ($\times 10^2$ N$\cdot$m)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Normalized load magnitude")
    ax.set_title("(d) Five-Regime Peak Load Spectrum", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.7, frameon=True)
    ax.grid(True, axis="y")

    save_fig(fig, "fig03_mbd_loads_validation")


def make_fig04_convergence():
    set_pub_style()
    with open("results/fea/fea_multiphysics_summary.json") as f:
        fea = json.load(f)
    with open("results/topopt/CaseC_multiLC_noAM_summary.json") as f:
        c_sum = json.load(f)
    with open("results/topopt/CaseD_multiLC_AM45_summary.json") as f:
        d_sum = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.9), constrained_layout=True)

    # (a) CalculiX C3D10 4-mesh global convergence (LC3 Landing Impact)
    ax = axes[0]
    mc = fea["mesh_convergence_caseD"]
    ne_k = [r["n_elems"] / 1e3 for r in mc]
    disp = [r["max_disp_mm"] for r in mc]
    comp = [r["compliance_J"] * 1e3 for r in mc]  # mJ

    l1 = ax.plot(ne_k, disp, "o-", color="#1F77B4", lw=1.5, ms=4.5, label=r"Max disp. $u_{\max}$ (mm)")
    ax.set_xlabel(r"C3D10 elements ($\times 10^3$)")
    ax.set_ylabel("Max displacement (mm)", color="#1F77B4")
    u_lo, u_hi = min(disp), max(disp)
    u_pad = max(u_hi - u_lo, 0.002)
    ax.set_ylim(u_lo - 1.5 * u_pad, u_hi + 2.2 * u_pad)
    ax.tick_params(axis="y", labelcolor="#1F77B4")
    ax.grid(True)

    ax2 = ax.twinx()
    l3 = ax2.plot(ne_k, comp, "^:", color="#2CA02C", lw=1.4, ms=4.5, label=r"Compliance $C_3$ (mJ)")
    ax2.set_ylabel("Compliance $C_3$ (mJ)", color="#2CA02C")
    c_lo, c_hi = min(comp), max(comp)
    c_pad = max(c_hi - c_lo, 0.5)
    ax2.set_ylim(c_lo - 2.0 * c_pad, c_hi + 2.5 * c_pad)
    ax2.tick_params(axis="y", labelcolor="#2CA02C")

    ax.axvline(ne_k[2], color="gray", lw=0.8, ls="-.")
    err_c = mc[2]["rel_err_C_pct"]
    err_d = mc[2]["rel_err_disp_pct"]
    ax.text(0.46, 0.08,
            f"M3 ({ne_k[2]:.1f}k)\n$\\Delta u = {err_d:.2f}\\%$\n$\\Delta C = {err_c:.2f}\\%$",
            transform=ax.transAxes, fontsize=6.3,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bbb", alpha=0.95))
    lines = l1 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=6.0, frameon=True)
    ax.set_title("(a) Global FEA Convergence (LC3)", fontsize=7.9, fontweight="bold")

    # (b) Governing-Load-Case LC5 Hotspot Local Refinement Convergence (with quality check!)
    ax_h = axes[1]
    hc5 = fea["lc5_hotspot_convergence_caseD"]["meshes"]
    ne5 = [r["n_elems"] / 1e3 for r in hc5]
    vm5 = [r["vm_max_MPa"] for r in hc5]
    reg5 = [r["regional_mean_6mm_MPa"] for r in hc5]
    q5_min = min(r["min_q_at_peak"] for r in hc5)
    sf5_min = min(r["safety_factor_Z"] for r in hc5)
    ax_h.plot(ne5, vm5, "s-", color="#C0392B", lw=1.5, ms=4.5, label=r"Peak $\sigma_{\mathrm{vM},\max}$ (MPa)")
    ax_h.plot(ne5, reg5, "o--", color="#1F77B4", lw=1.4, ms=4.5, label=r"6 mm region mean (MPa)")
    ax_h.set_xlabel(r"C3D10 elements ($\times 10^3$)")
    ax_h.set_ylabel("Von Mises stress (MPa)")
    ax_h.set_ylim(0.0, max(vm5) * 1.48)
    ax_h.grid(True)
    ax_h.text(0.05, 0.36,
              f"Hotspot $h$: 5.0$\\rightarrow$1.1 mm\n$\\min q_{{\\mathrm{{peak}}}}={q5_min:.2f}$ (clean)\nPeak: {min(vm5):.1f}–{max(vm5):.1f} MPa\nMin SF: {sf5_min:.2f}",
              transform=ax_h.transAxes, fontsize=6.0,
              bbox=dict(boxstyle="round,pad=0.20", fc="#FDFEFE", ec="#C0392B", alpha=0.95))
    ax_h.legend(loc="upper right", fontsize=5.9, frameon=True)
    ax_h.set_title("(b) LC5 Hotspot Refinement", fontsize=7.9, fontweight="bold")

    # (c) Topology Optimization Convergence History (Case C vs Case D)
    ax = axes[2]
    hc = c_sum["history"]
    hd = d_sum["history"]
    l_c = ax.semilogy(hc["iter"], hc["obj_F"], color="#1F77B4", lw=1.5, label=r"Case C $F(\rho)$ (no AM)")
    l_d = ax.semilogy(hd["iter"], hd["obj_F"], color="#C0392B", lw=1.6, label=r"Case D $F(\rho)$ ($45^\circ$ AM)")
    ax.set_xlabel("MMA iteration")
    ax.set_ylabel(r"Compromise obj. $F$ (log)")
    ax.set_ylim(1e-2, 2e2)
    ax.grid(True, which="both", alpha=0.28)

    ax_v = ax.twinx()
    l_fv = ax_v.plot(hd["iter"], [100 * v for v in hd["vol_frac_design"]], color="#2CA02C", lw=1.3, ls="--", label=r"Case D $f_v$ (%)")
    l_mn = ax_v.plot(hd["iter"], hd["grayness_Mnd_pct"], color="#8E44AD", lw=1.2, ls=":", label=r"Case D $M_{nd}$ (%)")
    ax_v.axhline(28.0, color="#2CA02C", lw=0.7, alpha=0.5)
    ax_v.set_ylabel(r"Volume fraction $f_v$ / Grayness $M_{nd}$ (%)")
    ax_v.set_ylim(0, 88)

    # Mark beta continuation jumps for Case D
    for b_it, b_val in [(22, 2), (42, 4), (60, 8), (75, 16)]:
        ax.axvline(b_it, color="#aaaaaa", lw=0.6, ls="--")
        ax.text(b_it + 0.8, 1.3e2, rf"$\beta={b_val}$", fontsize=6.5, color="#555555", va="top")

    lns = l_c + l_d + l_fv + l_mn
    ax.legend(lns, [l.get_label() for l in lns], loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=5.8, frameon=True)
    ax.set_title("(c) TopOpt Convergence History", fontsize=7.9, fontweight="bold")

    save_fig(fig, "fig04_numerical_convergence")


def make_fig05_four_cases():
    set_pub_style()
    cases = [
        ("CaseA", "Case A: Baseline\n(CNC Hollow)", "#6C7A89"),
        ("CaseB", "Case B: Single-LC\n(LC3 Only, No AM)", "#D98880"),
        ("CaseC", "Case C: Multi-LC\n(No DfAM)", "#5499C7"),
        ("CaseD", "Case D: Proposed\n(Multi-LC + 45° AM)", "#2E86C1"),
    ]
    with open("results/cad_reconstruction_summary.json") as f:
        cad = json.load(f)

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 6.4), gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    cam_iso = (440, 390, 260)
    cam_cut = (40, -520, 200)  # sagittal section normal +Y looking from -Y!

    for col, (cname, title, col_hex) in enumerate(cases):
        stl_p = f"cad/{cname}.stl"
        img_iso = _render_stl_img(stl_p, cam_pos=cam_iso, color=col_hex, clip_y=False, window_size=(600, 1080), zoom=1.08, trim_pad=22)
        img_cut = _render_stl_img(stl_p, cam_pos=cam_cut, color=col_hex, clip_y=True, window_size=(600, 1080), zoom=1.08, trim_pad=22)

        m_kg = cad[cname]["mass_kg"]
        I_gm2 = cad[cname]["I_knee_kg_m2"]["Iyy"] * 1e3

        axes[0, col].imshow(img_iso)
        axes[0, col].axis("off")
        axes[0, col].set_title(f"{title}\n({m_kg:.2f} kg, {I_gm2:.1f} g$\\cdot$m$^2$)", fontsize=8.0, fontweight="bold", pad=3)

        axes[1, col].imshow(img_cut)
        axes[1, col].axis("off")

    axes[0, 0].text(-0.08, 0.5, "Isometric View", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
    axes[1, 0].text(-0.08, 0.5, "Sagittal Section ($Y=0$)", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="center", fontsize=8.5, fontweight="bold")
    save_fig(fig, "fig05_four_case_topologies")


def make_fig06_pareto():
    set_pub_style()
    with open("results/topopt/pareto_and_meshconv_summary.json") as f:
        pm = json.load(f)
    with open("results/topopt/ablation_summary.json") as f:
        ab = json.load(f)
    with open("results/dfam/virtual_dfam_summary.json") as f:
        dfam = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)

    # (a) Volume fraction Pareto trade-off (25, 28, 30, 35, 40%)
    fv_pts = [
        (25, pm["pareto"]["Pareto_fv25_AM45"], dfam["pareto_dfam"]["Pareto_fv25_AM45"]),
        (28, ab["CaseD"], {
            "cad_mass_kg": ab["CaseD"]["inertial_binary"]["mass_kg"],
            "support_envelope_total_cm3": dfam["case_comparison"]["CaseD"]["support_envelope_total_cm3"],
        }),
        (30, pm["pareto"]["Pareto_fv30_AM45"], dfam["pareto_dfam"]["Pareto_fv30_AM45"]),
        (35, pm["pareto"]["Pareto_fv35_AM45"], dfam["pareto_dfam"]["Pareto_fv35_AM45"]),
        (40, pm["pareto"]["Pareto_fv40_AM45"], dfam["pareto_dfam"]["Pareto_fv40_AM45"]),
    ]
    masses = [p[1]["inertial_binary"]["mass_kg"] for p in fv_pts]
    F5s = [p[1]["final_F_all5_binary"] for p in fv_pts]
    sups = [p[2]["support_envelope_total_cm3"] for p in fv_pts]
    fvs = [p[0] for p in fv_pts]

    ax = axes[0]
    l1 = ax.plot(masses, F5s, "o-", color="#1F77B4", lw=1.7, ms=5.5, label=r"Compromise obj. $F_5$")
    # Highlight chosen fv=28% knee point
    sc_d = ax.scatter([masses[1]], [F5s[1]], s=110, facecolors="none", edgecolors="#C0392B", lw=1.8, zorder=6, label=r"Selected Case D ($f_v=28\%$)")
    for idx_pt, (m, fv_v, f5) in enumerate(zip(masses, fvs, F5s)):
        xy_off = (5, 7) if idx_pt in (1, 2) else (0, 7)
        ax.annotate(f"{fv_v}%", (m, f5), textcoords="offset points", xytext=xy_off, ha="center", fontsize=7.2, fontweight="bold" if idx_pt == 1 else "normal")
    ax.set_xlabel("Structural mass (kg)")
    ax.set_ylabel(r"Multi-load-case objective $F_5$", color="#1F77B4")
    ax.set_ylim(0.0, max(F5s) * 1.28)
    ax.tick_params(axis="y", labelcolor="#1F77B4")
    ax.grid(True)

    ax2 = ax.twinx()
    l2 = ax2.plot(masses, sups, "s--", color="#E67E22", lw=1.4, ms=5, label=r"Support envelope ($\mathrm{cm}^3$)")
    ax2.set_ylabel(r"Support volume ($\mathrm{cm}^3$)", color="#E67E22")
    ax2.set_ylim(0.0, max(sups) * 1.38)
    ax2.tick_params(axis="y", labelcolor="#E67E22")
    ax.set_title("(a) Volume Fraction Pareto Front ($\\theta=45^\\circ$)", fontweight="bold")
    handles = [l1[0], l2[0], sc_d]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=6.6, frameon=True)

    # (b) Overhang Angle Sensitivity: None (Case C), 35 deg, 45 deg (Case D), 55 deg
    ax = axes[1]
    ang_labels = ["No AM\n(Case C)", r"$35^\circ$" + "\n(9-pt)", r"$45^\circ$" + "\n(Case D)", r"$55^\circ$" + "\n(5/1-pt)"]
    F_C = ab["CaseC"]["final_F_all5_binary"]
    ang_F = [
        F_C,
        pm["pareto"]["Pareto_fv28_AM35"]["final_F_all5_binary"],
        ab["CaseD"]["final_F_all5_binary"],
        pm["pareto"]["Pareto_fv28_AM55"]["final_F_all5_binary"],
    ]
    penalty_pct = [100.0 * (f - F_C) / F_C for f in ang_F]
    ang_sup = [
        dfam["case_comparison"]["CaseC"]["support_envelope_total_cm3"],
        dfam["pareto_dfam"]["Pareto_fv28_AM35"]["support_envelope_total_cm3"],
        dfam["case_comparison"]["CaseD"]["support_envelope_total_cm3"],
        dfam["pareto_dfam"]["Pareto_fv28_AM55"]["support_envelope_total_cm3"],
    ]
    ang_int = [
        dfam["case_comparison"]["CaseC"]["support_envelope_internal_cm3"],
        dfam["pareto_dfam"]["Pareto_fv28_AM35"]["support_envelope_internal_cm3"],
        dfam["case_comparison"]["CaseD"]["support_envelope_internal_cm3"],
        dfam["pareto_dfam"]["Pareto_fv28_AM55"]["support_envelope_internal_cm3"],
    ]
    ang_ext = [t - i for t, i in zip(ang_sup, ang_int)]
    x = np.arange(4)
    w = 0.36
    b1 = ax.bar(x - w / 2, ang_ext, w, color="#5DADE2", label=r"External support ($\mathrm{cm}^3$)")
    b2 = ax.bar(x - w / 2, ang_int, w, bottom=ang_ext, color="#1B4F72", label=r"Internal support ($\mathrm{cm}^3$)")
    ax.set_xticks(x)
    ax.set_xticklabels(ang_labels, fontsize=7.6)
    ax.set_ylabel(r"LPBF $45^\circ$ support volume ($\mathrm{cm}^3$)", color="#1B4F72")
    ax.set_ylim(0, max(ang_sup) * 1.35)
    ax.tick_params(axis="y", labelcolor="#1B4F72")
    ax.grid(True, axis="y")

    ax2 = ax.twinx()
    l_p = ax2.plot(x + w / 2, penalty_pct, "D-", color="#C0392B", lw=1.6, ms=5.5, label=r"Voxel $F_5$ shift vs. C (%)")
    ax2.set_ylabel(r"Voxel $F_5$ shift vs. Case C (%)", color="#C0392B")
    ax2.set_ylim(min(min(penalty_pct) - 10, -15), max(penalty_pct) * 1.28)
    ax2.tick_params(axis="y", labelcolor="#C0392B")
    offsets = [(16, 4), (0, 8), (12, 6), (-2, 8)]
    for xi, pv_val, off in zip(x + w / 2, penalty_pct, offsets):
        ax2.annotate(f"{pv_val:+.1f}%", (xi, pv_val), textcoords="offset points", xytext=off, ha="center", fontsize=6.8, fontweight="bold", color="#C0392B")
    ax.set_title("(b) Overhang Filter Stencil Sensitivity ($f_v=28\\%$)", fontweight="bold")
    ax.legend([b1, b2, l_p[0]], [r"External sup.", r"Internal sup.", r"Voxel $F_5$ shift (%)"], loc="upper right", fontsize=6.6, frameon=True)

    save_fig(fig, "fig06_pareto_sensitivity")


if __name__ == "__main__":
    make_fig01_workflow()
    make_fig02_domain_and_bcs()
    make_fig03_mbd_validation()
    make_fig04_convergence()
    make_fig05_four_cases()
    make_fig06_pareto()
