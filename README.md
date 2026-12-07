# Open-Source Multi-Load-Case DfAM Topology Optimization of a Humanoid Robot Lower Leg

> **Open-Source Supplementary Artifact** — Accompanying open-source software, verified numerical summaries, and reconstructed watertight CAD (STL) geometries for the manuscript *"Lightweight structural design of a humanoid robot lower leg using multi-load-case topology optimization with additive manufacturing constraints"*.

## Overview

This repository implements a transparent, laptop-executable (**8 GB RAM**) open-source workflow for lightweight structural design of an adult-scale ($50\,\mathrm{kg}$) humanoid robot lower leg fabricated from laser powder bed fusion (LPBF) **AlSi10Mg**:

1. **Multibody dynamics & biomechanical load validation (`dynamics/`)**: 18-DOF floating-base humanoid model in **MuJoCo 4.1** across five dynamic locomotion regimes (LC1 level heel-strike, LC2 brisk push-off, LC3 asymmetric drop landing, LC4 loaded deep squat, LC5 prescribed-foot-load lateral cutting), using derivative-consistent kinematics (verified automatically via `mj_differentiatePos` central finite differences), benchmarked against human gait biomechanics ($r = 0.986$ GRF, $r = 0.968$ ankle moment), and decomposed via exact six-axis pushrod--bearing static equilibrium ($< 10^{-9}\,\mathrm{N\cdot m}$).
2. **Matrix-free 3D MG-CG multi-load-case DfAM topology optimizer (`topopt/`)**: Multi-threaded **C99 + Python** elasticity kernel with exact sagittal symmetric/antisymmetric half-model decomposition, $L_2$ compromise programming, 3D cone filter, smooth Heaviside projection, **Langelaar's 3D self-supporting overhang filter** ($35^\circ / 45^\circ / 55^\circ$) with exact reverse-mode adjoint sensitivities, and MMA optimization (~11–14 min per 5-load-case 3D run in < 50 MB solver RAM).
3. **Watertight CAD reconstruction (`cad/`)**: Signed-distance blending of bearing rings, volume-calibrated marching cubes, and volume-preserving Taubin smoothing, including an as-printed manufacturing solid with $0.75\,\mathrm{mm}$ radial bore machining stock.
4. **Independent cross-solver multi-physics FEA (`fea/`)**: Locally refined quadratic tetrahedral (**C3D10**) meshing in **Gmsh 4.15** and verification in **CalculiX 2.24** covering four-mesh global convergence (LC3), four-mesh local hotspot convergence with Netgen element-quality monitoring (LC5, $\min q_{\mathrm{peak}} \ge 0.295$), conservative $Z$-direction static strength outside bearing-bore exclusions, linear eigenvalue buckling (`*BUCKLE`), constrained natural frequencies (`*FREQUENCY`), transient millisecond landing impact (`*MODAL DYNAMIC`), and two-snapshot (LC1/LC2) analytical as-built modified Goodman high-cycle fatigue screening ($N = 10^7$, $K_s = 0.65$).
5. **Virtual LPBF manufacturability & inherent-strain distortion (`dfam/`)**: Multi-orientation overhang/support ray-casting ($0^\circ, 30^\circ, 45^\circ, 90^\circ$), 6-connected trapped-cavity detection, exact analytical STL plane-slicing area-jump proxies ($0.13\%$ volume consistency with CAD), 3D wall-thickness mapping, and sequential 12-lumped-layer inherent-strain CalculiX warpage prediction.
6. **Closed-loop dynamic inertial feedback (`dynamics/run_closed_loop_eval.py`)**: Re-embedding reconstructed CAD mass, center of mass, and full 3D inertia tensor into MuJoCo under both body-weight-scaled and matched foot-force profiles to confirm conservative load convergence ($-0.7\%$ to $-3.3\%$) and quantify joint torque, peak power, and per-stride mechanical energy reductions.

---

## Key Verified Results (Included in `results/` and `cad/`)

| Metric | Case A (CNC Baseline) | Case B (Single-LC) | Case C (Multi-LC, No AM) | **Case D (Proposed 45° DfAM)** |
| :--- | :---: | :---: | :---: | :---: |
| Structural CAD mass (kg, $\Delta\%$) | 2.235 (--) | 1.436 ($-35.7\%$) | 1.436 ($-35.7\%$) | **1.434 ($-35.8\%$)** |
| Structural $I_{yy,\mathrm{knee}}$ ($\mathrm{g\cdot m^2}$, $\Delta\%$) | 99.03 (--) | 65.49 ($-33.9\%$) | 69.48 ($-29.8\%$) | **72.18 ($-27.1\%$)** |
| Min. model static yield SF ($\sigma_{y,Z}=230\,\mathrm{MPa}$, excl. bores) | 5.64 | 2.65 ($3.6\times$–$10.3\times$ softer) | 5.18 | **2.90 (hotspot conv. 2.83–2.84)** |
| Linear buckling factor $\lambda_1$ (LC3) | 223.67 | -- | 147.99 | **131.92** |
| First natural frequency $f_1$ (Hz) | 362.0 | -- | 366.7 | **318.1** |
| Transient landing DAF / Dynamic SF | 1.160 / 14.08 | -- | -- | **1.125 / 11.13** |
| Gait-snapshot (LC1/LC2) Goodman HCF screening $n_{f,\min}$ | 20.49 | 2.49 | 9.51 | **10.46** |
| Virtual LPBF total / internal supports ($\mathrm{cm}^3$) | 760.4 / 641.0 | 668.5 / 473.5 | 828.0 / 774.8 | **159.4 / 113.9 ($-80.8\%$ / $-85.3\%$)** |
| Voxel trapped cavities / Exact-slice max area jump | 0 / -- | 0 / -- | 4 / 72.6% | **0 / 26.3% ($-63.8\%$)** |
| 12-layer IS clamped XY warp / max bore radial dev. (mm) | -- | -- | 0.382 / 0.228 | **0.264 ($-30.8\%$) / 0.429 ($\le 57.2\%$ of 0.75 allow.)** |
| Closed-loop brisk-walk peak knee power | 186.6 W | -- | -- | **166.6 W ($-10.7\%$)** |
| Closed-loop per-stride knee energy ($1.25 / 1.65\,\mathrm{m/s}$) | 25.86 / 41.71 J | -- | -- | **24.55 / 39.16 J ($-5.1\%$ / $-6.1\%$; matched $-3.5\%$ / $-5.0\%$)** |

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── Makefile
├── environment.yml              # Conda/Mamba environment (Python 3.11 + CalculiX + Gmsh + MuJoCo)
├── requirements.txt             # Pip packages
├── data/                        # Design specifications, baseline Case A properties, extracted MBD loads
├── dynamics/
│   ├── humanoid_mbd.py          # 18-DOF MuJoCo gait/landing/squat/cutting model & Winter (2009) benchmark
│   └── run_closed_loop_eval.py  # Closed-loop CAD inertial re-embedding evaluation
├── topopt/
│   ├── mg_elasticity.c          # Multi-threaded C99 matrix-free 3-level MG-CG & Langelaar 3D AM filter
│   ├── mg_solver.py             # Cross-platform Python wrapper + unit verification suite (auto-compiles C99)
│   ├── mma.py                   # Svanberg MMA optimizer with 1D dual root solver
│   ├── optimizer.py             # Multi-load-case L2 compromise + three-field + AM filter driver
│   └── run_experiments.py       # Four-case ablation (Cases A–D), voxel mesh convergence, and Pareto sweeps
├── cad/
│   ├── domain_geometry.py       # Parametric lower-leg envelope, keep-out bores, and non-design domains
│   ├── reconstruct_cad.py       # SDF bore blending, marching cubes, and Taubin watertight CAD reconstruction
│   ├── stl_Cases_A_to_D.zip     # Lossless archive of watertight CAD solids (CaseA.stl – CaseD.stl)
│   ├── stl_CaseD_as_printed_and_AM55.zip  # As-printed Case D (0.75 mm bore stock) & 55-deg variant STLs
│   └── stl_fea_surfaces.zip     # Exact 3.1 mm marching-cubes FEA input surfaces (CaseA_fea.stl – CaseD_fea.stl)
├── fea/
│   ├── run_calculix_fea.py      # Gmsh C3D10 meshing + CalculiX static, buckling, modal, fatigue pipeline
│   ├── finish_fea_modal_dyn_and_conv.py  # Transient *MODAL DYNAMIC landing impact & mesh convergence
│   ├── fix_transient_and_conv.py         # Fixed-geometry 4-mesh global convergence (M1–M4) & transient verification
│   └── run_lc5_hotspot_conv.py           # Local hotspot 4-mesh convergence (LC5) with element-quality checks
├── dfam/
│   └── virtual_am_eval.py       # Multi-orientation ray-cast support slicing, wall thickness & 12-layer IS FEA
├── figures/
│   ├── generate_fig1_to_6.py    # Reproduces Figures 1–6
│   └── generate_fig7_to_11.py   # Reproduces Figures 7–10 (consolidated DfAM & closed-loop)
└── results/                     # All verified JSON summaries matching every table and number in the manuscript
```

> **Note on large binary files**: Multi-gigabyte CalculiX binary outputs (`.frd`, `.msh`, `.inp`) are excluded to keep the repository lightweight (~24 MB total); all scripts regenerate them deterministically on an 8 GB laptop. Watertight STL meshes in `cad/` are stored in lossless `.zip` archives (`unzip cad/stl_Cases_A_to_D.zip -d cad/`).

---

## Installation & Quick Verification (5 Seconds)

### Option A: Conda / Mamba (Recommended — includes CalculiX `ccx` and C99 compiler)

```bash
mamba env create -f environment.yml
mamba activate legpaper
```

### Option B: Existing Python 3.11+ Environment

```bash
pip install -r requirements.txt
# Ensure a C99 compiler (clang/gcc) and CalculiX (ccx) are available on PATH
```

### Fast Unit Verification (Auto-Compiles C99 Kernel & Verifies Core Numerics)

Run the standalone unit verification suite (takes **< 10 seconds** on a standard laptop):

```bash
python topopt/mg_solver.py
```

This automatically compiles `topopt/mg_elasticity.c` for macOS or Linux and verifies:
1. Matrix-free 3-level MG-CG vs. SciPy sparse direct factorization (relative displacement error $< 10^{-11}$);
2. Exact half-model symmetric/antisymmetric decomposition vs. full-3D reference (relative compliance error $\approx 2.6 \times 10^{-15}$);
3. Langelaar 3D overhang filter adjoint sensitivities ($35^\circ, 45^\circ, 55^\circ$) vs. central finite differences (relative error $< 10^{-4}$);
4. Full $32 \times 12 \times 152$ lower-leg voxel grid cold-start solve timing (~0.75 s, < 50 MB RAM).

---

## Reproducing the Full Pipeline

All commands execute from the repository root within **8 GB RAM**:

```bash
# 1. Multibody dynamics load extraction & Winter (2009) benchmark validation
python dynamics/humanoid_mbd.py

# 2. Multi-load-case DfAM topology optimization (Cases B–D, mesh convergence & Pareto sweeps)
python topopt/run_experiments.py

# 3. Watertight CAD STL reconstruction (including 0.75 mm bore stock model)
python cad/reconstruct_cad.py

# 4. Independent Gmsh C3D10 + CalculiX static, buckling, modal, transient impact & LC5 hotspot verification
PYTHONPATH=. python fea/run_calculix_fea.py
PYTHONPATH=. python fea/fix_transient_and_conv.py
PYTHONPATH=. python fea/run_lc5_hotspot_conv.py

# 5. Virtual LPBF multi-orientation support slicing, thermal proxies & 12-layer inherent-strain warpage
python dfam/virtual_am_eval.py

# 6. Closed-loop MuJoCo inertial feedback evaluation (Case A vs. Case D)
python dynamics/run_closed_loop_eval.py

# 7. Regenerate publication figures
python figures/generate_fig1_to_6.py
python figures/generate_fig7_to_11.py
```

---

## License

Released under the [MIT License](LICENSE).
