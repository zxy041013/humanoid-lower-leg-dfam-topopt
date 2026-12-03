# Open-Source Multi-Load-Case DfAM Topology Optimization of a Humanoid Robot Lower Leg

> **Double-Blind Peer Review Artifact** — Accompanying open-source software, verified numerical summaries, and reconstructed watertight CAD (STL) geometries for the manuscript *"Lightweight structural design of a humanoid robot lower leg using multi-load-case topology optimization with additive manufacturing constraints"*. All author and institutional identifiers have been removed for anonymous review.

## Overview

This repository implements a transparent, laptop-executable (**8 GB RAM**) open-source workflow for lightweight structural design of an adult-scale ($50\,\mathrm{kg}$) humanoid robot lower leg fabricated from laser powder bed fusion (LPBF) **AlSi10Mg**:

1. **Multibody dynamics & biomechanical load validation (`dynamics/`)**: 18-DOF floating-base humanoid model in **MuJoCo 4.1** across five dynamic locomotion regimes (LC1 level heel-strike, LC2 brisk push-off, LC3 asymmetric drop landing, LC4 loaded deep squat, LC5 lateral cutting pivot), benchmarked against human gait biomechanics ($r = 0.986$ GRF, $r = 0.968$ ankle moment).
2. **Matrix-free 3D MG-CG multi-load-case DfAM topology optimizer (`topopt/`)**: Multi-threaded **C99 + Python** elasticity kernel with exact sagittal symmetric/antisymmetric half-model decomposition, $L_2$ compromise programming, 3D cone filter, smooth Heaviside projection, **Langelaar's 3D self-supporting overhang filter** ($35^\circ / 45^\circ / 55^\circ$) with exact reverse-mode adjoint sensitivities, and MMA optimization (~12–16 min per 5-load-case 3D run in < 50 MB solver RAM).
3. **Watertight CAD reconstruction (`cad/`)**: Signed-distance blending of bearing rings, volume-calibrated marching cubes, and volume-preserving Taubin smoothing, including an as-printed manufacturing solid with $0.75\,\mathrm{mm}$ radial bore machining stock.
4. **Independent cross-solver multi-physics FEA (`fea/`)**: Locally refined quadratic tetrahedral (**C3D10**) meshing in **Gmsh 4.15** and verification in **CalculiX 2.24** covering four-mesh convergence, conservative $Z$-direction static strength, linear eigenvalue buckling (`*BUCKLE`), constrained natural frequencies (`*FREQUENCY`), transient millisecond landing impact (`*MODAL DYNAMIC`), and as-built modified Goodman high-cycle fatigue ($N > 10^7$, $K_s = 0.65$).
5. **Virtual LPBF manufacturability & inherent-strain distortion (`dfam/`)**: Multi-orientation overhang/support ray-casting ($0^\circ, 30^\circ, 45^\circ, 90^\circ$), 6-connected trapped-cavity detection, cross-sectional thermal area-jump proxies, 3D wall-thickness mapping, and sequential 12-lumped-layer inherent-strain CalculiX warpage analysis.
6. **Closed-loop dynamic inertial feedback (`dynamics/run_closed_loop_eval.py`)**: Re-embedding reconstructed CAD mass, center of mass, and full 3D inertia tensor into MuJoCo to confirm conservative load convergence ($-0.7\%$ to $-3.5\%$) and quantify joint torque, peak power, and per-stride energy reductions.

---

## Key Verified Results (Included in `results/` and `cad/`)

| Metric | Case A (CNC Baseline) | Case B (Single-LC) | Case C (Multi-LC, No AM) | **Case D (Proposed 45° DfAM)** | Pareto 55° Variant |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Structural CAD mass (kg, $\Delta\%$) | 2.190 (--) | 1.408 ($-35.7\%$) | 1.409 ($-35.7\%$) | **1.432 ($-34.6\%$)** | 1.417 ($-35.3\%$) |
| Structural $I_{yy,\mathrm{knee}}$ ($\mathrm{g\cdot m^2}$, $\Delta\%$) | 95.27 (--) | 55.34 ($-41.9\%$) | 60.72 ($-36.3\%$) | **67.16 ($-29.5\%$)** | 66.22 ($-30.5\%$) |
| Min. static yield SF ($\sigma_{y,Z}=230\,\mathrm{MPa}$) | 7.27 | **0.52 (fail)** | 2.36 | **1.55** | 3.38 |
| Linear buckling factor $\lambda_1$ (LC3) | 367.88 | -- | 35.57 | **158.60 ($4.46\times$ Case C)** | 233.0 |
| First natural frequency $f_1$ (Hz) | 372.3 | -- | 363.9 | **300.0** | 359.3 |
| Transient landing DAF / Dynamic SF | 1.102 / 11.55 | -- | -- | **1.203 / 2.65** | -- |
| As-built Goodman HCF $n_{f,\min}$ ($10^7$ cyc.) | 14.64 | **0.80 (fail)** | 11.39 | **7.78** | 10.33 |
| Virtual LPBF total / internal supports ($\mathrm{cm}^3$) | 723.5 / 643.1 | 708.2 / 492.3 | 923.3 / 831.1 | **173.4 / 120.4 ($-81.2\%$ / $-85.5\%$)** | 93.8 / -- ($-89.8\%$) |
| Voxel trapped cavities / Max area jump | 0 / -- | 0 / -- | 4 / 127.4% | **0 / 41.1% ($-67.7\%$)** | 0 / 34.4% |
| Max bore radial warpage (12-layer IS, mm) | -- | -- | 0.150 (act. 0.150) | **0.153 (act. 0.075, $-50\%$)** | -- |
| Closed-loop brisk-walk peak knee power | 183.8 W | -- | -- | **162.9 W ($-11.4\%$)** | -- |
| Closed-loop per-stride knee energy ($1.25 / 1.65\,\mathrm{m/s}$) | 25.68 / 41.31 J | -- | -- | **24.34 / 38.68 J ($-5.2\%$ / $-6.4\%$)** | -- |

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
│   └── stl_CaseD_as_printed_and_AM55.zip  # As-printed Case D (0.75 mm bore stock) & 55-deg variant STLs
├── fea/
│   ├── run_calculix_fea.py      # Gmsh C3D10 meshing + CalculiX static, buckling, modal, fatigue pipeline
│   ├── finish_fea_modal_dyn_and_conv.py  # Transient *MODAL DYNAMIC landing impact & mesh convergence
│   └── fix_transient_and_conv.py         # Fixed-geometry 4-mesh convergence (M1–M4) & transient verification
├── dfam/
│   └── virtual_am_eval.py       # Multi-orientation ray-cast support slicing, wall thickness & 12-layer IS FEA
├── figures/
│   ├── generate_fig1_to_6.py    # Reproduces Figures 1–6
│   └── generate_fig7_to_11.py   # Reproduces Figures 7–11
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

# 4. Independent Gmsh C3D10 + CalculiX static, buckling, modal, transient impact & Goodman HCF verification
python fea/run_calculix_fea.py
python fea/fix_transient_and_conv.py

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
