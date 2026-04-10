# Supplementary material for "Closed-form computable convergence-rate bounds for renewal-type processes"

This repository contains the Python code, data, and figures supporting
the numerical experiments reported in Section 4 of:

> Kalimulina, E. Yu. (2026). *Closed-form computable convergence-rate
> bounds for renewal-type processes with dependent inter-renewal times:
> a matrix-free alternative to phase-type methods.* Methodology and
> Computing in Applied Probability (submitted).

## Contents

```
kalimulina2025-mcap-code/
├── README.md                         This file.
├── LICENSE                           MIT licence.
├── requirements.txt                  Python dependencies.
├── run_all.sh                        Regenerate all figures from scratch.
├── src/
│   ├── joint_ph.py                   Joint (J, phase) PH generator construction.
│   ├── transient_ph.py               Transient E[W_t] via eigendecomposition.
│   ├── sensitivity_and_figures.py    Core style, C_GL^MM(p1, p2, phi) evaluator.
│   ├── honest_mc_and_2d.py           Honest Monte Carlo for both models.
│   ├── regenerate_fig1_iid.py        Generates figure1_iid.pdf (Section 4.1).
│   ├── regenerate_fig2_mm.py         Generates figure2_mm.pdf (Section 4.2.4).
│   ├── regenerate_fig3_ph_robust.py  Generates figure3_ph_robust.pdf (Section 4.2.5).
│   └── regenerate_fig4_2d_scan.py    Generates figure2_2d_scan.pdf (Section 4.3(iv)).
├── data/
│   ├── transient_ph_results.csv      PH convergence table (used by Figure 3(a)).
│   ├── sensitivity_p1.csv            1D slice p1 ∈ [0.05, 0.85] (used by Figure 3(b)).
│   ├── sensitivity_p2.csv            1D slice p2 ∈ [0.05, 0.85] (used by Figure 3(b)).
│   └── scan_2d.npz                   Full 2D scan results (Figure 4).
└── figures/
    ├── figure1_iid.pdf               Section 4.1, i.i.d. atom-plus-exponential.
    ├── figure2_mm.pdf                Section 4.2.4, MC validation for MM model.
    ├── figure3_ph_robust.pdf         Section 4.2.5, PH convergence + 1D slices.
    └── figure2_2d_scan.pdf           Section 4.3(iv), 2D atomic-mass scan.
```

## System requirements

- Python 3.10 or later (tested on 3.11 and 3.12)
- 16 GB RAM recommended (all computations run comfortably on 8 GB)
- No GPU or specialised hardware is required
- Approximate runtime for the full pipeline: 3–5 minutes on a
  modern laptop (Intel Core i7 or equivalent)

## Installation

From the repository root:

```bash
pip install -r requirements.txt
```

This installs NumPy, SciPy, matplotlib, and pandas at pinned versions
that reproduce the numerical values reported in the paper.

## Reproducing the figures

### Option 1: regenerate everything from scratch

```bash
bash run_all.sh
```

This runs all four figure generation scripts in order and places the
resulting PDF and PNG files in the current directory. The total runtime
is approximately 3–5 minutes.

### Option 2: regenerate one figure at a time

Each `regenerate_*.py` script is standalone:

```bash
cd src
python regenerate_fig1_iid.py          # Figure 1 (Section 4.1)
python regenerate_fig2_mm.py           # Figure 2 (Section 4.2.4)
python regenerate_fig3_ph_robust.py    # Figure 3 (Section 4.2.5)
python regenerate_fig4_2d_scan.py      # Figure 4 (Section 4.3(iv))
```

The scripts expect the data files in `../data/` (relative to `src/`).

## Reproducing the specific numerical values

### Closed-form bound C_GL^MM

```python
from src.sensitivity_and_figures import compute_C_GL_MM_param
# Central parameter point of the paper (Section 4.2.1):
print(compute_C_GL_MM_param(p1=0.4, p2=0.3, phi=0.5))
# Output: 9.2252 (= 9.23 rounded to two decimals, as reported in §4.2.2)
```

### PH convergence values (Table 2)

```python
from src.transient_ph import transient_E_W_efficient
from src.joint_ph import build_joint_generator, stationary_distribution
import numpy as np

# For n = 100 (finest grid used in Table 2):
Q = build_joint_generator(n=100)
pi_0 = stationary_distribution(n=100)
t_grid = np.linspace(0, 50, 1001)
EW = transient_E_W_efficient(Q, pi_0, t_grid=t_grid)
print(f"sup_t E[W_t] = {EW.max():.4f}")  # ~1.5553
```

### Honest Monte Carlo for i.i.d. model

```python
from src.honest_mc_and_2d import mc_iid_E_W
import numpy as np

t = np.linspace(0.1, 30, 80)
mean, lo, hi = mc_iid_E_W(t, N=15000, seed=42)
# sup over t gives approximately 2.49, as reported in §4.1 Example 2.
print(f"sup_t MC estimate of E[W_t] ≈ {mean.max():.2f}")
```

## Randomness and reproducibility

All Monte Carlo scripts use fixed random seeds (`seed=42` by default)
to produce bit-exact reproducible output. Changing the seed will
change individual MC trajectories but should preserve the reported
aggregate statistics within the stated confidence intervals
(e.g. `sup_t E[W_t] ≈ 2.49 ± 0.01` for the i.i.d. model).

## Correspondence with the paper

| Paper element     | Script                          | Data/output                |
|-------------------|---------------------------------|----------------------------|
| §4.1 Figure 1     | `regenerate_fig1_iid.py`        | `figure1_iid.pdf`          |
| §4.2.4 Figure 2   | `regenerate_fig2_mm.py`         | `figure2_mm.pdf`           |
| §4.2.5 Table 2    | `transient_ph.py` (manual run)  | `transient_ph_results.csv` |
| §4.2.5 Figure 3   | `regenerate_fig3_ph_robust.py`  | `figure3_ph_robust.pdf`    |
| §4.3(iv) Figure 4 | `regenerate_fig4_2d_scan.py`    | `figure2_2d_scan.pdf`      |
| §4.3 Table 1      | (values reported in paper text) | —                          |

## Citing this code

If you use this code in your own work, please cite the paper.

## Licence

The code is released under the MIT Licence (see `LICENSE`).
The figures are released under CC BY 4.0.

## Contact

For questions about the code or numerical experiments, please contact
the author at the email listed in the paper.
