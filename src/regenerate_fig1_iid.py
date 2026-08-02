"""
Regenerate figures/figure1_iid.{pdf,png} -- Figure 1 of the paper
(Section 4.1, i.i.d. atom-plus-exponential model):

  (a) honest Monte Carlo estimate of E[W_t] (N = 15,000, seed 42,
      pointwise 95% band) with the levels E[W_inf] = 1.40 and
      C_GL = 4.20;
  (b) rigorous total-variation bound 116.7/t of eq. (28) with the
      tolerance eps = 0.10 and the warm-up horizon t_warm = 1167.

Every displayed constant is computed in src/model.py from the model
parameters (d, p, lambda) = (2, 0.5, 1); nothing is hard-coded here.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from mc_simulation import mc_iid_E_W
from model import (COLOR_AUX, COLOR_PH, COLOR_STAR, COLOR_TRUE, apply_style,
                   iid_constants)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

apply_style()
c = iid_constants()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# --- Panel (a): E[W_t] and C_GL -------------------------------------------
print("Running i.i.d. Monte Carlo for panel (a) (N = 15,000, seed 42)...")
t_iid = np.linspace(0.01, 30, 80)
ew_mean, ew_lo, ew_hi = mc_iid_E_W(t_iid, N=15000, seed=42)
print(f"  sup_t of the MC estimate = {ew_mean.max():.3f} "
      f"(exact sup = E[W_0] = {c.EW0:.2f})")

ax = axes[0]
ax.plot(t_iid, ew_mean, color=COLOR_PH,
        label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N=15{,}000$)')
ax.fill_between(t_iid, ew_lo, ew_hi, alpha=0.2, color=COLOR_PH,
                label=r'pointwise $95\%$ CI')
ax.axhline(c.EW_inf, color=COLOR_TRUE, linestyle='--',
           label=rf'$\mathbb{{E}}[W_\infty] = {c.EW_inf:.2f}$')
ax.axhline(c.C_GL, color=COLOR_STAR, linewidth=2.0,
           label=rf'$C_{{\mathrm{{GL}}}} = {c.C_GL:.2f}$')
ax.set_xlabel(r'$t$')
ax.set_ylabel(r'$\mathbb{E}[W_t]$')
ax.set_title(r'(a) I.i.d. mixed: $\mathbb{E}[W_t]$ and $C_{\mathrm{GL}}$')
ax.set_xlim(0, 30)
ax.set_ylim(0, 5)
ax.legend(loc='upper right')

# --- Panel (b): rigorous TV bound -----------------------------------------
tv_c = c.tv_numerator_displayed          # 116.7, rounded up from 116.669
eps = 0.10
t_warm = c.t_warm(eps)                   # 1167
print(f"TV bound numerator: exact {c.tv_numerator:.3f}, "
      f"displayed {tv_c}; t_warm({eps}) = {t_warm}")

ax = axes[1]
t_tv = np.linspace(400, 3000, 600)
ax.plot(t_tv, tv_c / t_tv, color=COLOR_STAR, linewidth=2.0,
        label=rf'TV bound ${tv_c}/t$')
ax.axhline(eps, color=COLOR_TRUE, linestyle=':',
           label=rf'$\varepsilon = {eps:.2f}$')
ax.axvline(t_warm, color=COLOR_AUX, linestyle='--', alpha=0.6)
ax.annotate(rf'$t_{{\mathrm{{warm}}}} = {t_warm}$',
            xy=(t_warm, eps), xytext=(t_warm + 250, 0.17),
            fontsize=9,
            arrowprops=dict(arrowstyle='->', color=COLOR_AUX))
ax.set_xlabel(r'$t$')
ax.set_ylabel('TV bound')
ax.set_title(r'(b) I.i.d. mixed: rigorous TV bound')
ax.set_xlim(400, 3000)
ax.set_ylim(0, 0.30)
ax.legend(loc='upper right')

plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(os.path.join(FIG_DIR, f'figure1_iid.{ext}'))
print(f"Saved: {FIG_DIR}/figure1_iid.pdf, .png")
