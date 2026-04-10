"""
Regenerate figure1_iid.{pdf,png} — 1x2 figure for Section 4.1:
  (a) Monte Carlo curve of E[W_t] + closed-form bound C_GL = 4.20
  (b) Rigorous total-variation bound 38.65/t + warm-up horizon

This script is a standalone extract of the i.i.d.-panel generator
from split_figures.py, packaged for the MCAP supplementary material.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Allow running from src/ or from project root
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from sensitivity_and_figures import (
    apply_style, COLOR_CGL, COLOR_PH, COLOR_TRUE, COLOR_AUX,
)
from honest_mc_and_2d import mc_iid_E_W, D_IID, P_IID, LAM_IID

apply_style()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# --- Panel (a): E[W_t] + C_GL ---
print("Running i.i.d. MC for Figure 1(a)...")
t_iid = np.linspace(0.1, 30, 80)
EW_iid_mean, EW_iid_lo, EW_iid_hi = mc_iid_E_W(t_iid, N=15000, seed=42)
EW_iid_inf = (D_IID**2 + 2*(1-P_IID)*D_IID/LAM_IID + 2*(1-P_IID)/LAM_IID**2) / \
             (2 * (D_IID + (1-P_IID)/LAM_IID))
C_GL_iid = 4.20

ax = axes[0]
ax.plot(t_iid, EW_iid_mean, color=COLOR_PH,
        label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N=15{,}000$)')
ax.fill_between(t_iid, EW_iid_lo, EW_iid_hi, alpha=0.2, color=COLOR_PH,
                label=r'$95\%$ CI')
ax.axhline(EW_iid_inf, color=COLOR_TRUE, linestyle='--',
           label=rf'$\mathbb{{E}}[W_\infty] \approx {EW_iid_inf:.2f}$')
ax.axhline(C_GL_iid, color=COLOR_CGL, linewidth=2.0,
           label=rf'$C_{{\mathrm{{GL}}}} = {C_GL_iid}$')
ax.set_xlabel(r'$t$')
ax.set_ylabel(r'$\mathbb{E}[W_t]$')
ax.set_title(r'(a) I.i.d. mixed: $\mathbb{E}[W_t]$ and $C_{\mathrm{GL}}$')
ax.set_xlim(0, 30)
ax.set_ylim(0, 5)
ax.legend(loc='upper right')

# --- Panel (b): Rigorous TV bound ---
ax = axes[1]
t_tv = np.linspace(150, 500, 400)
tv_bound = 38.65 / t_tv
ax.plot(t_tv, tv_bound, color=COLOR_CGL, linewidth=2.0,
        label=r'TV bound $38.65/t$')
ax.axhline(0.10, color=COLOR_TRUE, linestyle=':', label=r'$\varepsilon = 0.10$')
t_warm = 386
ax.axvline(t_warm, color=COLOR_AUX, linestyle='--', alpha=0.6)
ax.annotate(rf'$t_{{\mathrm{{warm}}}} = {t_warm}$',
            xy=(t_warm, 0.12), xytext=(t_warm + 20, 0.18),
            fontsize=9,
            arrowprops=dict(arrowstyle='->', color=COLOR_AUX))
ax.set_xlabel(r'$t$')
ax.set_ylabel('TV bound')
ax.set_title(r'(b) I.i.d. mixed: rigorous TV bound')
ax.set_xlim(150, 500)
ax.set_ylim(0, 0.30)
ax.legend(loc='upper right')

plt.tight_layout()
plt.savefig('figure1_iid.pdf')
plt.savefig('figure1_iid.png')
print("Saved: figure1_iid.pdf, figure1_iid.png")
