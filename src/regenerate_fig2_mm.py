"""
Regenerate figure2_mm.{pdf,png} as a 1x2 figure with only:
  (a) Monte Carlo curve + C_GL^MM = 9.23
  (b) Sensitivity of C_GL^MM to phi

Panels PH-convergence and atom-mass robustness move to separate figures
in §4.2.5 and §4.3 respectively (to be generated separately).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from sensitivity_and_figures import (
    apply_style, COLOR_CGL, COLOR_PH, COLOR_MC, COLOR_TRUE, COLOR_AUX,
    compute_C_GL_MM_param,
)
from honest_mc_and_2d import mc_mm_with_band

apply_style()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# --- Panel (a): MC curve + C_GL^MM ---
print("Generating MM MC curve for panel (a)...")
t_mm = np.linspace(0.05, 25, 200)
EW_mm_mean, EW_mm_lo, EW_mm_hi = mc_mm_with_band(t_mm, n_proxy=100, N_pseudo=5000)
EW_mm_inf = 1.31

ax = axes[0]
ax.plot(t_mm, EW_mm_mean, color=COLOR_PH,
        label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N=5{,}000$)')
ax.fill_between(t_mm, EW_mm_lo, EW_mm_hi, alpha=0.2, color=COLOR_PH,
                label=r'$95\%$ CI')
ax.axhline(EW_mm_inf, color=COLOR_TRUE, linestyle='--',
           label=rf'$\mathbb{{E}}[W_\infty] \approx {EW_mm_inf}$')
ax.axhline(1.56, color=COLOR_MC, linestyle=':',
           label=r'$\sup_t \mathbb{E}[W_t] \approx 1.56$')
ax.axhline(9.23, color=COLOR_CGL, linewidth=2.0,
           label=r'$C_{\mathrm{GL}}^{\mathrm{MM}} = 9.23$')
ax.set_xlabel(r'$t$')
ax.set_ylabel(r'$\mathbb{E}[W_t]$')
ax.set_title(r'(a) Dependent mixed: $\mathbb{E}[W_t]$ and $C_{\mathrm{GL}}^{\mathrm{MM}}$')
ax.set_xlim(0, 25)
ax.set_ylim(0, 10)
ax.legend(loc='upper right')

# --- Panel (b): Sensitivity to phi ---
print("Computing sensitivity to phi for panel (b)...")
phi_grid = np.linspace(0.3, 0.9, 7)
CGL_phi = [compute_C_GL_MM_param(0.4, 0.3, phi=phi) for phi in phi_grid]

ax = axes[1]
ax.plot(phi_grid, CGL_phi, 'o-', color=COLOR_CGL, markerfacecolor='white',
        label=r'$C_{\mathrm{GL}}^{\mathrm{MM}}(\varphi)$')
ax.axhline(1.56, color=COLOR_MC, linestyle=':',
           label=r'$\sup_t \mathbb{E}[W_t] \approx 1.56$')
ax.set_xlabel(r'$\varphi$ (i.i.d. component rate)')
ax.set_ylabel(r'$C_{\mathrm{GL}}^{\mathrm{MM}}$')
ax.set_title(r'(b) Sensitivity of bound to $\varphi$')
ax.legend(loc='upper right')

plt.tight_layout()
plt.savefig('figure2_mm.pdf')
plt.savefig('figure2_mm.png')
print("\nSaved: figure2_mm.pdf, figure2_mm.png (1x2, panels a and b)")

# Sanity: print the phi values and corresponding C_GL values so caption
# can be verified
print("\nSensitivity values for caption verification:")
for phi, cgl in zip(phi_grid, CGL_phi):
    print(f"  phi = {phi:.1f}: C_GL^MM = {cgl:.4f}")
