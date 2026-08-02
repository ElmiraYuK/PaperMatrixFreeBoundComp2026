"""
Regenerate figures/figure2_2d_scan.{pdf,png} -- Figure 4 of the paper
(atomic-mass sensitivity, Section 4.3(iv)):

  (a) primary envelope bound C_GL^star over (p_1, p_2) in
      [0.05, 0.85]^2 (the intensity fallback varies only from 9.10 to
      9.26 on the same grid and is not shown);
  (b) exact fresh-start value E[W_0];
  (c) ratio C_GL^star / E[W_0].

Uniform 17 x 17 grid with step 0.05; the star marks the central point
(p_1, p_2) = (0.4, 0.3).  All quantities are exact closed forms from
src/model.py; pointwise envelopes are used automatically whenever the
conditional laws are not stochastically ordered.  The grid is saved to
data/scan_2d.npz.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np

from model import (COLOR_AUX, apply_style, c_gl_mm, c_gl_star, ew0_mm)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'data')
FIG_DIR = os.path.join(HERE, '..', 'figures')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

apply_style()

GRID_STEP = 0.05
p_vals = np.arange(0.05, 0.85 + 1e-9, GRID_STEP)          # 17 points
G = len(p_vals)
print(f"2D scan over (p_1, p_2) in [0.05, 0.85]^2, "
      f"{G} x {G} grid, step {GRID_STEP}")

C_star = np.zeros((G, G))
EW0 = np.zeros((G, G))
C_fb = np.zeros((G, G))

t0 = time.perf_counter()
for i, p1 in enumerate(p_vals):
    for j, p2 in enumerate(p_vals):
        C_star[i, j] = c_gl_star(p1, p2)
        EW0[i, j] = ew0_mm(p1, p2)
        C_fb[i, j] = c_gl_mm(p1, p2)
Ratio = C_star / EW0
print(f"grid evaluated in {time.perf_counter() - t0:.1f} s (closed form)")
print(f"  C_GL^star range: [{C_star.min():.3f}, {C_star.max():.3f}]"
      "   (paper: [3.83, 5.02])")
print(f"  E[W_0] range:    [{EW0.min():.3f}, {EW0.max():.3f}]"
      "   (paper: [1.40, 1.65])")
print(f"  ratio range:     [{Ratio.min():.3f}, {Ratio.max():.3f}]"
      "   (paper: [2.52, 3.27])")
print(f"  fallback range:  [{C_fb.min():.3f}, {C_fb.max():.3f}]"
      "   (paper, not shown: [9.10, 9.26])")

np.savez(os.path.join(DATA_DIR, 'scan_2d.npz'),
         p1_vals=p_vals, p2_vals=p_vals, grid_step=GRID_STEP,
         C_star_grid=C_star, EW0_grid=EW0, ratio_grid=Ratio,
         C_fallback_grid=C_fb)

# --- Plot ------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
P1, P2 = np.meshgrid(p_vals, p_vals, indexing='ij')
star_kw = dict(marker='*', color='yellow', s=150, edgecolor='black',
               linewidth=1, zorder=5)

panels = [
    (C_star, 'Reds', r'$C_{\mathrm{GL}}^{\star}$',
     r'(a) Primary bound $C_{\mathrm{GL}}^{\star}$'),
    (EW0, 'Blues', r'$\mathbb{E}[W_0]$',
     r'(b) Exact fresh-start value $\mathbb{E}[W_0]$'),
    (Ratio, 'Purples', r'$C_{\mathrm{GL}}^{\star}/\mathbb{E}[W_0]$',
     r'(c) Ratio $C_{\mathrm{GL}}^{\star}/\mathbb{E}[W_0]$'),
]
for ax, (Z, cmap, cbar_label, title) in zip(axes, panels):
    im = ax.contourf(P1, P2, Z, levels=20, cmap=cmap)
    plt.colorbar(im, ax=ax, label=cbar_label)
    cs = ax.contour(P1, P2, Z, levels=10, colors='black',
                    linewidths=0.5, alpha=0.4)
    ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
    ax.scatter([0.4], [0.3], **star_kw)
    ax.set_xlabel(r'$p_1$ (atom mass, regime 1)')
    ax.set_ylabel(r'$p_2$ (atom mass, regime 2)')
    ax.set_title(title)

axes[0].scatter([], [], label=r'central $(p_1,p_2)=(0.4,0.3)$', **star_kw)
axes[0].legend(loc='upper right', fontsize=7)

plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(os.path.join(FIG_DIR, f'figure2_2d_scan.{ext}'))
print(f"Saved: {FIG_DIR}/figure2_2d_scan.pdf, .png")
