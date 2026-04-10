"""
Regenerate figure2_2d_scan.{pdf,png} — 1x3 figure for Section 4.3(iv):
  (a) C_GL^MM heatmap over (p1, p2)
  (b) True sup_t E[W_t] heatmap (from PH joint-gen, n=30)
  (c) Conservatism factor heatmap

This script regenerates the 2D atomic-mass sensitivity scan used
in the robustness discussion of Section 4.3.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import os

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from sensitivity_and_figures import (
    apply_style, compute_C_GL_MM_param, sup_EW_joint_ph_custom,
)

apply_style()

GRID_SIZE = 11

print(f"2D scan of C_GL^MM conservatism over (p_1, p_2), {GRID_SIZE}x{GRID_SIZE} grid")

p1_vals = np.linspace(0.05, 0.85, GRID_SIZE)
p2_vals = np.linspace(0.05, 0.85, GRID_SIZE)
C_GL_grid = np.zeros((GRID_SIZE, GRID_SIZE))
sup_grid = np.zeros((GRID_SIZE, GRID_SIZE))
cons_grid = np.zeros((GRID_SIZE, GRID_SIZE))

t0 = time.perf_counter()
for i, p1 in enumerate(p1_vals):
    for j, p2 in enumerate(p2_vals):
        C_GL = compute_C_GL_MM_param(p1, p2)
        sup_val = sup_EW_joint_ph_custom(np.array([p1, p2]), n=30)
        C_GL_grid[i, j] = C_GL
        sup_grid[i, j] = sup_val
        cons_grid[i, j] = C_GL / sup_val
elapsed = time.perf_counter() - t0
print(f"Grid evaluation: {elapsed:.1f} s")
print(f"C_GL^MM range: [{C_GL_grid.min():.4f}, {C_GL_grid.max():.4f}]")
print(f"sup_t E[W_t] range: [{sup_grid.min():.4f}, {sup_grid.max():.4f}]")
print(f"conservatism range: [{cons_grid.min():.3f}, {cons_grid.max():.3f}]")

np.savez('../data/scan_2d.npz',
         p1_vals=p1_vals, p2_vals=p2_vals,
         C_GL_grid=C_GL_grid, sup_grid=sup_grid, cons_grid=cons_grid)

# --- Plot ---
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
P1, P2 = np.meshgrid(p1_vals, p2_vals, indexing='ij')

# Panel (a): C_GL^MM heatmap
ax = axes[0]
im = ax.contourf(P1, P2, C_GL_grid, levels=20, cmap='Reds')
plt.colorbar(im, ax=ax, label=r'$C_{\mathrm{GL}}^{\mathrm{MM}}$')
cs = ax.contour(P1, P2, C_GL_grid, levels=10, colors='black',
                linewidths=0.5, alpha=0.4)
ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
ax.scatter([0.4], [0.3], marker='*', color='yellow', s=150,
           edgecolor='black', linewidth=1,
           label=r'paper $(p_1{=}0.4, p_2{=}0.3)$', zorder=5)
ax.set_xlabel(r'$p_1$ (atom mass, regime 1)')
ax.set_ylabel(r'$p_2$ (atom mass, regime 2)')
ax.set_title(r'(a) $C_{\mathrm{GL}}^{\mathrm{MM}}$ closed-form bound')
ax.legend(loc='upper right', fontsize=7)

# Panel (b): True sup_t E[W_t]
ax = axes[1]
im = ax.contourf(P1, P2, sup_grid, levels=20, cmap='Blues')
plt.colorbar(im, ax=ax, label=r'$\sup_t \mathbb{E}[W_t]$')
cs = ax.contour(P1, P2, sup_grid, levels=10, colors='black',
                linewidths=0.5, alpha=0.4)
ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
ax.scatter([0.4], [0.3], marker='*', color='yellow', s=150,
           edgecolor='black', linewidth=1, zorder=5)
ax.set_xlabel(r'$p_1$')
ax.set_ylabel(r'$p_2$')
ax.set_title(r'(b) True $\sup_t \mathbb{E}[W_t]$ (PH joint-gen)')

# Panel (c): Conservatism factor
ax = axes[2]
im = ax.contourf(P1, P2, cons_grid, levels=20, cmap='Purples')
plt.colorbar(im, ax=ax, label='conservatism factor')
cs = ax.contour(P1, P2, cons_grid, levels=10, colors='black',
                linewidths=0.5, alpha=0.4)
ax.clabel(cs, inline=True, fontsize=7, fmt='%.2f')
ax.scatter([0.4], [0.3], marker='*', color='yellow', s=150,
           edgecolor='black', linewidth=1, zorder=5)
ax.set_xlabel(r'$p_1$')
ax.set_ylabel(r'$p_2$')
ax.set_title(r'(c) Conservatism $C_{\mathrm{GL}}^{\mathrm{MM}} / \sup_t \mathbb{E}[W_t]$')

plt.tight_layout()
plt.savefig('figure2_2d_scan.pdf')
plt.savefig('figure2_2d_scan.png')
print("Saved: figure2_2d_scan.pdf, figure2_2d_scan.png")
