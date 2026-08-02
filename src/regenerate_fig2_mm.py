"""
Regenerate figures/figure2_mm.{pdf,png} -- Figure 2 of the paper
(Section 4.2.4, Markov-modulated mixed model):

  (a) honest Monte Carlo estimate of E[W_t] (N = 5,000 independent
      paths of the MM renewal sequence, seed 42, pointwise 95% band)
      with reference levels: the exact stationary mean E[W_inf], the
      exact fresh-start value E[W_0], the primary envelope bound
      C_GL^star and the intensity fallback C_GL^MM;
  (b) sensitivity to phi in [0.3, 0.9]: C_GL^star(phi), C_GL^MM(phi)
      and the exact E[W_0](phi).

All constants and curves are computed in closed form in src/model.py;
the Monte Carlo curve is a direct simulation (src/mc_simulation.py),
not a phase-type proxy.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from mc_simulation import mc_mm_E_W
from model import (COLOR_FALLBACK, COLOR_MC, COLOR_PH, COLOR_STAR,
                   COLOR_TRUE, apply_style, c_gl_mm, c_gl_star, ew0_mm,
                   ew_inf_mm)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, '..', 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

apply_style()

c_star = c_gl_star()
c_mm = c_gl_mm()
ew0 = ew0_mm()
ew_inf = ew_inf_mm()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# --- Panel (a): honest MC + reference levels ------------------------------
print("Running honest Monte Carlo of the MM model (N = 5,000, seed 42)...")
t_mm = np.arange(0.0, 25.0 + 1e-9, 0.25)
ew_mean, ew_lo, ew_hi = mc_mm_E_W(t_mm, N=5000, seed=42)
print(f"  grid max of the MC estimate = {ew_mean.max():.3f} "
      f"(exact E[W_0] = {ew0:.4f})")

ax = axes[0]
ax.plot(t_mm, ew_mean, color=COLOR_PH,
        label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N=5{,}000$)')
ax.fill_between(t_mm, ew_lo, ew_hi, alpha=0.2, color=COLOR_PH,
                label=r'pointwise $95\%$ CI')
ax.axhline(ew_inf, color=COLOR_TRUE, linestyle='--',
           label=rf'$\mathbb{{E}}[W_\infty] = {ew_inf:.2f}$')
ax.axhline(ew0, color=COLOR_MC, linestyle=':',
           label=rf'$\mathbb{{E}}[W_0] = {ew0:.3f}$ (exact)')
ax.axhline(c_star, color=COLOR_STAR, linewidth=2.0,
           label=rf'$C_{{\mathrm{{GL}}}}^{{\star}} = {c_star:.2f}$')
ax.axhline(c_mm, color=COLOR_FALLBACK, linewidth=2.0, linestyle='-.',
           label=rf'$C_{{\mathrm{{GL}}}}^{{\mathrm{{MM}}}} = {c_mm:.2f}$')
ax.set_xlabel(r'$t$')
ax.set_ylabel(r'$\mathbb{E}[W_t]$')
ax.set_title(r'(a) Dependent mixed: $\mathbb{E}[W_t]$ with reference levels')
ax.set_xlim(0, 25)
ax.set_ylim(0, 10)
ax.legend(loc='upper right', ncol=2)

# --- Panel (b): sensitivity to phi ----------------------------------------
print("Computing the phi-sensitivity of both bounds and of E[W_0]...")
phi_grid = np.linspace(0.3, 0.9, 7)
c_star_phi = np.array([c_gl_star(phi=phi) for phi in phi_grid])
c_mm_phi = np.array([c_gl_mm(phi=phi) for phi in phi_grid])
ew0_phi = np.array([ew0_mm(phi=phi) for phi in phi_grid])
ratio = c_star_phi / ew0_phi
print(f"  C*  : {c_star_phi[0]:.2f} -> {c_star_phi[-1]:.2f};   "
      f"C_MM: {c_mm_phi[0]:.2f} -> {c_mm_phi[-1]:.2f};   "
      f"EW0: {ew0_phi[0]:.2f} -> {ew0_phi[-1]:.2f};   "
      f"C*/EW0 in [{ratio.min():.2f}, {ratio.max():.2f}]")

ax = axes[1]
ax.plot(phi_grid, c_mm_phi, 's-', color=COLOR_FALLBACK,
        markerfacecolor='white',
        label=r'$C_{\mathrm{GL}}^{\mathrm{MM}}(\varphi)$')
ax.plot(phi_grid, c_star_phi, 'o-', color=COLOR_STAR,
        markerfacecolor='white',
        label=r'$C_{\mathrm{GL}}^{\star}(\varphi)$')
ax.plot(phi_grid, ew0_phi, '^:', color=COLOR_MC, markerfacecolor='white',
        label=r'$\mathbb{E}[W_0](\varphi)$ (exact)')
ax.set_xlabel(r'$\varphi$ (failure-clock rate)')
ax.set_ylabel(r'value')
ax.set_title(r'(b) Sensitivity to $\varphi$')
ax.set_ylim(0, 20)
ax.legend(loc='upper right')

plt.tight_layout()
for ext in ('pdf', 'png'):
    plt.savefig(os.path.join(FIG_DIR, f'figure2_mm.{ext}'))
print(f"Saved: {FIG_DIR}/figure2_mm.pdf, .png")
