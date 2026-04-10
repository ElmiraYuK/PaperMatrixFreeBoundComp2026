"""
Generate figure3_ph_robust.{pdf,png} — 1x2 figure for §4.2.5:
  (a) PH convergence study: sup_t E[W_t] vs n (Erlang phases)
  (b) 1D atom-mass sensitivity: conservatism vs p_j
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
)

apply_style()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Data files live in ../data/ relative to this script
DATA_DIR = os.path.join(here, '..', 'data')

# --- Panel (a): PH convergence ---
print("Loading PH convergence data...")
df_ph = pd.read_csv(os.path.join(DATA_DIR, 'transient_ph_results.csv'))

ax = axes[0]
ax.semilogx(df_ph['n'], df_ph['sup_E_W_t'], 'o-', color=COLOR_PH,
            markerfacecolor='white',
            label=r'PH joint-gen: $\sup_t \mathbb{E}[W_t]$')
ax.semilogx(df_ph['n'], df_ph['E_W_inf'], 's--', color=COLOR_PH,
            alpha=0.5, markerfacecolor='white',
            label=r'PH joint-gen: $\mathbb{E}[W_\infty]$')
ax.axhline(1.56, color=COLOR_MC, linestyle=':',
           label=r'limit: $\sim 1.56$')
ax.axhline(9.23, color=COLOR_CGL, linewidth=2.0,
           label=r'$C_{\mathrm{GL}}^{\mathrm{MM}} = 9.23$')
ax.set_xlabel(r'Number of Erlang phases $n$')
ax.set_ylabel(r'Estimate')
ax.set_title(r'(a) PH convergence vs $C_{\mathrm{GL}}^{\mathrm{MM}}$')
ax.set_yscale('log')
ax.set_ylim(0.8, 20)
ax.legend(loc='center right')

# --- Panel (b): 1D atom-mass sensitivity ---
print("Loading atom-mass sensitivity data...")
df_p1 = pd.read_csv(os.path.join(DATA_DIR, 'sensitivity_p1.csv'))
df_p2 = pd.read_csv(os.path.join(DATA_DIR, 'sensitivity_p2.csv'))

ax = axes[1]
ax.plot(df_p1['p1'], df_p1['conservatism'], 'o-', color=COLOR_CGL,
        markerfacecolor='white',
        label=r'varying $p_1$ ($p_2 = 0.3$)')
ax.plot(df_p2['p2'], df_p2['conservatism'], 's-', color=COLOR_PH,
        markerfacecolor='white',
        label=r'varying $p_2$ ($p_1 = 0.4$)')
ax.set_xlabel(r'Atom mass $p_j$')
ax.set_ylabel(r'$C_{\mathrm{GL}}^{\mathrm{MM}} / \sup_t \mathbb{E}[W_t]$')
ax.set_title(r'(b) Conservatism vs atom masses')
ax.legend(loc='upper left')
ax.set_ylim(5.5, 6.5)

plt.tight_layout()
plt.savefig('figure3_ph_robust.pdf')
plt.savefig('figure3_ph_robust.png')
print("\nSaved: figure3_ph_robust.pdf, figure3_ph_robust.png (1x2)")
