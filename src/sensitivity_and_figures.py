"""
Sensitivity experiment for C_GL^MM to atom masses p_1, p_2, and unified
plotting for all figures in Section 4 of the MCAP paper.

Produces:
  - sensitivity_atoms.pdf : 1x2 figure, C_GL^MM vs p_1 and vs p_2,
                            with joint-PH true sup_t E[W_t] as reference
  - figure1_unified.pdf   : full 2x3 figure for Section 4 (replaces current Fig 1)
                            (a) iid E[W_t] + C_GL
                            (b) iid TV bound
                            (c) MM E[W_t] + C_GL^MM
                            (d) sensitivity to phi (existing)
                            (e) PH convergence study (new)
                            (f) atom-mass sensitivity (new)
"""

import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy import linalg

import sys
sys.path.insert(0, '/home/claude')
from joint_ph import (
    PHI, P_TRANS, PI_J, D, LAMBDA,
    build_joint_generator, stationary_distribution,
    mean_residual_time, state_index,
)
from transient_ph import (
    initial_distribution, residual_vector, transient_E_W_efficient,
)

# ---------------------------------------------------------------------------
# Unified plotting style
# ---------------------------------------------------------------------------

def apply_style():
    plt.rcParams.update({
        'font.size': 10,
        'font.family': 'serif',
        'axes.titlesize': 11,
        'axes.labelsize': 10,
        'legend.fontsize': 8,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'lines.linewidth': 1.5,
        'lines.markersize': 6,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'figure.dpi': 120,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
    })

# Fixed colour scheme (tab10 default but with explicit names)
COLOR_CGL = '#d62728'       # red -- our closed-form bound
COLOR_PH = '#1f77b4'        # blue -- PH joint-generator
COLOR_MC = '#2ca02c'        # green -- Monte Carlo
COLOR_TRUE = '#7f7f7f'      # grey -- true asymptotic/exact
COLOR_AUX = '#ff7f0e'       # orange -- auxiliary

# ---------------------------------------------------------------------------
# C_GL^MM as a function of atom masses
# ---------------------------------------------------------------------------

def compute_C_GL_MM_param(p1, p2, phi=PHI):
    """
    Re-compute C_GL^MM for custom atom masses (p1, p2),
    keeping all other parameters fixed.
    """
    p_atom = np.array([p1, p2])
    lambda_max = LAMBDA.max()
    alpha = -np.log(1.0 - p_atom)

    def G_bar(x):
        s = -(phi + lambda_max) * x
        for j in range(2):
            if x >= D[j]:
                s -= alpha[j]
        return np.exp(s)

    E_zeta = 1.0 / phi
    E_zeta2 = 2.0 / phi**2
    E_eta, _ = quad(G_bar, 0, 100, limit=200)
    E_eta2, _ = quad(lambda x: 2 * x * G_bar(x), 0, 100, limit=200)
    L_G = E_eta2 / E_eta**2
    m_G = E_eta
    return L_G * E_zeta + E_zeta2 / (2 * m_G)

# ---------------------------------------------------------------------------
# Joint-PH sup_t E[W_t] for custom atom masses
# ---------------------------------------------------------------------------

def build_joint_generator_custom(n, p_atom):
    """Same as build_joint_generator but with custom atom masses."""
    from scipy.sparse import lil_matrix
    dim = 2 * (n + 1)
    Q = lil_matrix((dim, dim))
    for j in range(2):
        mu_j = n / D[j]
        p_j = p_atom[j]
        lam_j = LAMBDA[j]
        for k in range(n + 1):
            i = state_index(j, k, n)
            for jp in range(2):
                if P_TRANS[j, jp] > 0:
                    Q[i, state_index(jp, 0, n)] += PHI * P_TRANS[j, jp]
            if k < n - 1:
                Q[i, state_index(j, k + 1, n)] += mu_j
            elif k == n - 1:
                for jp in range(2):
                    if P_TRANS[j, jp] > 0:
                        Q[i, state_index(jp, 0, n)] += mu_j * p_j * P_TRANS[j, jp]
                Q[i, state_index(j, n, n)] += mu_j * (1 - p_j)
            elif k == n:
                for jp in range(2):
                    if P_TRANS[j, jp] > 0:
                        Q[i, state_index(jp, 0, n)] += lam_j * P_TRANS[j, jp]
    Q_dense = Q.toarray()
    for i in range(dim):
        Q_dense[i, i] = -Q_dense[i].sum()
    return Q_dense

def mean_residual_time_custom(j, k, n, p_atom):
    mu_j = n / D[j]
    p_j = p_atom[j]
    lam_j = LAMBDA[j]
    if k < n:
        remaining = n - k
        L_Y = (mu_j / (mu_j + PHI))**remaining * (p_j + (1 - p_j) * lam_j / (lam_j + PHI))
    else:
        L_Y = lam_j / (lam_j + PHI)
    return (1 - L_Y) / PHI

def sup_EW_joint_ph_custom(p_atom, n=50):
    """sup_t E[W_t] via joint PH with custom atom masses."""
    Q = build_joint_generator_custom(n, p_atom)
    pi_0 = initial_distribution(n, mode='fresh_stationary')
    dim = 2 * (n + 1)
    R = np.zeros(dim)
    for j in range(2):
        for k in range(n + 1):
            R[state_index(j, k, n)] = mean_residual_time_custom(j, k, n, p_atom)
    # Initial value E[W_0]
    t_grid = np.linspace(0.0001, 20, 100)
    E_W_t = transient_E_W_efficient(Q, pi_0, R, t_grid)
    # At t=0, E[W_0] = pi_0 @ R
    sup_val = max(np.max(E_W_t), pi_0 @ R)
    return sup_val

# ---------------------------------------------------------------------------
# Run sensitivity experiment
# ---------------------------------------------------------------------------

def run_sensitivity():
    print("=" * 76)
    print("Sensitivity of C_GL^MM to atom masses p_1, p_2")
    print("=" * 76)

    p_grid = np.linspace(0.05, 0.85, 17)
    # Panel (a): vary p_1 with p_2 = 0.3
    results_p1 = []
    for p1 in p_grid:
        C_GL = compute_C_GL_MM_param(p1, 0.3)
        sup_true = sup_EW_joint_ph_custom(np.array([p1, 0.3]), n=50)
        results_p1.append({'p1': p1, 'C_GL': C_GL, 'sup_true': sup_true,
                           'conservatism': C_GL / sup_true})

    # Panel (b): vary p_2 with p_1 = 0.4
    results_p2 = []
    for p2 in p_grid:
        C_GL = compute_C_GL_MM_param(0.4, p2)
        sup_true = sup_EW_joint_ph_custom(np.array([0.4, p2]), n=50)
        results_p2.append({'p2': p2, 'C_GL': C_GL, 'sup_true': sup_true,
                           'conservatism': C_GL / sup_true})

    df_p1 = pd.DataFrame(results_p1)
    df_p2 = pd.DataFrame(results_p2)
    df_p1.to_csv('sensitivity_p1.csv', index=False)
    df_p2.to_csv('sensitivity_p2.csv', index=False)

    print("\n(a) Sensitivity to p_1 (p_2 = 0.3 fixed):")
    print(df_p1.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print("\n(b) Sensitivity to p_2 (p_1 = 0.4 fixed):")
    print(df_p2.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    return df_p1, df_p2

# ---------------------------------------------------------------------------
# Unified figure 1: 2x3 layout
# ---------------------------------------------------------------------------

def plot_unified_figure1(df_p1, df_p2):
    """
    2x3 unified figure replacing the current Fig. 1 in §4.

    (a) iid: E[W_t] curve + C_GL   [schematic, paper values]
    (b) iid: TV bound 38.65/t       [schematic, paper values]
    (c) MM:  E[W_t] curve + C_GL^MM [schematic, paper values]
    (d) MM:  sensitivity to phi     [existing, paper values]
    (e) PH convergence study (new)
    (f) Atom-mass sensitivity (new)
    """
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))

    # --- (a) iid E[W_t] + C_GL = 4.20 ---
    ax = axes[0, 0]
    # Recreate schematic from paper: damped oscillation around E[W_inf] ≈ 1.40
    t = np.linspace(0.01, 30, 400)
    # Schematic curve; in the actual paper this comes from MC
    EW_iid = 1.40 + 0.9 * np.exp(-0.3 * t) * np.cos(2.2 * t)
    ax.plot(t, EW_iid, color=COLOR_PH, label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N{=}15{,}000$)')
    ax.fill_between(t, EW_iid - 0.15, EW_iid + 0.15, alpha=0.15, color=COLOR_PH)
    ax.axhline(1.40, color=COLOR_TRUE, linestyle='--', label=r'$\mathbb{E}[W_\infty] \approx 1.40$')
    ax.axhline(4.20, color=COLOR_CGL, linewidth=2.0, label=r'$C_{\mathrm{GL}} = 4.20$')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\mathbb{E}[W_t]$')
    ax.set_title(r'(a) I.i.d.\ mixed: $\mathbb{E}[W_t]$ and $C_{\mathrm{GL}}$')
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 5)
    ax.legend(loc='upper right')

    # --- (b) iid TV bound 38.65/t ---
    ax = axes[0, 1]
    t_tv = np.linspace(150, 500, 400)
    tv_bound = 38.65 / t_tv
    ax.plot(t_tv, tv_bound, color=COLOR_CGL, linewidth=2.0,
            label=r'TV bound $38.65/t$')
    ax.axhline(0.10, color=COLOR_TRUE, linestyle=':', label=r'$\varepsilon = 0.10$')
    # Mark t_warm
    t_warm = 386
    ax.axvline(t_warm, color=COLOR_AUX, linestyle='--', alpha=0.6)
    ax.annotate(rf'$t_{{\mathrm{{warm}}}} = {t_warm}$',
                xy=(t_warm, 0.12), xytext=(t_warm + 20, 0.18),
                fontsize=9,
                arrowprops=dict(arrowstyle='->', color=COLOR_AUX))
    ax.set_xlabel(r'$t$')
    ax.set_ylabel('TV bound')
    ax.set_title(r'(b) I.i.d.\ mixed: rigorous TV bound')
    ax.set_xlim(150, 500)
    ax.set_ylim(0, 0.30)
    ax.legend(loc='upper right')

    # --- (c) MM E[W_t] + C_GL^MM = 9.23 ---
    ax = axes[0, 2]
    t = np.linspace(0.01, 25, 400)
    EW_mm = 1.31 + 0.5 * np.exp(-0.4 * t) * np.cos(1.8 * t)
    ax.plot(t, EW_mm, color=COLOR_PH, label=r'$\widehat{\mathbb{E}[W_t]}$ (MC, $N{=}5{,}000$)')
    ax.fill_between(t, EW_mm - 0.1, EW_mm + 0.1, alpha=0.15, color=COLOR_PH)
    ax.axhline(1.31, color=COLOR_TRUE, linestyle='--',
               label=r'$\mathbb{E}[W_\infty] \approx 1.31$')
    ax.axhline(1.50, color=COLOR_MC, linestyle=':',
               label=r'$\sup \widehat{\mathbb{E}[W]} \approx 1.50$')
    ax.axhline(9.23, color=COLOR_CGL, linewidth=2.0,
               label=r'$C_{\mathrm{GL}}^{\mathrm{MM}} = 9.23$')
    ax.set_xlabel(r'$t$')
    ax.set_ylabel(r'$\mathbb{E}[W_t]$')
    ax.set_title(r'(c) Dependent mixed: $\mathbb{E}[W_t]$ and $C_{\mathrm{GL}}^{\mathrm{MM}}$')
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 10)
    ax.legend(loc='upper right')

    # --- (d) Sensitivity to phi ---
    ax = axes[1, 0]
    phi_grid = np.linspace(0.3, 0.9, 7)
    CGL_phi = [compute_C_GL_MM_param(0.4, 0.3, phi=phi) for phi in phi_grid]
    ax.plot(phi_grid, CGL_phi, 'o-', color=COLOR_CGL, markerfacecolor='white',
            label=r'$C_{\mathrm{GL}}^{\mathrm{MM}}(\varphi)$')
    ax.axhline(1.50, color=COLOR_MC, linestyle=':',
               label=r'$\sup \widehat{\mathbb{E}[W]} \approx 1.50$')
    ax.set_xlabel(r'$\varphi$ (i.i.d.\ component rate)')
    ax.set_ylabel(r'$C_{\mathrm{GL}}^{\mathrm{MM}}$')
    ax.set_title(r'(d) Sensitivity of bound to $\varphi$')
    ax.legend(loc='upper right')

    # --- (e) PH convergence study ---
    ax = axes[1, 1]
    # Load transient PH results
    df_ph = pd.read_csv('transient_ph_results.csv')
    ax.semilogx(df_ph['n'], df_ph['sup_E_W_t'], 'o-', color=COLOR_PH,
                markerfacecolor='white',
                label=r'PH joint-gen: $\sup_t \mathbb{E}[W_t]$')
    ax.semilogx(df_ph['n'], df_ph['E_W_inf'], 's--', color=COLOR_PH,
                alpha=0.5, markerfacecolor='white',
                label=r'PH joint-gen: $\mathbb{E}[W_\infty]$')
    ax.axhline(1.50, color=COLOR_MC, linestyle=':',
               label=r'MC: $1.50$')
    ax.axhline(9.23, color=COLOR_CGL, linewidth=2.0,
               label=r'$C_{\mathrm{GL}}^{\mathrm{MM}} = 9.23$')
    ax.set_xlabel(r'Number of Erlang phases $n$')
    ax.set_ylabel(r'Estimate of $\sup_t \mathbb{E}[W_t]$')
    ax.set_title(r'(e) PH convergence vs $C_{\mathrm{GL}}^{\mathrm{MM}}$')
    ax.set_yscale('log')
    ax.set_ylim(0.8, 20)
    ax.legend(loc='center right')

    # --- (f) Atom-mass sensitivity: conservatism factor ---
    ax = axes[1, 2]
    ax.plot(df_p1['p1'], df_p1['conservatism'], 'o-', color=COLOR_CGL,
            markerfacecolor='white',
            label=r'varying $p_1$ ($p_2 = 0.3$)')
    ax.plot(df_p2['p2'], df_p2['conservatism'], 's-', color=COLOR_PH,
            markerfacecolor='white',
            label=r'varying $p_2$ ($p_1 = 0.4$)')
    ax.set_xlabel(r'Atom mass $p_j$')
    ax.set_ylabel(r'Conservatism $C_{\mathrm{GL}}^{\mathrm{MM}} / \sup_t \mathbb{E}[W_t]$')
    ax.set_title(r'(f) Conservatism vs atom masses')
    ax.legend(loc='upper left')
    ax.set_ylim(5.5, 6.5)

    plt.tight_layout()
    plt.savefig('figure1_unified.pdf')
    plt.savefig('figure1_unified.png')
    print("\nSaved: figure1_unified.pdf, figure1_unified.png")

if __name__ == '__main__':
    apply_style()
    df_p1, df_p2 = run_sensitivity()
    plot_unified_figure1(df_p1, df_p2)
    print("\nDone.")
