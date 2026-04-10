"""
Transient analysis for the joint-generator PH approximation.

We compute sup_t E[W_t] via matrix exponential, for fair comparison with
the Monte Carlo value sup_t E[W_t] ≈ 1.50 from the paper, and with
the closed-form upper bound C_GL^MM = 9.23.

Initial condition: J_0 ~ pi_J (stationary distribution of J), age = 0.
This corresponds to a "fresh start" at a renewal epoch, with environment
drawn from its stationary distribution.
"""

import numpy as np
import pandas as pd
import time
from scipy import linalg
from scipy.linalg import expm
import matplotlib.pyplot as plt

# Reuse parameters and functions from joint_ph.py
import sys
sys.path.insert(0, '/home/claude')
from joint_ph import (
    PHI, P_TRANS, PI_J, D, P_ATOM, LAMBDA,
    C_GL_MM_PAPER, SUP_EW_MC_PAPER,
    build_joint_generator, stationary_distribution,
    mean_residual_time, mean_forward_recurrence,
    state_index,
)

def initial_distribution(n, mode='fresh_stationary'):
    """
    Initial distribution on the joint state space.
    'fresh_stationary': J ~ pi_J, age (phase) = 0.
    """
    dim = 2 * (n + 1)
    pi_0 = np.zeros(dim)
    if mode == 'fresh_stationary':
        for j in range(2):
            pi_0[state_index(j, 0, n)] = PI_J[j]
    elif mode == 'fresh_state1':
        pi_0[state_index(0, 0, n)] = 1.0
    elif mode == 'fresh_state2':
        pi_0[state_index(1, 0, n)] = 1.0
    return pi_0

def residual_vector(n):
    """Vector R such that E[W_t] = pi_t @ R."""
    dim = 2 * (n + 1)
    R = np.zeros(dim)
    for j in range(2):
        for k in range(n + 1):
            R[state_index(j, k, n)] = mean_residual_time(j, k, n)
    return R

def transient_E_W(Q, pi_0, R, t_grid):
    """
    Compute E[W_t] for t in t_grid via pi_t = pi_0 @ expm(t * Q).
    Returns array of E[W_t] values, one per t.
    """
    E_W_values = np.zeros(len(t_grid))
    for i, t in enumerate(t_grid):
        pi_t = pi_0 @ expm(t * Q)
        E_W_values[i] = pi_t @ R
    return E_W_values

def transient_E_W_efficient(Q, pi_0, R, t_grid):
    """
    More efficient version: diagonalise Q once, then evaluate
    pi_t = pi_0 @ V @ diag(exp(t * lambda)) @ V_inv
    for each t. Avoids recomputing expm.
    """
    # Eigendecomposition of Q
    eigvals, V = linalg.eig(Q.T)  # left eigenvectors via Q^T
    V_inv = linalg.inv(V)
    # pi_t = pi_0 @ exp(tQ) = sum_k <pi_0, v_k_left> * v_k_right * exp(t * lambda_k)
    # Use the simpler form: diagonalize Q, pi_t = (pi_0 @ V) @ diag(exp(t lambda)) @ V_inv
    eigvals_Q, V_right = linalg.eig(Q)
    V_right_inv = linalg.inv(V_right)
    # pi_t = pi_0 @ V_right @ diag(exp(t lambda)) @ V_right_inv
    coeffs = pi_0 @ V_right  # (dim,) complex
    proj_R = V_right_inv @ R  # (dim,) complex

    E_W_values = np.zeros(len(t_grid))
    for i, t in enumerate(t_grid):
        diag_exp = np.exp(t * eigvals_Q)
        E_W_values[i] = np.real(np.sum(coeffs * diag_exp * proj_R))
    return E_W_values

def run_transient_experiment(n_values=[5, 10, 20, 50, 100], t_max=30, n_points=300):
    print("=" * 76)
    print("Transient analysis: sup_t E[W_t] for joint-generator PH")
    print("=" * 76)
    print()
    print(f"Initial condition: J_0 ~ pi_J = {PI_J}, age = 0")
    print(f"Time grid: [0, {t_max}], {n_points} points")
    print()
    print(f"{'n':>5}  {'dim':>6}  {'E[W_∞]':>10}  {'sup_t E[W_t]':>14}  {'argmax t':>10}  {'time (ms)':>12}")
    print("-" * 76)

    t_grid = np.linspace(0.001, t_max, n_points)
    rows = []
    transients = {}

    for n in n_values:
        Q = build_joint_generator(n)
        pi_0 = initial_distribution(n, mode='fresh_stationary')
        R = residual_vector(n)

        # Asymptotic (for reference)
        pi_inf = stationary_distribution(Q)
        E_W_inf = pi_inf @ R

        # Transient via efficient eigendecomposition
        t0 = time.perf_counter()
        E_W_t = transient_E_W_efficient(Q, pi_0, R, t_grid)
        t_elapsed = (time.perf_counter() - t0) * 1000

        sup_E_W = np.max(E_W_t)
        argmax_t = t_grid[np.argmax(E_W_t)]

        rows.append({
            'n': n,
            'dim': 2 * (n + 1),
            'E_W_inf': E_W_inf,
            'sup_E_W_t': sup_E_W,
            'argmax_t': argmax_t,
            'time_ms': t_elapsed,
        })
        transients[n] = (t_grid, E_W_t)
        print(f"{n:>5}  {2*(n+1):>6}  {E_W_inf:>10.5f}  {sup_E_W:>14.5f}  {argmax_t:>10.3f}  {t_elapsed:>12.3f}")

    df = pd.DataFrame(rows)
    df.to_csv('transient_ph_results.csv', index=False)
    print()
    print(f"MC reference (paper):       sup_t E[W_t] ≈ {SUP_EW_MC_PAPER}")
    print(f"Closed-form upper bound:    C_GL^MM      = 9.2256")
    print()

    return df, transients

def make_transient_plots(df, transients):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: E[W_t] curves for several n
    ax = axes[0]
    for n, (t_grid, E_W_t) in sorted(transients.items()):
        ax.plot(t_grid, E_W_t, label=f'PH, n={n}', linewidth=1.5)
    ax.axhline(SUP_EW_MC_PAPER, color='black', linestyle=':',
               label=f'MC sup (paper) = {SUP_EW_MC_PAPER}')
    ax.set_xlabel('$t$')
    ax.set_ylabel(r'$\mathbb{E}[W_t]$ under PH approx')
    ax.set_title('(a) Transient $\\mathbb{E}[W_t]$ from $J_0 \\sim \\pi_J$, age $= 0$')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)

    # Plot 2: convergence of sup_t E[W_t] as n grows
    ax = axes[1]
    ax.semilogx(df['n'], df['sup_E_W_t'], 'o-', label='PH joint-generator $\\sup_t E[W_t]$')
    ax.semilogx(df['n'], df['E_W_inf'], 's--', label='PH joint-generator $E[W_\\infty]$', alpha=0.6)
    ax.axhline(SUP_EW_MC_PAPER, color='black', linestyle=':',
               label=f'MC sup (paper) = {SUP_EW_MC_PAPER}')
    ax.axhline(9.2256, color='red', linestyle='-',
               label='$C_{GL}^{MM}$ closed form $= 9.23$')
    ax.set_xlabel('Number of Erlang phases $n$')
    ax.set_ylabel('Estimate')
    ax.set_title('(b) Convergence as $n \\to \\infty$')
    ax.legend(fontsize=8, loc='center right')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    plt.savefig('transient_ph_plots.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('transient_ph_plots.png', dpi=150, bbox_inches='tight')
    print("Saved plots: transient_ph_plots.pdf, transient_ph_plots.png")

if __name__ == '__main__':
    df, transients = run_transient_experiment()
    make_transient_plots(df, transients)
