"""
Transient analysis of the joint-generator PH benchmark, reproducing
Table 2 of the paper.

As stated in Section 4.2.5, pi_0 e^{t Q} is evaluated with
scipy.sparse.linalg.expm_multiply on the grid T = {0, 0.5, 1, ..., 50};
the stationary vector is obtained by a dense linear solve; the grid
maximum is reported (attained at t = 0 for every reported n).

Run:  python transient_ph.py
writes ../data/transient_ph_results.csv with columns
    n, dim, sup_E_W_t, argmax_t, E_W_inf
and prints the Monte Carlo reference row (N = 5,000 honest paths).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.sparse.linalg import expm_multiply

from joint_ph import (build_joint_generator, initial_distribution,
                      residual_vector, stationary_distribution)
from model import ew0_mm, ew_inf_mm

T_GRID = np.arange(0.0, 50.0 + 1e-9, 0.5)      # paper grid {0, 0.5, ..., 50}
N_VALUES = (5, 20, 50, 100)                     # rows of Table 2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'data')


def transient_E_W(Q, pi_0: np.ndarray, R: np.ndarray,
                  t_grid: np.ndarray = T_GRID) -> np.ndarray:
    """
    E[W_t] = pi_0 e^{t Q} R for t in an equally spaced grid, via the
    sparse matrix-exponential action  exp(t Q^T) pi_0^T.
    """
    t_grid = np.asarray(t_grid)
    step = np.diff(t_grid)
    assert np.allclose(step, step[0]), "expm_multiply needs an even grid"
    sols = expm_multiply(Q.T.tocsc(), pi_0,
                         start=float(t_grid[0]), stop=float(t_grid[-1]),
                         num=len(t_grid), endpoint=True)
    return sols @ R


def run_table2(n_values=N_VALUES, t_grid: np.ndarray = T_GRID,
               csv_path: str | None = None) -> pd.DataFrame:
    rows = []
    for n in n_values:
        Q = build_joint_generator(n)
        pi_0 = initial_distribution(n, mode='fresh_stationary')
        R = residual_vector(n)
        ew = transient_E_W(Q, pi_0, R, t_grid)
        pi_inf = stationary_distribution(Q)
        rows.append({
            'n': n,
            'dim': Q.shape[0],
            'sup_E_W_t': float(ew.max()),
            'argmax_t': float(t_grid[int(ew.argmax())]),
            'E_W_inf': float(pi_inf @ R),
        })
        print(f"  n = {n:>3}: dim = {Q.shape[0]:>4}, "
              f"grid max = {ew.max():.6f} at t = {t_grid[ew.argmax()]:.1f}, "
              f"E[W_inf] = {pi_inf @ R:.6f}")
    df = pd.DataFrame(rows)
    if csv_path is None:
        os.makedirs(DATA_DIR, exist_ok=True)
        csv_path = os.path.join(DATA_DIR, 'transient_ph_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"  written: {csv_path}")
    return df


if __name__ == '__main__':
    print("Table 2: PH joint-generator benchmark "
          f"(grid {{0, 0.5, ..., 50}}, {len(T_GRID)} points)")
    df = run_table2()
    print(f"\nExact fresh-start value  E[W_0]   = {ew0_mm():.6f}")
    print(f"Exact stationary value   E[W_inf] = {ew_inf_mm():.6f}")

    from mc_simulation import mc_mm_E_W          # local import: optional dep
    mean, lo, hi = mc_mm_E_W(T_GRID, N=5000, seed=42)
    k = int(mean.argmax())
    print(f"Monte Carlo (N = 5,000, seed 42): grid max of the estimate "
          f"= {mean[k]:.3f} +/- {mean[k] - lo[k]:.3f} at t = {T_GRID[k]:.1f}")
