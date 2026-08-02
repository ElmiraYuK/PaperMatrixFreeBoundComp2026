"""
Honest Monte Carlo simulation of E[W_t] for both application models.

Both routines simulate the renewal sequence directly (no phase-type
proxy) and return the pointwise mean together with a pointwise
normal-approximation 95% confidence band, as described in
Section 4.2.5 of the paper.

i.i.d. model (Section 4.1):    xi ~ atom(d, p) + shifted Exp(lambda).
MM model   (Section 4.2):      J is a two-state Markov chain started
from its stationary law; given J_i = j,
    theta_i = d_j                w.p. p_j,
    theta_i = d_j + Exp(lambda_j) otherwise,
and xi_i = min(gamma_i, theta_i) with gamma_i ~ Exp(phi) independent.
"""

from __future__ import annotations

import numpy as np

from model import (D, D_IID, LAM_IID, LAMBDA, P_ATOM, P_IID, P_TRANS, PHI,
                   PI_J)


def sample_iid_xi(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Sample from F = atom(d, p) + shifted Exp(lambda)."""
    is_atom = rng.random(n_samples) < P_IID
    samples = np.empty(n_samples)
    samples[is_atom] = D_IID
    n_tail = int((~is_atom).sum())
    samples[~is_atom] = D_IID + rng.exponential(1.0 / LAM_IID, size=n_tail)
    return samples


def mc_iid_E_W(t_grid: np.ndarray, N: int = 15000, seed: int = 42):
    """
    Monte Carlo estimate of E[W_t] for the i.i.d. model with a
    pointwise 95% confidence band.  The sampling scheme (and hence,
    for seed 42, the exact output) is identical to the version used
    for the originally submitted Figure 1(a).
    """
    rng = np.random.default_rng(seed)
    t_grid = np.asarray(t_grid)
    T_max = t_grid[-1] + 50.0                     # safety margin
    mean_xi = D_IID + (1.0 - P_IID) / LAM_IID
    n_per_traj = int(2 * T_max / mean_xi) + 20

    W = np.zeros((N, len(t_grid)))
    for r in range(N):
        xi = sample_iid_xi(n_per_traj, rng)
        S = np.cumsum(xi)
        idx = np.searchsorted(S, t_grid, side='right')
        W[r] = S[idx] - t_grid

    w_mean = W.mean(axis=0)
    w_se = W.std(axis=0, ddof=1) / np.sqrt(N)
    return w_mean, w_mean - 1.96 * w_se, w_mean + 1.96 * w_se


def sample_mm_path(n_renewals: int, rng: np.random.Generator) -> np.ndarray:
    """One path of inter-renewal times xi_1, ..., xi_n of the MM model."""
    j = int(rng.random() >= PI_J[0])              # J_1 ~ pi_J
    xi = np.empty(n_renewals)
    for i in range(n_renewals):
        gamma = rng.exponential(1.0 / PHI)
        theta = D[j]
        if rng.random() >= P_ATOM[j]:
            theta += rng.exponential(1.0 / LAMBDA[j])
        xi[i] = min(gamma, theta)
        j = int(rng.random() >= P_TRANS[j, 0])    # J_{i+1} | J_i ~ P
    return xi


def mc_mm_E_W(t_grid: np.ndarray, N: int = 5000, seed: int = 42):
    """
    Honest Monte Carlo estimate of E[W_t] for the Markov-modulated
    model (N independent paths; pointwise normal 95% band), started
    fresh with J_1 ~ pi_J, as in the paper.
    """
    rng = np.random.default_rng(seed)
    t_grid = np.asarray(t_grid)
    T_max = t_grid[-1] + 40.0
    min_mean_cycle = float(min(D))                # conservative lower bound
    n_per_traj = int(2 * T_max / min_mean_cycle) + 40

    W = np.zeros((N, len(t_grid)))
    for r in range(N):
        xi = sample_mm_path(n_per_traj, rng)
        S = np.cumsum(xi)
        idx = np.searchsorted(S, t_grid, side='right')
        W[r] = S[idx] - t_grid

    w_mean = W.mean(axis=0)
    w_se = W.std(axis=0, ddof=1) / np.sqrt(N)
    return w_mean, w_mean - 1.96 * w_se, w_mean + 1.96 * w_se
