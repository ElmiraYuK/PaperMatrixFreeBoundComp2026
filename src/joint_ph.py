"""
Joint (J, phase) phase-type benchmark for the Markov-modulated mixed
model of Section 4.2 -- the matrix-analytic competitor to the
matrix-free bounds C_GL^star and C_GL^MM.

PH approximation of the conditional law (Section 4.2.5 of the paper):
for regime j, the delay d_j is replaced by Erlang(n, n/d_j); the
competing Exp(phi) failure clock is retained; after the Erlang phases
the process branches to immediate maintenance with probability p_j or
to an Exp(lambda_j) tail with probability 1 - p_j.  Joint states
(j, k), j in {1, 2}, k in {0, ..., n}; dimension 2(n + 1); k < n are
Erlang phases, k = n is the exponential tail.  At each renewal the
phase resets to 0 and J moves according to P.

As stated in the paper, the implementation omits state-preserving
renewals from the off-diagonal generator entries (a renewal from
(j, 0) back to (j, 0) is invisible to the CTMC), obtains the
stationary vector by a dense linear solve, and checks Q 1 = 0 and
pi Q = 0 numerically.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.sparse import csr_matrix, lil_matrix

from model import D, LAMBDA, P_ATOM, P_TRANS, PHI, PI_J  # noqa: F401


def state_index(j: int, k: int, n: int) -> int:
    """Map (j in {0,1}, k in {0,...,n}) to a flat index in 0..2(n+1)-1."""
    return j * (n + 1) + k


def build_joint_generator(n: int,
                          p_atom: np.ndarray = P_ATOM,
                          phi: float = PHI,
                          d: np.ndarray = D,
                          lam: np.ndarray = LAMBDA,
                          p_trans: np.ndarray = P_TRANS,
                          sparse: bool = True):
    """
    Build the 2(n+1) x 2(n+1) generator Q of the joint (J, phase) CTMC.

    State-preserving renewals (target state equal to the source state,
    which occurs only for the phi-renewal (j,0) -> (j,0)) are omitted
    from the off-diagonal entries; the diagonal is then minus the
    off-diagonal row sum, so Q 1 = 0 holds exactly.
    """
    m_reg = p_trans.shape[0]
    dim = m_reg * (n + 1)
    Q = lil_matrix((dim, dim))

    for j in range(m_reg):
        mu_j = n / float(d[j])
        p_j = float(p_atom[j])
        lam_j = float(lam[j])

        for k in range(n + 1):
            i = state_index(j, k, n)

            # Renewal via the failure clock (rate phi): J -> J' by P, phase 0.
            for jp in range(m_reg):
                tgt = state_index(jp, 0, n)
                if p_trans[j, jp] > 0 and tgt != i:      # omit self-loop
                    Q[i, tgt] += phi * p_trans[j, jp]

            if k < n - 1:
                Q[i, state_index(j, k + 1, n)] += mu_j
            elif k == n - 1:
                # Erlang completion: renewal w.p. p_j, tail w.p. 1 - p_j.
                for jp in range(m_reg):
                    tgt = state_index(jp, 0, n)
                    if p_trans[j, jp] > 0 and tgt != i:
                        Q[i, tgt] += mu_j * p_j * p_trans[j, jp]
                Q[i, state_index(j, n, n)] += mu_j * (1.0 - p_j)
            else:  # k == n, post-atom exponential tail
                for jp in range(m_reg):
                    tgt = state_index(jp, 0, n)
                    if p_trans[j, jp] > 0 and tgt != i:
                        Q[i, tgt] += lam_j * p_trans[j, jp]

    Q = Q.tocsr()
    diag = -np.asarray(Q.sum(axis=1)).ravel()
    Q = Q + csr_matrix((diag, (np.arange(dim), np.arange(dim))),
                       shape=(dim, dim))
    row_sums = np.asarray(Q.sum(axis=1)).ravel()
    assert np.max(np.abs(row_sums)) < 1e-12, "generator rows must sum to 0"
    return Q if sparse else Q.toarray()


def stationary_distribution(Q) -> np.ndarray:
    """Solve pi Q = 0, sum pi = 1, by a dense linear solve."""
    Qd = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)
    dim = Qd.shape[0]
    A = Qd.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(dim)
    b[-1] = 1.0
    pi = linalg.solve(A, b)
    resid = np.max(np.abs(pi @ Qd))
    assert resid < 1e-10, f"pi Q = 0 violated: residual {resid:.2e}"
    assert np.all(pi > -1e-12)
    return pi


def mean_residual_time(j: int, k: int, n: int,
                       p_atom: np.ndarray = P_ATOM,
                       phi: float = PHI,
                       d: np.ndarray = D,
                       lam: np.ndarray = LAMBDA) -> float:
    """
    Mean residual time to the next xi-renewal from state (j, k):
        E[min(Exp(phi), Y)] = (1 - L_Y(phi)) / phi,
    where Y is the residual maintenance time from (j, k) and L_Y its
    Laplace transform (closed form, Section 4.2.5).
    """
    mu_j = n / float(d[j])
    p_j = float(p_atom[j])
    lam_j = float(lam[j])
    if k < n:
        remaining = n - k
        l_y = (mu_j / (mu_j + phi)) ** remaining \
            * (p_j + (1.0 - p_j) * lam_j / (lam_j + phi))
    else:
        l_y = lam_j / (lam_j + phi)
    return (1.0 - l_y) / phi


def residual_vector(n: int,
                    p_atom: np.ndarray = P_ATOM,
                    phi: float = PHI,
                    d: np.ndarray = D,
                    lam: np.ndarray = LAMBDA,
                    m_reg: int = 2) -> np.ndarray:
    """Vector R with E[W_t] = pi_t @ R."""
    R = np.zeros(m_reg * (n + 1))
    for j in range(m_reg):
        for k in range(n + 1):
            R[state_index(j, k, n)] = mean_residual_time(
                j, k, n, p_atom=p_atom, phi=phi, d=d, lam=lam)
    return R


def initial_distribution(n: int, mode: str = 'fresh_stationary',
                         pi_j: np.ndarray = PI_J,
                         m_reg: int = 2) -> np.ndarray:
    """
    Initial law on the joint state space.
    'fresh_stationary': J ~ pi_j, phase = 0 (fresh start at a renewal).
    'fresh_uniform':    J ~ uniform, phase = 0 (used in Table 3).
    """
    pi_0 = np.zeros(m_reg * (n + 1))
    if mode == 'fresh_stationary':
        w = pi_j
    elif mode == 'fresh_uniform':
        w = np.full(m_reg, 1.0 / m_reg)
    else:
        raise ValueError(mode)
    for j in range(m_reg):
        pi_0[state_index(j, 0, n)] = w[j]
    return pi_0
