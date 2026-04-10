"""
Full joint-generator PH approximation for the Markov-modulated mixed model
of Section 4.2 of the MCAP paper.

This is the HONEST matrix-analytic competitor to C_GL^MM.

State space (per regime j in {1,2}):
  phases 0, 1, ..., n-1 : Erlang stages of the atom approximation
                          (each at rate mu_j = n / d_j)
  phase n               : "post-atom tail" --- exponential at rate lambda_j
  Plus: at any time, the i.i.d. zeta clock at rate phi can fire.

So per regime we have (n+1) phases. Joint state: (j, k), j in {1,2}, k in {0, ..., n}.
Total dim: 2*(n+1).

Transition rules:
  From (j, k) for k < n-1 (Erlang interior):
    - to (j, k+1) at rate mu_j  (Erlang advancement)
    - "renewal via zeta" at rate phi: J jumps according to P, age resets to phase 0
  From (j, n-1) (last Erlang phase):
    - "atom resolves":
        with prob p_j: renewal via theta-atom; J jumps according to P, age resets to 0
        with prob 1-p_j: enter tail, i.e. transition to (j, n) at rate mu_j (deterministic
                         in transition, randomized via thinning)
    - "renewal via zeta" at rate phi
  From (j, n) (post-atom tail):
    - "renewal via theta-tail" at rate lambda_j
    - "renewal via zeta" at rate phi

To handle the "with prob p_j vs 1-p_j" branching at phase n-1, we split the
transition out of (j, n-1) into two parallel deterministic moves:
  rate mu_j * p_j     -> renewal (back to (J', 0))
  rate mu_j * (1-p_j) -> (j, n)

Stationary distribution pi on the joint state space satisfies pi Q = 0, sum pi = 1.

Mean forward recurrence time at stationarity:
  E[W_inf] = sum_(j,k) pi(j,k) * R(j,k)
where R(j,k) is the mean residual time to next renewal from state (j,k).
For our PH model:
  - In Erlang phase k (k=0..n-1) of regime j with rate mu_j:
      mean time to finish remaining (n-k) Erlang stages = (n-k)/mu_j
      then with prob p_j: renewal immediately; with prob 1-p_j: enter tail (1/lambda_j additional)
  - In phase n of regime j: mean residual = 1/lambda_j
  But this is mean residual to next renewal of theta_i. The actual W_t is residual
  to next renewal of xi_i = min(zeta, theta), so we need:
      E[min(Exp(phi), Y)] = (1 - L_Y(phi)) / phi
  where Y is the residual theta time and L_Y is its Laplace transform.

Author: Elmira Kalimulina, with computational assistance from Claude.
"""

import numpy as np
import pandas as pd
import time
from scipy import linalg
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.linalg import spsolve

# Model parameters (same as ph_comparison.py)
PHI = 0.5
P_TRANS = np.array([[0.7, 0.3],
                    [0.2, 0.8]])
PI_J = np.array([0.4, 0.6])
D = np.array([1.5, 3.0])
P_ATOM = np.array([0.4, 0.3])
LAMBDA = np.array([0.8, 0.3])

C_GL_MM_PAPER = 9.23
SUP_EW_MC_PAPER = 1.50

# ---------------------------------------------------------------------------
# Joint generator construction
# ---------------------------------------------------------------------------

def state_index(j, k, n):
    """Map (j in {0,1}, k in {0,...,n}) to a flat index in 0..2*(n+1)-1."""
    return j * (n + 1) + k

def build_joint_generator(n):
    """
    Build the (2*(n+1)) x (2*(n+1)) generator Q for the joint (J, phase) CTMC
    under the Erlang-n PH approximation of the atom in theta_j.

    Indexing: state (j, k) -> index j*(n+1) + k.
      k = 0, 1, ..., n-1 : Erlang phases (rate mu_j = n / d_j)
      k = n              : post-atom exponential tail (rate lambda_j)
    """
    dim = 2 * (n + 1)
    Q = lil_matrix((dim, dim))

    for j in range(2):
        mu_j = n / D[j]
        p_j = P_ATOM[j]
        lam_j = LAMBDA[j]

        for k in range(n + 1):
            i = state_index(j, k, n)

            # Renewal via zeta (rate phi): J -> J' according to P, new age = phase 0
            for jp in range(2):
                if P_TRANS[j, jp] > 0:
                    Q[i, state_index(jp, 0, n)] += PHI * P_TRANS[j, jp]

            if k < n - 1:
                # Erlang advancement: (j,k) -> (j,k+1) at rate mu_j
                Q[i, state_index(j, k + 1, n)] += mu_j

            elif k == n - 1:
                # Last Erlang phase: with prob p_j, atom fires -> renewal
                #                    with prob 1-p_j, enter tail (j, n)
                # Total rate out via Erlang completion is mu_j; split by p_j vs 1-p_j
                # Renewal branch (prob p_j): (j,n-1) -> (J', 0) at rate mu_j * p_j
                for jp in range(2):
                    if P_TRANS[j, jp] > 0:
                        Q[i, state_index(jp, 0, n)] += mu_j * p_j * P_TRANS[j, jp]
                # Tail branch (prob 1-p_j): (j,n-1) -> (j,n) at rate mu_j * (1-p_j)
                Q[i, state_index(j, n, n)] += mu_j * (1 - p_j)

            elif k == n:
                # Post-atom tail: renewal via theta-tail at rate lambda_j
                for jp in range(2):
                    if P_TRANS[j, jp] > 0:
                        Q[i, state_index(jp, 0, n)] += lam_j * P_TRANS[j, jp]

    # Set diagonal: Q[i,i] = -sum of off-diagonal entries in row i
    Q = Q.tocsr()
    Q_dense = Q.toarray()
    for i in range(dim):
        Q_dense[i, i] = -Q_dense[i].sum()
    return Q_dense

def stationary_distribution(Q):
    """
    Solve pi Q = 0 with sum pi = 1.
    Uses the standard trick: replace one column of Q^T with ones and solve.
    """
    dim = Q.shape[0]
    A = Q.T.copy()
    A[-1, :] = 1.0  # replace last equation with normalisation
    b = np.zeros(dim)
    b[-1] = 1.0
    pi = linalg.solve(A, b)
    return pi

def mean_residual_time(j, k, n):
    """
    Mean residual time to next renewal of xi from state (j, k) under PH approx.

    From state (j, k):
      remaining Erlang stages: (n - k) if k < n, else 0
      mean time of remaining Erlang: (n - k) / mu_j
      after Erlang finishes:
        with prob p_j: instant renewal
        with prob (1-p_j): enter tail, mean Exp(lambda_j) time = 1/lambda_j
      from tail (k = n): mean = 1/lambda_j

    But we want xi-residual = residual time to min(zeta, theta) renewal.
    By memorylessness of zeta, given current state,
       residual_xi = min(Exp(phi), residual_theta_from_state).
    Mean of min: E[min(Exp(phi), Y)] = (1 - L_Y(phi)) / phi
    where L_Y(s) = E[exp(-sY)] is the Laplace transform of Y.

    For Y = sum of (n-k) Exp(mu_j) + Bernoulli(1-p_j) * Exp(lambda_j):
      L_Y(s) = (mu_j / (mu_j + s))^(n-k) * (p_j + (1-p_j) * lambda_j / (lambda_j + s))
    For Y = Exp(lambda_j) (when k = n):
      L_Y(s) = lambda_j / (lambda_j + s)
    """
    mu_j = n / D[j]
    p_j = P_ATOM[j]
    lam_j = LAMBDA[j]

    if k < n:
        remaining = n - k
        L_Y = (mu_j / (mu_j + PHI))**remaining * (p_j + (1 - p_j) * lam_j / (lam_j + PHI))
    else:  # k == n
        L_Y = lam_j / (lam_j + PHI)

    return (1 - L_Y) / PHI

def mean_forward_recurrence(pi, n):
    """E[W_inf] = sum over states pi(j,k) * mean_residual_time(j,k)."""
    total = 0.0
    for j in range(2):
        for k in range(n + 1):
            i = state_index(j, k, n)
            total += pi[i] * mean_residual_time(j, k, n)
    return total

# ---------------------------------------------------------------------------
# Main experiment: full joint-generator PH for various n
# ---------------------------------------------------------------------------

def run_joint_ph_experiment():
    print("=" * 76)
    print("Full joint-generator PH approximation for the MM mixed model")
    print("=" * 76)
    print()
    print(f"{'n':>5}  {'dim':>6}  {'E[W_inf]_PH':>14}  {'build (ms)':>12}  {'solve (ms)':>12}  {'total (ms)':>12}")
    print("-" * 76)

    n_values = [2, 5, 10, 20, 50, 100, 200]
    rows = []
    for n in n_values:
        t0 = time.perf_counter()
        Q = build_joint_generator(n)
        t_build = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        pi = stationary_distribution(Q)
        t_solve = (time.perf_counter() - t0) * 1000

        E_W = mean_forward_recurrence(pi, n)
        t_total = t_build + t_solve

        rows.append({
            'n': n,
            'dim': 2 * (n + 1),
            'E_W_inf_PH': E_W,
            'time_build_ms': t_build,
            'time_solve_ms': t_solve,
            'time_total_ms': t_total,
        })
        print(f"{n:>5}  {2*(n+1):>6}  {E_W:>14.6f}  {t_build:>12.3f}  {t_solve:>12.3f}  {t_total:>12.3f}")

    df = pd.DataFrame(rows)
    df.to_csv('joint_ph_results.csv', index=False)
    print()
    print(f"MC reference (paper):  sup_t E[W_t] ≈ {SUP_EW_MC_PAPER}")
    print(f"Closed-form C_GL^MM:                  9.2256")
    return df

if __name__ == '__main__':
    df = run_joint_ph_experiment()
