"""
Scaling experiment of Section 4.2.6 (Table 3 of the paper): the
interpolated m-regime family

    d_j      = 1.5 + 1.5 (j-1)/(m-1),
    lambda_j = 0.8 - 0.5 (j-1)/(m-1),
    p_j      = 0.4 - 0.1 (j-1)/(m-1),        j = 1, ..., m,
    P_m      = I/2 + (1/(2m)) 1 1^T,          phi = 0.5,

with the uniform fresh initial law (the stationary law of P_m).

The closed-form column evaluates C_GL^star by the generic
implementation described in the paper: the four moment integrals are
computed by adaptive quadrature, and each integrand evaluation scans
all m regimes to form the pointwise envelopes -- O(m) work per
quadrature node.  The result is cross-checked against the exact
piecewise-exponential envelope of the two endpoint regimes (the family
is stochastically ordered, so the envelopes coincide with j = 1 and
j = m).

The PH column builds the joint generator of dimension m(n+1) as a
dense array subsequently converted to sparse format (as stated in the
paper; this is what produces the quadratic memory footprint quoted for
m = 1000), and reports the grid maximum of E[W_t] on {0, 0.5, ..., 50}.

Run:  python scaling_table.py         (writes ../data/scaling_results.csv)
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.sparse import csr_matrix

from joint_ph import (build_joint_generator, initial_distribution,
                      residual_vector)
from model import c_gl, conditional_survival, envelope_many, first_moment, \
    second_moment
from transient_ph import T_GRID, transient_E_W

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, '..', 'data')

M_VALUES = (2, 5, 10, 20, 50, 100)
N_ERLANG = 20
PHI_M = 0.5


def family(m: int):
    j = np.arange(m, dtype=float)
    frac = j / (m - 1) if m > 1 else j
    d = 1.5 + 1.5 * frac
    lam = 0.8 - 0.5 * frac
    p = 0.4 - 0.1 * frac
    p_trans = 0.5 * np.eye(m) + np.full((m, m), 1.0 / (2.0 * m))
    return d, lam, p, p_trans


def survival_j(x: float, d, lam, p, j: int) -> float:
    """Conditional survival of xi given regime j (scalar evaluation)."""
    if x < d[j]:
        return np.exp(-PHI_M * x)
    return (1.0 - p[j]) * np.exp(-PHI_M * x - lam[j] * (x - d[j]))


def c_gl_star_generic(m: int) -> float:
    """Generic quadrature evaluation with an O(m) scan per node."""
    d, lam, p, _ = family(m)
    idx = range(m)

    def upper(x: float) -> float:
        return max(survival_j(x, d, lam, p, j) for j in idx)

    def lower(x: float) -> float:
        return min(survival_j(x, d, lam, p, j) for j in idx)

    pts = list(d)  # integrand kinks at the guaranteed periods
    m_phi, _ = quad(upper, 0, 200, limit=400, points=pts)
    v_phi, _ = quad(lambda x: 2 * x * upper(x), 0, 200, limit=400, points=pts)
    m_g, _ = quad(lower, 0, 200, limit=400, points=pts)
    v_g, _ = quad(lambda x: 2 * x * lower(x), 0, 200, limit=400, points=pts)
    return c_gl(m_phi, v_phi, m_g, v_g)


def c_gl_star_endpoints(m: int) -> float:
    """Exact closed form via the piecewise-exponential endpoint envelopes."""
    d, lam, p, _ = family(m)
    surv = [conditional_survival(j, p_atom=p, phi=PHI_M, d=d, lam=lam)
            for j in (0, m - 1)]
    phi_star = envelope_many(surv, "max")
    g_star = envelope_many(surv, "min")
    return c_gl(first_moment(phi_star), second_moment(phi_star),
                first_moment(g_star), second_moment(g_star))


def ph_grid_max(m: int, n: int = N_ERLANG) -> tuple[float, float, int]:
    """Grid maximum of E[W_t] for the m-regime family; returns
    (grid_max, wall_time_seconds, dimension)."""
    d, lam, p, p_trans = family(m)
    t0 = time.perf_counter()
    Q_sparse = build_joint_generator(n, p_atom=p, phi=PHI_M, d=d, lam=lam,
                                     p_trans=p_trans)
    # Reported implementation: dense array, subsequently converted to sparse.
    Q = csr_matrix(Q_sparse.toarray())
    pi_0 = initial_distribution(n, mode='fresh_uniform', m_reg=m)
    R = residual_vector(n, p_atom=p, phi=PHI_M, d=d, lam=lam, m_reg=m)
    ew = transient_E_W(Q, pi_0, R, T_GRID)
    elapsed = time.perf_counter() - t0
    return float(ew.max()), elapsed, Q.shape[0]


def run_scaling(m_values=M_VALUES) -> pd.DataFrame:
    rows = []
    for m in m_values:
        t0 = time.perf_counter()
        c_star = c_gl_star_generic(m)
        t_closed = time.perf_counter() - t0
        c_check = c_gl_star_endpoints(m)
        assert abs(c_star - c_check) < 1e-6, (m, c_star, c_check)
        gmax, t_ph, dim = ph_grid_max(m)
        rows.append({'m': m, 'C_GL_star': c_star,
                     'closed_form_time_s': t_closed,
                     'PH_dim': dim, 'PH_grid_max': gmax,
                     'PH_time_s': t_ph})
        print(f"  m = {m:>4}: C* = {c_star:.4f} ({t_closed*1e3:6.1f} ms)   "
              f"PH dim = {dim:>5}, grid max = {gmax:.6f} ({t_ph:6.2f} s)")
    df = pd.DataFrame(rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    out = os.path.join(DATA_DIR, 'scaling_results.csv')
    df.to_csv(out, index=False)
    print(f"  written: {out}")
    ratio = df['C_GL_star'] / df['PH_grid_max']
    print(f"  PH grid max range: [{df['PH_grid_max'].min():.3f}, "
          f"{df['PH_grid_max'].max():.3f}]   "
          f"C*/max range: [{ratio.min():.2f}, {ratio.max():.2f}]")
    return df


if __name__ == '__main__':
    print(f"Table 3: scaling of the interpolated m-regime family "
          f"(phi = {PHI_M}, n = {N_ERLANG}, uniform fresh start)")
    run_scaling()
