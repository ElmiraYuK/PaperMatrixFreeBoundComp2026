"""
Cross-check every closed-form constant reported in the paper against
src/model.py, and cross-check the closed-form piecewise-exponential
moments against adaptive quadrature (scipy.integrate.quad).

Run:  python tests/verify_constants.py
"""

import math
import os
import sys

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'src'))
from model import (  # noqa: E402
    D, LAMBDA, P_ATOM, PHI, PI_J,
    c_gl_mm, c_gl_star, conditional_survival, envelope, ew0_mm, ew_inf_mm,
    fallback_survival, first_moment, iid_constants, regime_moments,
    second_moment, survival_value,
)

FAIL = 0


def check(name: str, got: float, want: float, tol: float = 5e-6) -> None:
    global FAIL
    ok = abs(got - want) <= tol
    print(f"  {name:<38s} got {got:.6f}   paper {want:.6f}   "
          f"{'ok' if ok else '*** MISMATCH ***'}")
    if not ok:
        FAIL += 1


print("== Markov-modulated model: regime moments and exact means ==")
m, v = regime_moments()
check("m_1", m[0], 1.273282)
check("m_2", m[1], 1.748979)
check("v_1", v[0], 2.376322)
check("v_2", v[1], 5.196927)
check("E[W_0]  (fresh start)", ew0_mm(), 1.558700)
check("E[W_inf] (stationary)", ew_inf_mm(), 1.305153)

print("== Primary route: sharp conditional envelopes ==")
f1 = conditional_survival(0)
f2 = conditional_survival(1)
g_star = envelope(f1, f2, "min")
phi_star = envelope(f1, f2, "max")
# central point: laws are ordered, so the envelopes coincide with the regimes
for x in np.linspace(0.0, 25.0, 401):
    assert abs(survival_value(g_star, x) - survival_value(f1, x)) < 1e-12
    assert abs(survival_value(phi_star, x) - survival_value(f2, x)) < 1e-12
check("L_{G*} = v_1 / m_1^2", second_moment(g_star) / first_moment(g_star) ** 2,
      1.465738)
check("C_GL^star", c_gl_star(), 4.604302)

print("== Fallback route: generalised intensity measure ==")
g_fb = fallback_survival()
check("m_G", first_moment(g_fb), 0.722651)
check("v_G", second_moment(g_fb), 0.963625)
check("L_G", second_moment(g_fb) / first_moment(g_fb) ** 2, 1.845230)
check("C_GL^MM", c_gl_mm(), 9.225631)
r = PHI + LAMBDA.max()
m_g_closed = (1.0 - P_ATOM[0] * math.exp(-r * D[0])
              - (1.0 - P_ATOM[0]) * P_ATOM[1] * math.exp(-r * D[1])) / r
check("m_G closed formula of Sec. 4.2.2", first_moment(g_fb), m_g_closed,
      tol=1e-12)

print("== Quadrature cross-check of the closed-form moments ==")
for name, segs in [("F_1", f1), ("F_2", f2), ("G_star", g_star),
                   ("Phi_star", phi_star), ("G_fallback", g_fb)]:
    m_quad, _ = quad(lambda x: survival_value(segs, x), 0, 200, limit=400)
    v_quad, _ = quad(lambda x: 2 * x * survival_value(segs, x), 0, 200,
                     limit=400)
    check(f"{name}: first moment vs quad", first_moment(segs), m_quad,
          tol=1e-7)
    check(f"{name}: second moment vs quad", second_moment(segs), v_quad,
          tol=1e-7)

print("== Envelope logic on an unordered pair (p2 = 0.85) ==")
f2u = conditional_survival(1, p_atom=np.array([0.4, 0.85]))
g_u = envelope(f1, f2u, "min")
phi_u = envelope(f1, f2u, "max")
for x in np.linspace(0.0, 40.0, 2001):
    lo = min(survival_value(f1, x), survival_value(f2u, x))
    hi = max(survival_value(f1, x), survival_value(f2u, x))
    assert abs(survival_value(g_u, x) - lo) < 1e-12, x
    assert abs(survival_value(phi_u, x) - hi) < 1e-12, x
print("  pointwise min/max reproduced exactly on a 2001-point grid   ok")

print("== i.i.d. model: Stage I and Stage II constants ==")
c = iid_constants()
check("E[xi]", c.E_xi, 2.50, tol=1e-12)
check("E[xi^2]", c.E_xi2, 7.00, tol=1e-12)
check("C_GL", c.C_GL, 4.20, tol=1e-12)
check("E[W_inf]", c.EW_inf, 1.40, tol=1e-12)
check("q = (1-p) e^{-lambda d}", c.q, 0.067668)
check("mu_Psi", c.mu_Psi, 3.00, tol=1e-12)
check("mu_chi_0", c.mu_chi0, 2.463711, tol=5e-6)
check("m_bar/(1-q)", c.m_bar / (1.0 - c.q), 2.681447, tol=5e-6)
check("M", c.M, 7.945158, tol=5e-6)
check("TV numerator (exact)", c.tv_numerator, 116.669275, tol=5e-5)
check("TV numerator (displayed)", c.tv_numerator_displayed, 116.7, tol=1e-12)
assert c.t_warm(0.10) == 1167, c.t_warm(0.10)
assert c.t_warm(0.05) == 2334, c.t_warm(0.05)
print("  t_warm(0.10) = 1167, t_warm(0.05) = 2334                    ok")

print("== Discussion-section ratios ==")
check("C*/EW0 (primary conservatism)", c_gl_star() / ew0_mm(), 2.95, tol=5e-3)
check("C_MM/EW0 (fallback conservatism)", c_gl_mm() / ew0_mm(), 5.92,
      tol=5e-3)
check("iid conservatism C_GL/EW0", c.C_GL / c.EW0, 1.68, tol=1e-12)

if FAIL:
    print(f"\n{FAIL} MISMATCH(ES) -- do not release.")
    sys.exit(1)
print("\nAll constants verified against the paper.")
