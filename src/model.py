"""
Single source of truth for the two application models of

    Kalimulina, E. Yu. (2026). A matrix-free comparison method for
    convergence-rate bounds in renewal processes with dependent
    inter-renewal times. Submitted to MCAP (minor revision).

All Stage-I constants (C_GL for the i.i.d. model, the primary
envelope bound C_GL^star and the intensity fallback C_GL^MM for the
Markov-modulated model), the exact fresh-start and stationary means,
and the Stage-II total-variation constants of the i.i.d. model are
computed here in closed form, from the model parameters only.  No
figure script hard-codes a numerical constant of the paper.

Survival functions are represented exactly as piecewise-exponential
segments  F_bar(x) = c * exp(-r x)  on [a, b), so all first and
second moments (four one-dimensional tail integrals per bound) are
evaluated in closed form; scipy.integrate.quad is used only as an
independent cross-check in tests/verify_constants.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Model parameters (Section 4 of the paper)
# ---------------------------------------------------------------------------

# --- Section 4.1: i.i.d. atom-plus-exponential model -----------------------
D_IID = 2.0        # deterministic delay d (atom location)
P_IID = 0.5        # atom mass p
LAM_IID = 1.0      # exponential tail rate lambda

# --- Section 4.2: Markov-modulated mixed model -----------------------------
PHI = 0.5                                  # i.i.d. failure-clock rate phi
P_TRANS = np.array([[0.7, 0.3],
                    [0.2, 0.8]])           # regime transition matrix P
PI_J = np.array([0.4, 0.6])                # stationary law of J
D = np.array([1.5, 3.0])                   # guaranteed periods d_j
P_ATOM = np.array([0.4, 0.3])              # atom masses p_j
LAMBDA = np.array([0.8, 0.3])              # tail rates lambda_j

# ---------------------------------------------------------------------------
# Piecewise-exponential survival functions
# ---------------------------------------------------------------------------
# A survival function is a list of segments (a, b, c, r) meaning
#     F_bar(x) = c * exp(-r x)   for x in [a, b),
# with the last segment having b = math.inf.  Segments are contiguous,
# a strictly increasing, and F_bar is non-increasing in all cases used
# here.  r = 0 (constant piece) is allowed.

Segment = tuple[float, float, float, float]


def survival_value(segs: list[Segment], x: float) -> float:
    """Evaluate the piecewise-exponential survival at x >= 0."""
    for (a, b, c, r) in segs:
        if a <= x < b:
            return c * math.exp(-r * x)
    return 0.0


def _int_exp(a: float, b: float, c: float, r: float) -> float:
    """Closed form of  int_a^b c e^{-r x} dx  (b may be inf)."""
    if r == 0.0:
        if math.isinf(b):
            raise ValueError("survival must decay: r = 0 on an infinite segment")
        return c * (b - a)
    upper = 0.0 if math.isinf(b) else math.exp(-r * b)
    return c * (math.exp(-r * a) - upper) / r


def _int_2x_exp(a: float, b: float, c: float, r: float) -> float:
    """Closed form of  int_a^b 2 x c e^{-r x} dx  (b may be inf)."""
    if r == 0.0:
        if math.isinf(b):
            raise ValueError("survival must decay: r = 0 on an infinite segment")
        return c * (b * b - a * a)

    def antider(x: float) -> float:      # int 2x e^{-rx} dx evaluated via tail form
        return 2.0 * math.exp(-r * x) * (x / r + 1.0 / r ** 2)

    upper = 0.0 if math.isinf(b) else antider(b)
    return c * (antider(a) - upper)


def first_moment(segs: list[Segment]) -> float:
    """m = int_0^inf F_bar(x) dx  (tail formula for the mean)."""
    return sum(_int_exp(*s) for s in segs)


def second_moment(segs: list[Segment]) -> float:
    """v = int_0^inf 2 x F_bar(x) dx  (tail formula for the second moment)."""
    return sum(_int_2x_exp(*s) for s in segs)


# ---------------------------------------------------------------------------
# Conditional inter-renewal laws of the MM model, and their envelopes
# ---------------------------------------------------------------------------

def conditional_survival(j: int,
                         p_atom: np.ndarray = P_ATOM,
                         phi: float = PHI,
                         d: np.ndarray = D,
                         lam: np.ndarray = LAMBDA) -> list[Segment]:
    """
    Survival of xi_i = min(gamma, theta) given J_i = j (0-based j):
        F_bar_j(x) = e^{-phi x}                                for x <  d_j,
        F_bar_j(x) = (1-p_j) e^{-phi x - lambda_j (x - d_j)}   for x >= d_j.
    """
    dj, pj, lj = float(d[j]), float(p_atom[j]), float(lam[j])
    return [
        (0.0, dj, 1.0, phi),
        (dj, math.inf, (1.0 - pj) * math.exp(lj * dj), phi + lj),
    ]


def _refine_breakpoints(f: list[Segment], g: list[Segment]) -> list[float]:
    pts = {0.0}
    for (a, b, _, _) in f + g:
        pts.add(a)
        if not math.isinf(b):
            pts.add(b)
    return sorted(pts)


def _segment_at(segs: list[Segment], x: float) -> Segment:
    for s in segs:
        if s[0] <= x < s[1]:
            return s
    raise ValueError(f"no segment covers x = {x}")


def envelope(f: list[Segment], g: list[Segment], which: str) -> list[Segment]:
    """
    Exact pointwise envelope (which = 'min' or 'max') of two
    piecewise-exponential survivals.  On each common interval both
    functions are single exponentials c e^{-r x}; they cross at most
    once, at x* = log(c1/c2) / (r1 - r2), so the envelope is again
    piecewise exponential.  Used for the sharp conditional envelopes
    Phi_bar^star = max_j F_bar_j and G_bar_star = min_j F_bar_j
    (Definition 2 of the paper).
    """
    assert which in ("min", "max")
    pts = _refine_breakpoints(f, g)
    out: list[Segment] = []
    for i, a in enumerate(pts):
        b = pts[i + 1] if i + 1 < len(pts) else math.inf
        (_, _, c1, r1) = _segment_at(f, a)
        (_, _, c2, r2) = _segment_at(g, a)
        cuts = [a, b]
        if r1 != r2 and c1 > 0 and c2 > 0:
            x_star = math.log(c1 / c2) / (r1 - r2)
            if a < x_star < b:
                cuts = [a, x_star, b]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            mid = lo + 1.0 if math.isinf(hi) else 0.5 * (lo + hi)
            v1 = c1 * math.exp(-r1 * mid)
            v2 = c2 * math.exp(-r2 * mid)
            take_first = (v1 <= v2) if which == "min" else (v1 >= v2)
            out.append((lo, hi, c1, r1) if take_first else (lo, hi, c2, r2))
    # merge adjacent segments with identical (c, r)
    merged: list[Segment] = []
    for s in out:
        if merged and merged[-1][2] == s[2] and merged[-1][3] == s[3] \
                and merged[-1][1] == s[0]:
            merged[-1] = (merged[-1][0], s[1], s[2], s[3])
        else:
            merged.append(s)
    return merged


def envelope_many(surv: list[list[Segment]], which: str) -> list[Segment]:
    """Pointwise envelope of several piecewise-exponential survivals."""
    acc = surv[0]
    for s in surv[1:]:
        acc = envelope(acc, s, which)
    return acc


# ---------------------------------------------------------------------------
# Stage-I bounds
# ---------------------------------------------------------------------------

def c_gl(m_phi: float, v_phi: float, m_g: float, v_g: float) -> float:
    """
    Generalised Lorden constant of the comparison pair (Phi, G):
        C_GL = L_G * E[zeta] + E[zeta^2] / (2 m_G),
    with zeta ~ Phi, L_G = v_G / m_G^2, m_G = E[eta], eta ~ G.
    """
    return (v_g / m_g ** 2) * m_phi + v_phi / (2.0 * m_g)


def c_gl_star(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
              phi: float = PHI) -> float:
    """
    Primary route: sharp conditional envelopes (Definition 2,
    Theorem 10, Proposition 11).  Exact closed form; pointwise
    envelopes are used automatically whenever the two conditional
    laws are not stochastically ordered.
    """
    p_atom = np.array([p1, p2])
    f1 = conditional_survival(0, p_atom=p_atom, phi=phi)
    f2 = conditional_survival(1, p_atom=p_atom, phi=phi)
    phi_star = envelope(f1, f2, "max")   # upper envelope  Phi_bar^star
    g_star = envelope(f1, f2, "min")     # lower envelope  G_bar_star
    return c_gl(first_moment(phi_star), second_moment(phi_star),
                first_moment(g_star), second_moment(g_star))


def fallback_survival(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
                      phi: float = PHI,
                      d: np.ndarray = D,
                      lam: np.ndarray = LAMBDA) -> list[Segment]:
    """
    Comparison law G of the generalised-intensity fallback route:
        G_bar(x) = e^{-(phi + lambda_max) x} * prod_{j : d_j <= x} (1 - p_j).
    """
    r = phi + float(lam.max())
    p_atom = [p1, p2]
    order = np.argsort(d)
    segs: list[Segment] = []
    a, c = 0.0, 1.0
    for j in order:
        dj = float(d[j])
        if dj > a:
            segs.append((a, dj, c, r))
            a = dj
        c *= (1.0 - p_atom[j])
    segs.append((a, math.inf, c, r))
    return segs


def c_gl_mm(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
            phi: float = PHI) -> float:
    """
    Fallback route: generalised intensity measure, dominating law
    Phi = Exp(phi) (since xi <= gamma pathwise).  Exact closed form.
    """
    g = fallback_survival(p1, p2, phi=phi)
    m_phi, v_phi = 1.0 / phi, 2.0 / phi ** 2
    return c_gl(m_phi, v_phi, first_moment(g), second_moment(g))


# ---------------------------------------------------------------------------
# Exact fresh-start and stationary means of the MM model
# ---------------------------------------------------------------------------

def regime_moments(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
                   phi: float = PHI) -> tuple[np.ndarray, np.ndarray]:
    """(m_j, v_j) = conditional first and second moments of xi given J = j."""
    p_atom = np.array([p1, p2])
    m = np.empty(2)
    v = np.empty(2)
    for j in range(2):
        segs = conditional_survival(j, p_atom=p_atom, phi=phi)
        m[j] = first_moment(segs)
        v[j] = second_moment(segs)
    return m, v


def ew0_mm(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
           phi: float = PHI) -> float:
    """Exact fresh-start value E[W_0] = sum_j pi_J(j) m_j."""
    m, _ = regime_moments(p1, p2, phi)
    return float(PI_J @ m)


def ew_inf_mm(p1: float = P_ATOM[0], p2: float = P_ATOM[1],
              phi: float = PHI) -> float:
    """Exact stationary mean E[W_inf] = E[xi^2] / (2 E[xi])."""
    m, v = regime_moments(p1, p2, phi)
    return float((PI_J @ v) / (2.0 * (PI_J @ m)))


# ---------------------------------------------------------------------------
# i.i.d. model: Stage-I constant and Stage-II total-variation constants
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IIDConstants:
    """All explicit constants of Sections 4.1 (Stage I and Stage II)."""
    E_xi: float
    E_xi2: float
    C_GL: float
    EW0: float
    EW_inf: float
    q: float
    mu_Psi: float
    m_bar: float
    mu_chi0: float
    M: float
    tv_numerator: float          # C_GL + M (1-q)/q + mu_Psi  (exact)
    tv_numerator_displayed: float  # rounded up to one decimal (rigorous)

    def t_warm(self, eps: float) -> int:
        """Warm-up horizon, rounded up to retain the guarantee."""
        return math.ceil(self.tv_numerator_displayed / eps)


def iid_constants(d: float = D_IID, p: float = P_IID,
                  lam: float = LAM_IID) -> IIDConstants:
    e_xi = d + (1.0 - p) / lam
    e_xi2 = d * d + 2.0 * (1.0 - p) * d / lam + 2.0 * (1.0 - p) / lam ** 2
    c = 1.5 * e_xi2 / e_xi                 # Proposition 11(3): (3/2) E xi^2 / E xi
    q = (1.0 - p) * math.exp(-lam * d)     # minorisation coefficient (26)
    mu_psi = d + 1.0 / lam
    m_bar = max(e_xi, 1.0 / lam)           # sup_u m_u = max{E xi, 1/lambda}
    mu_chi0 = (e_xi - q * mu_psi) / (1.0 - q)
    m_cap = mu_chi0 + m_bar / (1.0 - q) + e_xi2 / e_xi
    numer = c + m_cap * (1.0 - q) / q + mu_psi
    displayed = math.ceil(numer * 10.0) / 10.0
    return IIDConstants(
        E_xi=e_xi, E_xi2=e_xi2, C_GL=c,
        EW0=e_xi, EW_inf=e_xi2 / (2.0 * e_xi),
        q=q, mu_Psi=mu_psi, m_bar=m_bar, mu_chi0=mu_chi0, M=m_cap,
        tv_numerator=numer, tv_numerator_displayed=displayed,
    )


# ---------------------------------------------------------------------------
# Unified plotting style
# ---------------------------------------------------------------------------

def apply_style() -> None:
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


COLOR_STAR = '#d62728'      # red    -- primary envelope bound C_GL^star
COLOR_FALLBACK = '#ff7f0e'  # orange -- intensity fallback C_GL^MM
COLOR_PH = '#1f77b4'        # blue   -- PH joint-generator / MC curve
COLOR_MC = '#2ca02c'        # green  -- exact fresh-start reference
COLOR_TRUE = '#7f7f7f'      # grey   -- exact stationary reference
COLOR_AUX = '#9467bd'       # purple -- auxiliary annotations
