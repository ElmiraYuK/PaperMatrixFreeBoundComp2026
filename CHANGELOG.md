# Changelog

## v2.0.0 (2026-08-02) — revised manuscript

Accompanies the revised version of the paper (minor revision at MCAP).
All reported constants, table entries, and figure ranges of the
revised manuscript are reproduced by this version and asserted in
`tests/verify_constants.py` and in the printed output of the scripts.

### Fixed
- **Joint PH generator**: the previous construction added the
  state-preserving renewal `(j,0) -> (j,0)` (rate `phi * P[j,j]`) as an
  off-diagonal entry and then overwrote the diagonal, so the rows of
  the states `(j, 0)` summed to `-phi * P[j,j]` instead of `0`
  (probability leak of up to 0.40 per unit time). The generator now
  omits state-preserving renewals, as stated in Section 4.2.5 of the
  revised paper, and asserts `Q 1 = 0` and `pi Q = 0` numerically.
  The grid maxima of Table 2 are unaffected (they are attained at
  t = 0, where the generator does not enter); the stationary means
  `E[W_inf]` change in the third to fourth decimal place.
- Removed hard-coded absolute `sys.path` entries; all scripts run from
  any checkout location.

### Changed
- **Figure 2(a)** now shows an honest direct Monte Carlo simulation of
  the Markov-modulated renewal sequence (`mc_simulation.mc_mm_E_W`,
  N = 5,000 paths, pointwise normal 95% band). The previous version
  displayed the deterministic PH (n = 100) transient curve with a
  synthetic confidence band labelled as Monte Carlo; that helper has
  been removed.
- **Transient computation** (Table 2) now evaluates
  `pi_0 exp(t Q)` with `scipy.sparse.linalg.expm_multiply` on the
  paper grid `{0, 0.5, ..., 50}` (previously: dense eigendecomposition
  on `linspace(0.001, 30, 300)`). Including t = 0 gives the revised
  Table 2 values 1.512, 1.546, 1.554, 1.556.
- **Figure 1(b)** recomputed with the revised Stage-II constants of
  Proposition 13: the rigorous total-variation bound is `116.7/t`
  with `t_warm(0.10) = 1167` (previously `38.65/t` and 386). The
  constants are derived in `model.iid_constants`, not hard-coded.
- **Figure 3** now matches the revised caption: panel (a) shows the PH
  grid maxima and stationary means against both rigorous bounds
  (`C_GL^star = 4.60` and `C_GL^MM = 9.23`) and the exact fresh-start
  value; panel (b) shows the closed-form ratio
  `C_GL^star / E[W_0]` along the two atom-mass slices.
- **Figure 4** now shows (a) the primary bound `C_GL^star`, (b) the
  exact fresh-start value `E[W_0]`, and (c) their ratio, on a uniform
  17 x 17 grid with step 0.05 (previously: fallback bound, PH-based
  supremum at n = 30, and their ratio on an 11 x 11 grid).
- `requirements.txt` pinned to the reference stack stated in the
  paper: NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, Python >= 3.12
  (previously `numpy < 2.0`, `scipy < 1.13`).

### Added
- `src/model.py`: single source of all closed-form constants; exact
  piecewise-exponential moment calculus, including exact pointwise
  conditional envelopes (Definition 2) with automatic handling of
  non-ordered conditional laws.
- `src/mc_simulation.py`: honest Monte Carlo for both models.
- `src/scaling_table.py`: the m-regime scaling experiment (Table 3),
  with the generic O(m)-per-node quadrature evaluation of
  `C_GL^star` cross-checked against the exact endpoint envelopes.
- `tests/verify_constants.py`: asserts every closed-form constant
  reported in the paper, with independent quadrature cross-checks.
- `CITATION.cff`, `.zenodo.json`, this changelog.

### Removed
- Duplicated copies of the scripts at the repository root (the
  canonical copies live in `src/`).
- The stale nested archive `kalimulina2026-comp-codу.zip`.
- Dead code that produced schematic (synthetic-cosine) versions of the
  figures, and the synthetic Monte Carlo band helper.

## v1.0.0 (2026-04-10)

Initial release accompanying the original submission.
