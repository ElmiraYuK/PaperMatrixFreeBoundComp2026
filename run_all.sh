#!/usr/bin/env bash
# Verify all closed-form constants of the paper, then regenerate
# Tables 2-3 and Figures 1-4 of
#   Kalimulina (2026), "A matrix-free comparison method for
#   convergence-rate bounds in renewal processes with dependent
#   inter-renewal times", MCAP (under revision).
#
# Usage:   bash run_all.sh
# Output:  data/*.csv, data/scan_2d.npz, figures/*.{pdf,png}
# Runtime: roughly 2-4 minutes on a modern laptop.

set -e
cd "$(dirname "$0")"

echo "==> Verifying every closed-form constant of the paper"
python tests/verify_constants.py

cd src

echo ""
echo "==> Table 2 (PH benchmark + Monte Carlo row, Section 4.2.5)"
python transient_ph.py

echo ""
echo "==> Table 3 (m-regime scaling, Section 4.2.6)"
python scaling_table.py

echo ""
echo "==> Figure 1 (i.i.d. model, Section 4.1)"
python regenerate_fig1_iid.py

echo ""
echo "==> Figure 2 (Markov-modulated model, Section 4.2.4)"
python regenerate_fig2_mm.py

echo ""
echo "==> Figure 3 (PH and atom-mass benchmarks, Section 4.2.5)"
python regenerate_fig3_ph_robust.py

echo ""
echo "==> Figure 4 (2D atomic-mass scan, Section 4.3(iv))"
python regenerate_fig4_2d_scan.py

echo ""
echo "All tables and figures regenerated into data/ and figures/."
