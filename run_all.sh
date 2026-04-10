#!/usr/bin/env bash
# Regenerate all figures for the numerical experiments of
# Kalimulina (2026), "Closed-form computable convergence-rate bounds..."
#
# Usage:
#   bash run_all.sh
#
# Expected runtime: 3-5 minutes on a modern laptop.
# Output: figure1_iid.{pdf,png}, figure2_mm.{pdf,png},
#         figure3_ph_robust.{pdf,png}, figure2_2d_scan.{pdf,png}
# in the current directory.

set -e

cd "$(dirname "$0")/src"

echo "==> Figure 1 (i.i.d. atom-plus-exponential, Section 4.1)"
python regenerate_fig1_iid.py

echo ""
echo "==> Figure 2 (Markov-modulated MC validation, Section 4.2.4)"
python regenerate_fig2_mm.py

echo ""
echo "==> Figure 3 (PH convergence + 1D robustness, Section 4.2.5)"
python regenerate_fig3_ph_robust.py

echo ""
echo "==> Figure 4 (2D atomic-mass scan, Section 4.3(iv))"
python regenerate_fig4_2d_scan.py

echo ""
echo "All figures regenerated successfully."
echo "Copy the resulting PDFs and PNGs to the project root or figures/ directory."
