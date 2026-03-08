#!/bin/bash
# Tar carry-forward evaluation results for download.
# Usage: bash scripts/slurm/tar_carryforward_results.sh
#
# scp ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical/results/historical/historical_carryforward_results.tar.gz C:\Users\danie\Documents\Dateien_Lenovo\thesis_claude\

set -euo pipefail

if [ ! -d "results/historical" ]; then
  echo "ERROR: run from project root"
  exit 1
fi

OUT="results/historical/historical_carryforward_results.tar.gz"

FILES=()

# Carry-forward eval JSONs
for f in results/historical/petroleum/bank_eval_carryforward_overlay_*.json; do
  [ -f "$f" ] && FILES+=("$f")
done

# SLURM logs
for f in results/slurm/hb_cf_*.out results/slurm/hb_cf_*.err; do
  [ -f "$f" ] && FILES+=("$f")
done

# Grid and calibration metadata (for local analysis)
[ -f results/historical/petroleum/param_grid.json ] && FILES+=(results/historical/petroleum/param_grid.json)
[ -f results/historical/petroleum/calibrations.json ] && FILES+=(results/historical/petroleum/calibrations.json)

if [ ${#FILES[@]} -eq 0 ]; then
  echo "ERROR: no carry-forward results found"
  exit 1
fi

echo "Tarring ${#FILES[@]} files..."
tar czf "${OUT}" "${FILES[@]}"

echo "Done: ${OUT}"
ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\"
