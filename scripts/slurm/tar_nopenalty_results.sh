#!/bin/bash
# Tar no-penalty training results for download.
# Usage: bash scripts/slurm/tar_nopenalty_results.sh
#
# scp ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical/results/historical/historical_nopenalty_results.tar.gz C:\Users\danie\Documents\Dateien_Lenovo\thesis_claude\historicalstudy_petro\

set -euo pipefail

if [ ! -d "results/historical" ]; then
  echo "ERROR: run from project root"
  exit 1
fi

OUT="results/historical/historical_nopenalty_results.tar.gz"

FILES=()

# Episodic eval JSONs (same format as hist_results_08032026)
for f in results/historical/nopenalty/petroleum/bank_eval_results_overlay_*.json; do
  [ -f "$f" ] && FILES+=("$f")
done

# Carry-forward eval JSONs (if any)
for f in results/historical/nopenalty/petroleum/bank_eval_carryforward_overlay_*.json; do
  [ -f "$f" ] && FILES+=("$f")
done

# All summary.json files from nopenalty runs
while IFS= read -r -d '' f; do
  FILES+=("$f")
done < <(find results/phase2/runs_nopenalty/ -name summary.json -print0 2>/dev/null)

# SLURM logs
for f in results/slurm/hb_np_*.out results/slurm/hb_np_*.err results/slurm/hb_eval_np_*.out results/slurm/hb_eval_np_*.err; do
  [ -f "$f" ] && FILES+=("$f")
done

# Grid and calibration metadata (for local analysis)
[ -f results/historical/petroleum/param_grid.json ] && FILES+=(results/historical/petroleum/param_grid.json)
[ -f results/historical/petroleum/calibrations.json ] && FILES+=(results/historical/petroleum/calibrations.json)

if [ ${#FILES[@]} -eq 0 ]; then
  echo "ERROR: no nopenalty results found"
  exit 1
fi

echo "Tarring ${#FILES[@]} files..."
tar czf "${OUT}" "${FILES[@]}"

echo "Done: ${OUT}"
ls -lh "${OUT}"
echo ""
echo "Download with:"
echo "  scp ma_dglaesel@uc3.scc.kit.edu:$(pwd)/${OUT} C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\historicalstudy_petro\\"
