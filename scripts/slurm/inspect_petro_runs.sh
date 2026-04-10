#!/bin/bash
# Diagnostic: figure out why petroleum runs_qmax has 300 summaries (expected 150)
# and what fields are actually in summary.json.

cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"

echo "============================================"
echo " PETROLEUM runs_qmax INSPECTION"
echo "============================================"

# 1. Pick one summary.json and dump its keys + sample values
echo ""
echo "### 1. Sample summary.json keys ###"
SAMPLE=$(ls results/phase2/runs_qmax/petro_qm_gp000/tier_T2/level_L1/*/seed_0/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | head -1)
if [ -n "$SAMPLE" ]; then
    echo "Sample: $SAMPLE"
    python3 <<PYEOF
import json
d = json.load(open("$SAMPLE"))
print("Top-level keys:")
for k in sorted(d.keys()):
    v = d[k]
    if isinstance(v, (int, float, str, bool)):
        print(f"  {k}: {v}")
    elif isinstance(v, dict):
        print(f"  {k}: dict with keys {sorted(v.keys())[:10]}")
    elif isinstance(v, list):
        print(f"  {k}: list of {len(v)} items")
    else:
        print(f"  {k}: {type(v).__name__}")
PYEOF
fi

# 2. Count total summary files
echo ""
echo "### 2. File counts ###"
TOTAL=$(ls results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | wc -l)
echo "Total summary.json files: ${TOTAL}"

# 3. Count by grid point (gp_XXX)
echo ""
echo "### 3. Summary count per grid point ###"
echo "(expected: 3 per gp, so 150 total for 50 gps)"
for gp in results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1; do
    [ -d "$gp" ] || continue
    gp_name=$(echo "$gp" | awk -F'/' '{print $4}')
    n=$(ls $gp/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | wc -l)
    # Also count distinct H subdirs for this gp
    n_h=$(ls -d $gp/H_* 2>/dev/null | wc -l)
    printf "  %s: %d summaries (%d distinct H dirs)\n" "$gp_name" "$n" "$n_h"
done | head -20

echo ""
echo "### 4. Grid points with MORE than 3 summaries ###"
for gp in results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1; do
    [ -d "$gp" ] || continue
    gp_name=$(echo "$gp" | awk -F'/' '{print $4}')
    n=$(ls $gp/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | wc -l)
    if [ "$n" -gt 3 ]; then
        echo "  $gp_name: $n summaries"
        ls -d $gp/H_* 2>/dev/null | sed 's|^|    |'
    fi
done

# 5. Check modification times — recent vs old
echo ""
echo "### 5. Modification time distribution ###"
echo "(recent = from job 3898499, old = from previous submissions)"
ls -lt --time-style=+%Y-%m-%d results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null \
  | awk '{print $6}' | sort | uniq -c

# 6. Cross-check with actual sbatch log files from job 3898499
echo ""
echo "### 6. Slurm output files from job 3898499 ###"
N_OUT=$(ls results/slurm/pt_qm_3898499_*.out 2>/dev/null | wc -l)
echo "  pt_qm_3898499_*.out: ${N_OUT} files (expected: 150)"

# 7. Check what H values the NEW param_grid has vs OLD
echo ""
echo "### 7. Current param_grid.json H values ###"
python3 <<PYEOF
import json
g = json.load(open("results/historical_adjusted/petroleum/param_grid.json"))
H_list = sorted(set(round(gp['H'], 4) for gp in g['grid_points']))
print(f"  Grid has {len(g['grid_points'])} points with {len(H_list)} distinct H values:")
print(f"  H range: [{min(H_list):.4f}, {max(H_list):.4f}]")
print(f"  First 5 H values: {H_list[:5]}")
print(f"  Last 5 H values:  {H_list[-5:]}")
PYEOF

# 8. Extract H_tag from all existing run_dirs and check against the grid
echo ""
echo "### 8. H values found in runs_qmax paths ###"
ls -d results/phase2/runs_qmax/petro_qm_gp000/tier_T2/level_L1/H_* 2>/dev/null
echo ""
echo "(looking at gp_000 specifically — should have 1 H dir, multiple means mixed old+new)"

# 9. Completion time range
echo ""
echo "### 9. Completion time range ###"
NEWEST=$(ls -lt --time-style=+%Y-%m-%d\ %H:%M results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | head -1 | awk '{print $6, $7}')
OLDEST=$(ls -lt --time-style=+%Y-%m-%d\ %H:%M results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json 2>/dev/null | tail -1 | awk '{print $6, $7}')
echo "  Newest summary: ${NEWEST}"
echo "  Oldest summary: ${OLDEST}"

echo ""
echo "============================================"
