#!/bin/bash
# Separate NEW petroleum Q-MAX training runs (current grid, 2026-04-10)
# from OLD leftover runs (previous grid, 2026-03-12/13).
#
# Classifies by H-value matching: for each gp_XXX, the current grid specifies
# exactly ONE H value. Run dirs at that H are NEW; all others are OLD.
#
# Also cross-checks with modification time (newer = 2026-04-10).
#
# Usage:
#   bash scripts/slurm/separate_old_new_runs.sh
#   bash scripts/slurm/separate_old_new_runs.sh --delete-old   # DANGEROUS

cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"

DELETE_OLD=0
if [ "${1:-}" = "--delete-old" ]; then
    DELETE_OLD=1
fi

echo "============================================"
echo " RUN SEPARATOR (H-matching)  $(date)"
echo "============================================"

separate_asset() {
    local name="$1"
    local runs_root="$2"
    local grid_json="$3"
    local run_id_prefix="$4"

    echo ""
    echo "### ${name} ###"
    echo ""

    if [ ! -f "$grid_json" ]; then
        echo "  ERROR: grid JSON not found: $grid_json"
        return
    fi

    local NEW_LIST=/tmp/${name}_new_runs.txt
    local OLD_LIST=/tmp/${name}_old_runs.txt
    > "$NEW_LIST"
    > "$OLD_LIST"

    # Build a map: gp_XXX -> expected H_tag (from current grid)
    python3 <<PYEOF > /tmp/${name}_gp_to_h.txt
import json
g = json.load(open("$grid_json"))
for gp in g["grid_points"]:
    idx = gp["idx"]
    H = gp["H"]
    # Python format_float_tag equivalent: f"{H:.6f}".rstrip('0').rstrip('.').replace('.','p')
    s = f"{H:.6f}".rstrip('0').rstrip('.')
    tag = s.replace('.', 'p')
    print(f"{idx:03d} {tag}")
PYEOF

    declare -A gp_to_h
    while read -r idx tag; do
        gp_to_h["$idx"]="$tag"
    done < /tmp/${name}_gp_to_h.txt

    # Walk all summary files
    for f in ${runs_root}/${run_id_prefix}*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json; do
        [ -f "$f" ] || continue
        # Extract gp_XXX and H_tag from path
        # Path: .../${run_id_prefix}gpXXX/tier_T2/level_L1/H_XXXXX/seed_X/...
        gp_dir=$(echo "$f" | sed -E "s|.*/${run_id_prefix}([0-9]+)/.*|\1|")
        h_tag=$(echo "$f" | sed -E "s|.*/H_([^/]+)/.*|\1|")
        mtime=$(stat -c %y "$f" 2>/dev/null | cut -d' ' -f1)

        expected_tag="${gp_to_h[$gp_dir]:-}"
        if [ "$h_tag" = "$expected_tag" ]; then
            echo "$f	gp=$gp_dir	h=$h_tag	mtime=$mtime" >> "$NEW_LIST"
        else
            echo "$f	gp=$gp_dir	h=$h_tag	expected=$expected_tag	mtime=$mtime" >> "$OLD_LIST"
        fi
    done

    local N_NEW=$(wc -l < "$NEW_LIST")
    local N_OLD=$(wc -l < "$OLD_LIST")
    echo "  NEW runs (H matches current grid): ${N_NEW}"
    echo "  OLD runs (H does not match):       ${N_OLD}"

    # Cross-check: NEW should all have mtime 2026-04-10, OLD should have older
    echo ""
    echo "  NEW mtime distribution:"
    awk -F'\t' '{print $5}' "$NEW_LIST" | sed 's/mtime=//' | sort | uniq -c | sed 's/^/    /'
    echo "  OLD mtime distribution:"
    awk -F'\t' '{print $5}' "$OLD_LIST" | sed 's/mtime=//' | sort | uniq -c | sed 's/^/    /'

    # val_J stats for new runs
    if [ "$N_NEW" -gt 0 ]; then
        echo ""
        echo "  NEW val_J statistics:"
        python3 <<PYEOF
import json
vjs = []
with open("$NEW_LIST") as f:
    for line in f:
        path = line.split('\t')[0]
        try:
            d = json.load(open(path))
            vjs.append(d.get('best_val_J', d.get('val_J')))
        except Exception as e:
            pass
vjs = sorted([v for v in vjs if v is not None])
if vjs:
    n = len(vjs)
    print(f'    n={n}  min={vjs[0]:.6f}  median={vjs[n//2]:.6f}  max={vjs[-1]:.6f}')
    mean = sum(vjs)/n
    print(f'    mean={mean:.6f}')
    # Quartiles
    print(f'    Q1={vjs[n//4]:.6f}  Q3={vjs[3*n//4]:.6f}')
    print(f'    Top 5:    {[round(v,4) for v in vjs[-5:]]}')
    print(f'    Bottom 5: {[round(v,4) for v in vjs[:5]]}')
PYEOF
    fi

    if [ "$N_OLD" -gt 0 ]; then
        echo ""
        echo "  OLD val_J statistics (for comparison):"
        python3 <<PYEOF
import json
vjs = []
with open("$OLD_LIST") as f:
    for line in f:
        path = line.split('\t')[0]
        try:
            d = json.load(open(path))
            vjs.append(d.get('best_val_J', d.get('val_J')))
        except:
            pass
vjs = sorted([v for v in vjs if v is not None])
if vjs:
    n = len(vjs)
    print(f'    n={n}  min={vjs[0]:.6f}  median={vjs[n//2]:.6f}  max={vjs[-1]:.6f}')
PYEOF

        echo ""
        echo "  OLD sample (first 3):"
        head -3 "$OLD_LIST" | sed 's/^/    /'
    fi

    if [ "$DELETE_OLD" = "1" ] && [ "$N_OLD" -gt 0 ]; then
        echo ""
        echo "  Deleting ${N_OLD} OLD ${name} run directories..."
        while IFS=$'\t' read -r f rest; do
            # Run dir = parent of summary.json's parent's parent (arch_adnn dir is one level up)
            run_dir=$(dirname "$f")
            echo "    rm -rf $run_dir"
            rm -rf "$run_dir"
        done < "$OLD_LIST"
        echo "  Deletion complete."
    fi
}

separate_asset "PETROLEUM" \
    "results/phase2/runs_qmax" \
    "results/historical_adjusted/petroleum/param_grid.json" \
    "petro_qm_gp"

separate_asset "EQUITIES" \
    "results/equities/V_MA/runs_qmax" \
    "results/equities/V_MA/15min/param_grid.json" \
    "eq_vma_qm_gp"

echo ""
echo "============================================"
if [ "$DELETE_OLD" = "0" ]; then
    echo " (dry run — no files deleted)"
    echo " To delete: bash scripts/slurm/separate_old_new_runs.sh --delete-old"
fi
echo "============================================"
