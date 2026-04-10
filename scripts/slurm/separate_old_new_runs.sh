#!/bin/bash
# Separate NEW petroleum Q-MAX training runs (K=70, M=524288, epochs=3000)
# from OLD leftover runs (K=500, M=131072, epochs=2500 or other).
# Reports counts and summary stats for each group. Does NOT delete anything.
# Add --delete-old flag to actually remove old runs.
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
echo " RUN SEPARATOR  $(date)"
echo "============================================"

# === PETROLEUM ===
echo ""
echo "### PETROLEUM Q-MAX (runs_qmax/petro_qm_gp*) ###"
echo ""

NEW_PETRO_LIST=/tmp/new_petro_runs.txt
OLD_PETRO_LIST=/tmp/old_petro_runs.txt
> "$NEW_PETRO_LIST"
> "$OLD_PETRO_LIST"

for f in results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json; do
    [ -f "$f" ] || continue
    # Extract K, M, num_epochs from summary.json
    info=$(python3 -c "
import json, sys
try:
    d = json.load(open('$f'))
    K = d.get('K', 'none')
    M = d.get('M', d.get('num_paths', 'none'))
    E = d.get('num_epochs', d.get('epochs', 'none'))
    vj = d.get('best_val_J', d.get('val_J', 'none'))
    print(f'{K} {M} {E} {vj}')
except Exception as e:
    print('err err err err')
" 2>/dev/null)
    K=$(echo "$info" | awk '{print $1}')
    M=$(echo "$info" | awk '{print $2}')
    E=$(echo "$info" | awk '{print $3}')
    VJ=$(echo "$info" | awk '{print $4}')

    # New run: K=70 (or similar small K)
    if [ "$K" = "70" ]; then
        echo "$f K=$K M=$M E=$E val_J=$VJ" >> "$NEW_PETRO_LIST"
    else
        echo "$f K=$K M=$M E=$E val_J=$VJ" >> "$OLD_PETRO_LIST"
    fi
done

N_NEW=$(wc -l < "$NEW_PETRO_LIST")
N_OLD=$(wc -l < "$OLD_PETRO_LIST")
echo "  NEW runs (K=70): ${N_NEW}"
echo "  OLD runs (K!=70): ${N_OLD}"
echo ""

if [ "$N_NEW" -gt 0 ]; then
    echo "  NEW sample (first 3):"
    head -3 "$NEW_PETRO_LIST" | sed 's|^|    |'
    echo ""
    echo "  NEW val_J stats:"
    python3 <<EOF
with open("$NEW_PETRO_LIST") as f:
    vjs = []
    for line in f:
        parts = line.strip().split()
        vj = parts[-1].split('=')[1]
        try:
            vjs.append(float(vj))
        except:
            pass
if vjs:
    vjs.sort()
    n = len(vjs)
    print(f'    n={n} min={vjs[0]:.6f} median={vjs[n//2]:.6f} max={vjs[-1]:.6f}')
    print(f'    top 5: {[f"{v:.4f}" for v in vjs[-5:]]}')
    print(f'    bot 5: {[f"{v:.4f}" for v in vjs[:5]]}')
EOF
fi

if [ "$N_OLD" -gt 0 ]; then
    echo ""
    echo "  OLD sample (first 3):"
    head -3 "$OLD_PETRO_LIST" | sed 's|^|    |'
    echo ""
    echo "  OLD val_J stats:"
    python3 <<EOF
with open("$OLD_PETRO_LIST") as f:
    vjs = []
    for line in f:
        parts = line.strip().split()
        vj = parts[-1].split('=')[1]
        try:
            vjs.append(float(vj))
        except:
            pass
if vjs:
    vjs.sort()
    n = len(vjs)
    print(f'    n={n} min={vjs[0]:.6f} median={vjs[n//2]:.6f} max={vjs[-1]:.6f}')
EOF

    echo ""
    echo "  OLD unique K values:"
    awk '{print $2}' "$OLD_PETRO_LIST" | sort -u | sed 's|^|    |'
    echo "  OLD unique M values:"
    awk '{print $3}' "$OLD_PETRO_LIST" | sort -u | sed 's|^|    |'
fi

# === EQUITIES ===
echo ""
echo "### EQUITIES Q-MAX (runs_qmax/eq_vma_qm_gp*) ###"
echo ""

NEW_EQ_LIST=/tmp/new_eq_runs.txt
OLD_EQ_LIST=/tmp/old_eq_runs.txt
> "$NEW_EQ_LIST"
> "$OLD_EQ_LIST"

for f in results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json; do
    [ -f "$f" ] || continue
    info=$(python3 -c "
import json
try:
    d = json.load(open('$f'))
    K = d.get('K', 'none')
    M = d.get('M', d.get('num_paths', 'none'))
    E = d.get('num_epochs', d.get('epochs', 'none'))
    vj = d.get('best_val_J', d.get('val_J', 'none'))
    print(f'{K} {M} {E} {vj}')
except:
    print('err err err err')
" 2>/dev/null)
    K=$(echo "$info" | awk '{print $1}')
    M=$(echo "$info" | awk '{print $2}')
    E=$(echo "$info" | awk '{print $3}')
    VJ=$(echo "$info" | awk '{print $4}')

    if [ "$K" = "260" ]; then
        echo "$f K=$K M=$M E=$E val_J=$VJ" >> "$NEW_EQ_LIST"
    else
        echo "$f K=$K M=$M E=$E val_J=$VJ" >> "$OLD_EQ_LIST"
    fi
done

N_NEW_EQ=$(wc -l < "$NEW_EQ_LIST")
N_OLD_EQ=$(wc -l < "$OLD_EQ_LIST")
echo "  NEW runs (K=260): ${N_NEW_EQ}"
echo "  OLD runs (K!=260): ${N_OLD_EQ}"

# === DELETION ===
if [ "$DELETE_OLD" = "1" ]; then
    echo ""
    echo "============================================"
    echo " DELETING OLD RUNS"
    echo "============================================"

    if [ "$N_OLD" -gt 0 ]; then
        echo ""
        echo "Deleting $N_OLD old petroleum summary files and their parent run_dirs:"
        while read -r line; do
            summary_file=$(echo "$line" | awk '{print $1}')
            # Parent arch_adnn directory contains policy.pt, summary.json, etc
            run_dir=$(dirname "$summary_file")
            echo "  rm -rf $run_dir"
            rm -rf "$run_dir"
        done < "$OLD_PETRO_LIST"
    fi

    if [ "$N_OLD_EQ" -gt 0 ]; then
        echo ""
        echo "Deleting $N_OLD_EQ old equities summary files and their parent run_dirs:"
        while read -r line; do
            summary_file=$(echo "$line" | awk '{print $1}')
            run_dir=$(dirname "$summary_file")
            echo "  rm -rf $run_dir"
            rm -rf "$run_dir"
        done < "$OLD_EQ_LIST"
    fi
    echo ""
    echo "Deletion complete."
else
    echo ""
    echo "============================================"
    echo " (dry run — no files deleted)"
    echo " To actually delete old runs, re-run with:"
    echo "   bash scripts/slurm/separate_old_new_runs.sh --delete-old"
    echo "============================================"
fi
