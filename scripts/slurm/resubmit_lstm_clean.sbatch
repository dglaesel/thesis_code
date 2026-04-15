#!/bin/bash
#SBATCH --job-name=lstm-cleanup
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH --output=results/slurm/lstm_cleanup_%j.out
#SBATCH --error=results/slurm/lstm_cleanup_%j.err

# LSTM full cleanup + resubmission script.
#
# 1. Removes all stale LSTM results on HPC (batch=2048 era + OOM partials)
# 2. Submits T1 array (idempotent — only missing tasks will actually train)
# 3. Submits T2 array (idempotent — only missing tasks will actually train)
# 4. Prints tar+scp commands for when jobs complete
#
# Current status (2026-04-16):
#   T1: 24/25 complete. Missing: H=0.125 seed=0 (task 0, timed out at 24h)
#   T2:  2/25 complete. Missing: 23 tasks (OOM at 16G, sbatch now has 24G)
#
# Usage:
#   sbatch scripts/slurm/resubmit_lstm_clean.sbatch

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

echo "============================================"
echo " LSTM cleanup + resubmission"
echo " node=$(hostname)"
echo " started=$(date)"
echo "============================================"

RUNS_ROOT="results/phase2/runs"
FEAT_T1="20260224_123331"
FEAT_T2="20260301_141024"

H_VALUES="0.125 0.25 0.375 0.5 0.75"
SEEDS="0 1 2 3 4"

format_h_tag() {
    python3 -c "
x = float('${1}')
s = f'{x:.6f}'.rstrip('0').rstrip('.')
print(s.replace('.','p'))
"
}

# ── Step 1: Clean stale LSTM results ──────────────────────────────────────
echo ""
echo "=== Step 1: Cleaning stale LSTM results ==="

N_CLEANED=0
for TIER_TAG in "" "tier_T2/"; do
    if [ -z "${TIER_TAG}" ]; then
        FEAT_RUN="${FEAT_T1}"
        LABEL="T1"
    else
        FEAT_RUN="${FEAT_T2}"
        LABEL="T2"
    fi

    for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        for SEED in ${SEEDS}; do
            RUN_DIR="${RUNS_ROOT}/${FEAT_RUN}/${TIER_TAG}level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
            SUMMARY="${RUN_DIR}/summary.json"

            if [ -d "${RUN_DIR}" ] && [ ! -f "${SUMMARY}" ]; then
                # Partial directory without summary — stale from OOM or batch=2048 deletion
                echo "  Removing stale: ${LABEL} H=${H} seed=${SEED} ($(find "${RUN_DIR}" -type f 2>/dev/null | wc -l) files)"
                rm -rf "${RUN_DIR}"
                N_CLEANED=$((N_CLEANED + 1))
            fi
        done
    done
done

echo "  Cleaned ${N_CLEANED} stale directories."

# ── Step 2: Count what's complete vs missing ──────────────────────────────
echo ""
echo "=== Step 2: Status after cleanup ==="

for TIER_TAG in "" "tier_T2/"; do
    if [ -z "${TIER_TAG}" ]; then
        FEAT_RUN="${FEAT_T1}"
        LABEL="T1"
    else
        FEAT_RUN="${FEAT_T2}"
        LABEL="T2"
    fi

    N_DONE=0
    N_MISS=0
    MISS_LIST=""
    for H in ${H_VALUES}; do
        H_TAG=$(format_h_tag "${H}")
        for SEED in ${SEEDS}; do
            RUN_DIR="${RUNS_ROOT}/${FEAT_RUN}/${TIER_TAG}level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
            if [ -f "${RUN_DIR}/summary.json" ]; then
                N_DONE=$((N_DONE + 1))
            else
                N_MISS=$((N_MISS + 1))
                MISS_LIST="${MISS_LIST}  H=${H} seed=${SEED}\n"
            fi
        done
    done

    echo "  ${LABEL}: ${N_DONE}/25 complete, ${N_MISS} missing"
    if [ "${N_MISS}" -gt 0 ]; then
        echo -e "${MISS_LIST}"
    fi
done

# ── Step 3: Build missing task index lists ────────────────────────────────
echo ""
echo "=== Step 3: Building task index lists ==="

T1_MISSING=""
T2_MISSING=""
IDX=0
for H in ${H_VALUES}; do
    H_TAG=$(format_h_tag "${H}")
    for SEED in ${SEEDS}; do
        # T1
        T1_DIR="${RUNS_ROOT}/${FEAT_T1}/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ ! -f "${T1_DIR}/summary.json" ]; then
            if [ -n "${T1_MISSING}" ]; then T1_MISSING="${T1_MISSING},"; fi
            T1_MISSING="${T1_MISSING}${IDX}"
        fi
        # T2
        T2_DIR="${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_alstm"
        if [ ! -f "${T2_DIR}/summary.json" ]; then
            if [ -n "${T2_MISSING}" ]; then T2_MISSING="${T2_MISSING},"; fi
            T2_MISSING="${T2_MISSING}${IDX}"
        fi
        IDX=$((IDX + 1))
    done
done

echo "  T1 missing indices: ${T1_MISSING:-none}"
echo "  T2 missing indices: ${T2_MISSING:-none}"

# ── Step 4: Submit only missing tasks ─────────────────────────────────────
echo ""
echo "=== Step 4: Submitting ==="

T1_JOB="(none)"
T2_JOB="(none)"

if [ -n "${T1_MISSING}" ]; then
    T1_JOB=$(sbatch --parsable --array="${T1_MISSING}" scripts/slurm/lstm_tier1_train.sbatch)
    echo "  T1: job ${T1_JOB} (tasks: ${T1_MISSING})"
else
    echo "  T1: all 25 complete, nothing to submit"
fi

if [ -n "${T2_MISSING}" ]; then
    T2_JOB=$(sbatch --parsable --array="${T2_MISSING}" scripts/slurm/lstm_tier2_train.sbatch)
    echo "  T2: job ${T2_JOB} (tasks: ${T2_MISSING})"
else
    echo "  T2: all 25 complete, nothing to submit"
fi

# ── Step 5: Print download instructions ───────────────────────────────────
cat <<EOF

============================================================================
 LSTM RESUBMISSION COMPLETE
============================================================================

 T1 job: ${T1_JOB} (only missing tasks submitted)
 T2 job: ${T2_JOB} (only missing tasks submitted)

 Both use: --mem=24G, --time=24:00:00, batch_size=4096 (script default)

 Monitor:
   squeue -u $(whoami) -n t1-lstm,t2-lstm
   bash scripts/slurm/check_lstm_status.sh

 After all jobs complete, tar and download:
   # On HPC:
   cd ${PROJECT_DIR}
   tar czf results/lstm_t1_results.tar.gz -C ${RUNS_ROOT}/${FEAT_T1}/level_L1 .
   tar czf results/lstm_t2_results.tar.gz -C ${RUNS_ROOT}/${FEAT_T2}/tier_T2/level_L1 .

   # On local machine:
   scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/results/lstm_t1_results.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t1/
   scp ma_dglaesel@uc3.scc.kit.edu:${PROJECT_DIR}/results/lstm_t2_results.tar.gz C:/Users/danie/Documents/Dateien_Lenovo/thesis_claude/lstm_benchmarks/t2/

============================================================================
EOF

echo "[lstm-cleanup] completed $(date)"
