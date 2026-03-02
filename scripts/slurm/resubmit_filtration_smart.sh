#!/bin/bash
# Smart filtration resubmit: verifies feature integrity, only runs what's missing.
#
# For each (K, seed, variant) checks ALL expected files exist and have non-zero size.
# Then submits only the needed precompute + training jobs.
#
# Usage (from project root):
#   bash scripts/slurm/resubmit_filtration_smart.sh [RUN_ID]

set -euo pipefail

# --- Accept RUN_ID ---
if [ -n "${1:-}" ]; then
  RUN_ID="$1"
elif [ -z "${RUN_ID:-}" ]; then
  RUN_ID=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep -v '_filtK' \
    | sort -u -r | head -1)
  if [ -z "$RUN_ID" ]; then
    echo "ERROR: No Tier 2 features found. Pass RUN_ID as argument."
    exit 1
  fi
  echo "[auto-detect] Found RUN_ID: ${RUN_ID}"
fi

echo "============================================"
echo " Smart filtration resubmit — RUN_ID: ${RUN_ID}"
echo "============================================"

FEAT_BASE="results/phase2/features"
RUNS_BASE="results/phase2/runs"
K_LIST="500 1000 1500"
SEED_LIST="0 1 2 3 4"

# --- Expected files in a complete feature directory ---
# Standard (d=2) and oracle (d=3) share the same file list
EXPECTED_FILES=(
  "pool_logsig_N4_fp32.npy"
  "pool_Z_fp32.npy"
  "pool_V_fp32.npy"
  "train_idx.npy"
  "test_idx.npy"
  "norm_stats_prefix_N4.npz"
  "pool_logsig_N4_w5_fp32.npy"
  "pool_logsig_N4_w20_fp32.npy"
  "pool_logsig_N4_w50_fp32.npy"
  "norm_stats_w5_N4.npz"
  "norm_stats_w20_N4.npz"
  "norm_stats_w50_N4.npz"
  "windows_meta.json"
)

# --- Function: check if a feature dir is complete ---
check_feature_dir() {
  local DIR="$1"
  if [ ! -d "${DIR}" ]; then
    echo "missing_dir"
    return
  fi
  for F in "${EXPECTED_FILES[@]}"; do
    if [ ! -s "${DIR}/${F}" ]; then
      echo "missing_file:${F}"
      return
    fi
  done
  echo "ok"
}

# --- Full integrity check ---
echo ""
echo "============================================"
echo " Feature integrity check"
echo "============================================"

MISSING_PRE_STD=()
MISSING_PRE_ORA=()
TOTAL_OK=0
TOTAL_BAD=0

for K in ${K_LIST}; do
  FILT_RUN="${RUN_ID}_filtK${K}"
  STD_OK=0
  STD_BAD=0
  ORA_OK=0
  ORA_BAD=0

  for SEED in ${SEED_LIST}; do
    # Standard (d=2)
    STD_DIR="${FEAT_BASE}/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_${SEED}/integrator_exact"
    STATUS=$(check_feature_dir "${STD_DIR}")
    if [ "${STATUS}" = "ok" ]; then
      STD_OK=$((STD_OK + 1))
      TOTAL_OK=$((TOTAL_OK + 1))
    else
      STD_BAD=$((STD_BAD + 1))
      TOTAL_BAD=$((TOTAL_BAD + 1))
      MISSING_PRE_STD+=("${K}:${SEED}")
      echo "  INCOMPLETE: K=${K} seed=${SEED} standard — ${STATUS}"
    fi

    # Oracle (d=3)
    ORA_DIR="${FEAT_BASE}/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_${SEED}/integrator_exact_oracle"
    STATUS=$(check_feature_dir "${ORA_DIR}")
    if [ "${STATUS}" = "ok" ]; then
      ORA_OK=$((ORA_OK + 1))
      TOTAL_OK=$((TOTAL_OK + 1))
    else
      ORA_BAD=$((ORA_BAD + 1))
      TOTAL_BAD=$((TOTAL_BAD + 1))
      MISSING_PRE_ORA+=("${K}:${SEED}")
      echo "  INCOMPLETE: K=${K} seed=${SEED} oracle   — ${STATUS}"
    fi
  done

  echo "  K=${K}: standard ${STD_OK}/5 ok, oracle ${ORA_OK}/5 ok"
done

echo ""
echo "  TOTAL: ${TOTAL_OK}/30 complete, ${TOTAL_BAD} incomplete"

# --- Also check training ---
TOTAL_TRN_OK=0
TOTAL_TRN_MISS=0
for K in ${K_LIST}; do
  FILT_RUN="${RUN_ID}_filtK${K}"
  for SEED in ${SEED_LIST}; do
    for VARIANT in "" "_oracle"; do
      TRN_DIR="${RUNS_BASE}/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_${SEED}/integrator_exact/N_4/arch_adnn${VARIANT}"
      if [ -f "${TRN_DIR}/summary.json" ]; then
        TOTAL_TRN_OK=$((TOTAL_TRN_OK + 1))
      else
        TOTAL_TRN_MISS=$((TOTAL_TRN_MISS + 1))
      fi
    done
  done
done
echo "  Training: ${TOTAL_TRN_OK}/30 complete, ${TOTAL_TRN_MISS} missing"

# --- Cancel zombie jobs ---
echo ""
echo "[cleanup] Cancelling DependencyNeverSatisfied jobs..."
CANCELLED=0
for JOB in $(squeue -u "$USER" -h -t PD -o "%i %r" | grep DependencyNeverSatisfied | awk '{print $1}'); do
  scancel "${JOB}" && CANCELLED=$((CANCELLED + 1))
done
echo "  Cancelled ${CANCELLED} zombie jobs"

# --- Decide what to submit ---
echo ""
echo "============================================"
echo " Submitting jobs"
echo "============================================"

mkdir -p results/slurm

# Collect K values that need precompute fixes (oracle only — standard all done per audit)
NEED_PRE_FIX=()
for ENTRY in "${MISSING_PRE_ORA[@]:-}"; do
  [ -z "${ENTRY}" ] && continue
  K_VAL="${ENTRY%%:*}"
  SEED_VAL="${ENTRY##*:}"
  # Track unique K values that need fixing
  NEED_PRE_FIX+=("${K_VAL}:${SEED_VAL}")
done

# Also add any missing standard precompute
for ENTRY in "${MISSING_PRE_STD[@]:-}"; do
  [ -z "${ENTRY}" ] && continue
  K_VAL="${ENTRY%%:*}"
  SEED_VAL="${ENTRY##*:}"
  NEED_PRE_FIX+=("${K_VAL}:${SEED_VAL}")
done

# Group missing precompute by K
declare -A MISSING_BY_K
for ENTRY in "${NEED_PRE_FIX[@]:-}"; do
  [ -z "${ENTRY}" ] && continue
  K_VAL="${ENTRY%%:*}"
  SEED_VAL="${ENTRY##*:}"
  MISSING_BY_K[${K_VAL}]+="${SEED_VAL} "
done

# Submit precompute fix jobs per K (sequential, 120G)
declare -A PRE_FIX_JOBS
for K_VAL in "${!MISSING_BY_K[@]}"; do
  SEEDS="${MISSING_BY_K[${K_VAL}]}"
  FILT_RUN="${RUN_ID}_filtK${K_VAL}"

  PRE_SCRIPT=$(mktemp /tmp/filt_pre_fix_XXXX.sbatch)
  cat > "${PRE_SCRIPT}" <<SBATCH_EOF
#!/bin/bash
#SBATCH --job-name=filt-fix
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=results/slurm/filtration_fix_%j.out
#SBATCH --error=results/slurm/filtration_fix_%j.err

set -euo pipefail
WS_NAME=\${WS_NAME:-thesis}
PROJECT_DIR="\$(ws_find \${WS_NAME})/thesis-empirical"
cd "\${PROJECT_DIR}"
module load "\$(cat .compiler_module)"
module load "\$(cat .python_module)"
source venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CONFIG_PATH=\${CONFIG_PATH:-config/default.yaml}
SPLIT_MODE=\${SPLIT_MODE:-index}
WINDOWS=\${WINDOWS:-5,20,50}
FAIL=0

for SEED in ${SEEDS}; do
  FEAT_DIR="results/phase2/features/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_\${SEED}/integrator_exact"
  if [ ! -f "\${FEAT_DIR}/pool_logsig_N4_fp32.npy" ]; then
    echo "[fix] K=${K_VAL} seed=\${SEED} standard"
    python scripts/phase2_precompute.py \\
      --config "\${CONFIG_PATH}" --level L1 --H 0.25 --seed "\${SEED}" \\
      --integrator exact --split-mode "\${SPLIT_MODE}" \\
      --run-id "${FILT_RUN}" --tier T2 --K ${K_VAL} \\
      --windows "\${WINDOWS}" --force \\
    || FAIL=\$((FAIL + 1))
  else
    echo "[skip] K=${K_VAL} seed=\${SEED} standard already complete"
  fi

  ORA_DIR="results/phase2/features/${FILT_RUN}/tier_T2/level_L1/H_0p25/seed_\${SEED}/integrator_exact_oracle"
  if [ ! -f "\${ORA_DIR}/pool_logsig_N4_fp32.npy" ]; then
    echo "[fix] K=${K_VAL} seed=\${SEED} oracle"
    python scripts/phase2_precompute.py \\
      --config "\${CONFIG_PATH}" --level L1 --H 0.25 --seed "\${SEED}" \\
      --integrator exact --split-mode "\${SPLIT_MODE}" \\
      --run-id "${FILT_RUN}" --tier T2 --oracle --K ${K_VAL} \\
      --windows "\${WINDOWS}" --force \\
    || FAIL=\$((FAIL + 1))
  else
    echo "[skip] K=${K_VAL} seed=\${SEED} oracle already complete"
  fi
done

echo "[fix] Done, \${FAIL} failed"
if (( FAIL > 0 )); then exit 1; fi
SBATCH_EOF

  JOB_ID=$(sbatch --parsable "${PRE_SCRIPT}")
  PRE_FIX_JOBS[${K_VAL}]="${JOB_ID}"
  echo "[submit] K=${K_VAL} precompute fix: job ${JOB_ID} (seeds: ${SEEDS}, sequential, 120G)"
  rm -f "${PRE_SCRIPT}"
done

if [ ${#MISSING_BY_K[@]} -eq 0 ]; then
  echo "[skip] All precompute already complete"
fi

# --- Submit training jobs ---
echo ""
for K in ${K_LIST}; do
  if [ -n "${PRE_FIX_JOBS[${K}]:-}" ]; then
    # This K has a precompute fix — training depends on it
    TRN_JOB=$(
      sbatch --parsable \
        --dependency=afterok:${PRE_FIX_JOBS[${K}]} \
        --export=ALL,RUN_ID="${RUN_ID}",FILT_K=${K} \
        scripts/slurm/phase2_filtration_train.sbatch
    )
    echo "[submit] K=${K} train: job ${TRN_JOB} (depends on precompute fix ${PRE_FIX_JOBS[${K}]})"
  else
    # All features exist — submit immediately
    TRN_JOB=$(
      sbatch --parsable \
        --export=ALL,RUN_ID="${RUN_ID}",FILT_K=${K} \
        scripts/slurm/phase2_filtration_train.sbatch
    )
    echo "[submit] K=${K} train: job ${TRN_JOB} (immediate, all features verified)"
  fi
done

echo ""
echo "[done] Monitor with: squeue -u \$USER"
echo "[done] After completion: bash scripts/slurm/check_filtration_status.sh ${RUN_ID}"
