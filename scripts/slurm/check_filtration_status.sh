#!/bin/bash
# Check filtration experiment status with full file integrity verification.
#
# For each (K, seed, variant) checks ALL expected files exist with non-zero size.
#
# Usage (from project root):
#   bash scripts/slurm/check_filtration_status.sh [RUN_ID]

set -euo pipefail

# --- Accept RUN_ID ---
if [ -n "${1:-}" ]; then
  RUN_ID="$1"
elif [ -z "${RUN_ID:-}" ]; then
  RUN_ID=$(find results/phase2/features -maxdepth 2 -name 'tier_T2' -type d 2>/dev/null \
    | sed 's|results/phase2/features/||; s|/tier_T2||' \
    | grep '_filtK' \
    | sed 's/_filtK[0-9]*//' \
    | sort -u -r | head -1)
  if [ -z "$RUN_ID" ]; then
    echo "ERROR: No filtration features found. Pass RUN_ID as argument."
    exit 1
  fi
  echo "[auto-detect] Base RUN_ID: ${RUN_ID}"
fi

FEAT_BASE="results/phase2/features"
RUNS_BASE="results/phase2/runs"

K_LIST="500 1000 1500"
SEED_LIST="0 1 2 3 4"
LEVEL="L1"
H="0p25"

# --- Expected files in a complete feature directory ---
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

check_feature_dir() {
  local DIR="$1"
  if [ ! -d "${DIR}" ]; then
    echo "missing_dir"
    return
  fi
  for F in "${EXPECTED_FILES[@]}"; do
    if [ ! -s "${DIR}/${F}" ]; then
      echo "missing:${F}"
      return
    fi
  done
  echo "ok"
}

echo "============================================"
echo " Filtration Status — RUN_ID: ${RUN_ID}"
echo " Full integrity check (${#EXPECTED_FILES[@]} files per dir)"
echo "============================================"
echo ""

TOTAL_PRE=0
DONE_PRE=0
FAIL_PRE=0
TOTAL_TRN=0
DONE_TRN=0
FAIL_TRN=0

MISSING_PRE_STD=()
MISSING_PRE_ORA=()
MISSING_TRN_STD=()
MISSING_TRN_ORA=()

for K in ${K_LIST}; do
  FILT_RUN="${RUN_ID}_filtK${K}"

  echo "--- K=${K} (${FILT_RUN}) ---"

  STD_OK=0
  STD_MISS=0
  ORA_OK=0
  ORA_MISS=0
  TRN_STD_OK=0
  TRN_STD_MISS=0
  TRN_ORA_OK=0
  TRN_ORA_MISS=0

  for SEED in ${SEED_LIST}; do
    # --- Standard precompute (d=2) ---
    STD_DIR="${FEAT_BASE}/${FILT_RUN}/tier_T2/level_${LEVEL}/H_${H}/seed_${SEED}/integrator_exact"
    TOTAL_PRE=$((TOTAL_PRE + 1))
    STATUS=$(check_feature_dir "${STD_DIR}")
    if [ "${STATUS}" = "ok" ]; then
      STD_OK=$((STD_OK + 1))
      DONE_PRE=$((DONE_PRE + 1))
    else
      STD_MISS=$((STD_MISS + 1))
      FAIL_PRE=$((FAIL_PRE + 1))
      MISSING_PRE_STD+=("K=${K} seed=${SEED} (${STATUS})")
    fi

    # --- Oracle precompute (d=3) ---
    ORA_DIR="${FEAT_BASE}/${FILT_RUN}/tier_T2/level_${LEVEL}/H_${H}/seed_${SEED}/integrator_exact_oracle"
    TOTAL_PRE=$((TOTAL_PRE + 1))
    STATUS=$(check_feature_dir "${ORA_DIR}")
    if [ "${STATUS}" = "ok" ]; then
      ORA_OK=$((ORA_OK + 1))
      DONE_PRE=$((DONE_PRE + 1))
    else
      ORA_MISS=$((ORA_MISS + 1))
      FAIL_PRE=$((FAIL_PRE + 1))
      MISSING_PRE_ORA+=("K=${K} seed=${SEED} (${STATUS})")
    fi

    # --- Standard training ---
    TRN_STD_DIR="${RUNS_BASE}/${FILT_RUN}/tier_T2/level_${LEVEL}/H_${H}/seed_${SEED}/integrator_exact/N_4/arch_adnn"
    TOTAL_TRN=$((TOTAL_TRN + 1))
    if [ -f "${TRN_STD_DIR}/summary.json" ]; then
      TRN_STD_OK=$((TRN_STD_OK + 1))
      DONE_TRN=$((DONE_TRN + 1))
    else
      TRN_STD_MISS=$((TRN_STD_MISS + 1))
      FAIL_TRN=$((FAIL_TRN + 1))
      MISSING_TRN_STD+=("K=${K} seed=${SEED}")
    fi

    # --- Oracle training ---
    TRN_ORA_DIR="${RUNS_BASE}/${FILT_RUN}/tier_T2/level_${LEVEL}/H_${H}/seed_${SEED}/integrator_exact/N_4/arch_adnn_oracle"
    TOTAL_TRN=$((TOTAL_TRN + 1))
    if [ -f "${TRN_ORA_DIR}/summary.json" ]; then
      TRN_ORA_OK=$((TRN_ORA_OK + 1))
      DONE_TRN=$((DONE_TRN + 1))
    else
      TRN_ORA_MISS=$((TRN_ORA_MISS + 1))
      FAIL_TRN=$((FAIL_TRN + 1))
      MISSING_TRN_ORA+=("K=${K} seed=${SEED}")
    fi
  done

  echo "  Precompute standard (d=2): ${STD_OK}/5 complete, ${STD_MISS} incomplete"
  echo "  Precompute oracle   (d=3): ${ORA_OK}/5 complete, ${ORA_MISS} incomplete"
  echo "  Training   standard:       ${TRN_STD_OK}/5 complete, ${TRN_STD_MISS} missing"
  echo "  Training   oracle:         ${TRN_ORA_OK}/5 complete, ${TRN_ORA_MISS} missing"
  echo ""
done

echo "============================================"
echo " TOTALS"
echo "============================================"
echo "  Precompute: ${DONE_PRE}/${TOTAL_PRE} complete (${FAIL_PRE} incomplete)"
echo "  Training:   ${DONE_TRN}/${TOTAL_TRN} complete (${FAIL_TRN} missing)"
echo ""

if [ ${#MISSING_PRE_STD[@]} -gt 0 ]; then
  echo "  Incomplete precompute STANDARD:"
  for item in "${MISSING_PRE_STD[@]}"; do echo "    ${item}"; done
  echo ""
fi
if [ ${#MISSING_PRE_ORA[@]} -gt 0 ]; then
  echo "  Incomplete precompute ORACLE:"
  for item in "${MISSING_PRE_ORA[@]}"; do echo "    ${item}"; done
  echo ""
fi
if [ ${#MISSING_TRN_STD[@]} -gt 0 ]; then
  echo "  Missing training STANDARD:"
  for item in "${MISSING_TRN_STD[@]}"; do echo "    ${item}"; done
  echo ""
fi
if [ ${#MISSING_TRN_ORA[@]} -gt 0 ]; then
  echo "  Missing training ORACLE:"
  for item in "${MISSING_TRN_ORA[@]}"; do echo "    ${item}"; done
  echo ""
fi

# --- Disk usage ---
echo "============================================"
echo " Disk usage"
echo "============================================"
for K in ${K_LIST}; do
  FILT_RUN="${RUN_ID}_filtK${K}"
  FEAT_DIR="${FEAT_BASE}/${FILT_RUN}"
  RUNS_DIR="${RUNS_BASE}/${FILT_RUN}"
  if [ -d "${FEAT_DIR}" ]; then
    SIZE=$(du -sh "${FEAT_DIR}" 2>/dev/null | cut -f1)
    echo "  Features K=${K}: ${SIZE}"
  fi
  if [ -d "${RUNS_DIR}" ]; then
    SIZE=$(du -sh "${RUNS_DIR}" 2>/dev/null | cut -f1)
    echo "  Runs     K=${K}: ${SIZE}"
  fi
done
