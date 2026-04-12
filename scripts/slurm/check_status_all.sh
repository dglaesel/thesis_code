#!/bin/bash
# Check status of ALL recent jobs. Run on LOGIN NODE.
# Usage: bash scripts/slurm/check_status_all.sh

set -u

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

check () {
    local label="$1" jobid="$2" logprefix="${3:-}"
    echo ""
    echo "--- ${label} (${jobid}) ---"
    local out
    out=$(sacct -j "${jobid}" --format=JobID,State -n 2>/dev/null | grep -E "^${jobid}_[0-9]+ " || true)
    [ -z "$out" ] && out=$(sacct -j "${jobid}" --format=JobID,State -n 2>/dev/null | head -3 || true)
    [ -z "$out" ] && { echo "  (no sacct data)"; return; }
    local c=$(echo "$out" | grep -c COMPLETED || true)
    local f=$(echo "$out" | grep -c FAILED || true)
    local o=$(echo "$out" | grep -c OUT_OF_ME || true)
    local t=$(echo "$out" | grep -c TIMEOUT || true)
    local x=$(echo "$out" | grep -c CANCELLED || true)
    local r=$(echo "$out" | grep -c RUNNING || true)
    local p=$(echo "$out" | grep -c PENDING || true)
    echo "  OK:${c}  FAIL:${f}  OOM:${o}  TIMEOUT:${t}  CANCEL:${x}  RUN:${r}  PEND:${p}"
    # Show first failure details from .err/.out if log prefix given
    if [ -n "$logprefix" ] && [ "$((f + o + t))" -gt 0 ]; then
        local first_bad
        first_bad=$(echo "$out" | grep -E "FAILED|OUT_OF_ME|TIMEOUT" | head -1 | awk '{print $1}' | sed "s/${jobid}_//")
        if [ -n "$first_bad" ]; then
            local errfile="results/slurm/${logprefix}_${jobid}_${first_bad}.err"
            local outfile="results/slurm/${logprefix}_${jobid}_${first_bad}.out"
            if [ -f "$errfile" ] && [ -s "$errfile" ]; then
                echo "  .err (task ${first_bad}, last 5 lines):"
                tail -5 "$errfile" | sed 's/^/    /'
            elif [ -f "$outfile" ]; then
                echo "  .out (task ${first_bad}, last 5 lines):"
                tail -5 "$outfile" | sed 's/^/    /'
            fi
        fi
    fi
}

echo "============================================================"
echo " FULL STATUS — $(date)"
echo "============================================================"

echo ""
echo "=== QUEUE ==="
squeue -u "$USER" --format="%.10i %.9P %.12j %.2t %.10M %R" 2>/dev/null | head -15

echo ""
echo "=== COMPLETED JOBS ==="

check "T2 sig alin (100 tasks)"          3916771  "alin"
check "T2 sig adnn N=1 (OLD OOM)"        3916772  "adnn"
check "T2 sig adnn N=2 (25 tasks)"       3916773  "adnn"
check "T2 sig adnn N=3 (25 tasks)"       3916774  "adnn"
check "T2 sig adnn N=4 (25 tasks)"       3916775  "adnn"
check "T2 sig adnn N=1 RETRY 14G"        3917676  "adnn"
check "LSTM T1 (25 tasks)"               3916776  "lstm_t1"
check "LSTM T2 (25 tasks)"               3916777  "lstm_t2"
check "Petro train (150 tasks)"          3914742  "pt_qm"
check "Petro precompute fix"             3917592  "pqm_pre"
check "Petro precompute fix v2"          3917640  "pqm_pre"
check "Petro gate check"                 3917641  "pt_gate"
check "Equities train (150 tasks)"       3917491  "eq_qm"

echo ""
echo "=== RESULT FILE COUNTS ==="

echo ""
echo "T2 sig summary.json (expect 200 = 100 alin + 25*4 adnn):"
T2_BASE="results/phase2/runs/20260301_141024/tier_T2"
ALIN=$(find ${T2_BASE} -path "*/arch_alin/summary.json" 2>/dev/null | wc -l)
echo "  alin: ${ALIN}/100"
for N in 1 2 3 4; do
    CN=$(find ${T2_BASE} -path "*/N_${N}/arch_adnn/summary.json" 2>/dev/null | wc -l)
    echo "  adnn N=${N}: ${CN}/25"
done
ADNN=$(find ${T2_BASE} -path "*/arch_adnn/summary.json" 2>/dev/null | wc -l)
echo "  adnn total: ${ADNN}/100   grand total: $((ALIN+ADNN))/200"

echo ""
echo "LSTM summary.json (expect 25 each):"
T1_LSTM=$(find results/phase2/runs/20260224_123331/level_L1 -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
T2_LSTM=$(find ${T2_BASE} -path "*/arch_alstm/summary.json" 2>/dev/null | wc -l)
echo "  T1: ${T1_LSTM}/25   T2: ${T2_LSTM}/25"

echo ""
echo "Petro historical train (expect 150):"
PETRO=$(find results/phase2/runs_qmax/petro_qm_gp*/tier_T2 -name "summary.json" 2>/dev/null | wc -l)
echo "  ${PETRO}/150"

echo ""
echo "Equities historical train (expect 150):"
EQ=$(find results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2 -name "summary.json" 2>/dev/null | wc -l)
echo "  ${EQ}/150"

echo ""
echo "=== v_bar SPOT CHECK (T2 sig — should NOT be 5.0) ==="
FIRST_T2=$(find ${T2_BASE} -path "*/arch_alin/summary.json" 2>/dev/null | head -1)
if [ -n "$FIRST_T2" ]; then
    python3 -c "
import json
d = json.load(open('${FIRST_T2}'))
vb = d.get('v_bar', '?')
H = d.get('H', '?')
J = d.get('test_metrics', {}).get('J', d.get('test_J', '?'))
print(f'  {FIRST_T2}')
print(f'  H={H}  v_bar={vb}  test_J={J}')
if isinstance(vb, (int, float)) and vb < 6:
    print('  ** WARNING: v_bar looks like old bug (5.0) **')
else:
    print('  OK')
" 2>/dev/null || echo "  (parse error)"
else
    echo "  (no T2 sig results yet)"
fi

echo ""
echo "[status] $(date)"
