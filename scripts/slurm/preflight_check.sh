#!/bin/bash
# Pre-flight checks before submitting training jobs.
# Run: bash scripts/slurm/preflight_check.sh
set -uo pipefail
cd "$(ws_find ${WS_NAME:-thesis})/thesis-empirical"
module load "$(cat .compiler_module)" 2>/dev/null
module load "$(cat .python_module)" 2>/dev/null
source venv/bin/activate 2>/dev/null

FAIL=0
echo "============================================"
echo " PRE-FLIGHT CHECK  $(date)"
echo "============================================"

# 1. Grid JSONs
echo ""
echo "--- 1. Grid JSONs ---"
for f in results/historical_adjusted/petroleum/param_grid.json results/equities/V_MA/15min/param_grid.json; do
  if [ -f "$f" ]; then
    N=$(python3 -c "import json; print(len(json.load(open('$f'))['grid_points']))")
    echo "  $f: $N grid points"
    [ "$N" -ne 50 ] && echo "  *** EXPECTED 50 ***" && FAIL=$((FAIL+1))
  else
    echo "  MISSING: $f" && FAIL=$((FAIL+1))
  fi
done

# 2. Base configs (K, M)
echo ""
echo "--- 2. Base configs ---"
for name in historical_bank_qmax historical_bank_equities_qmax; do
  f="config/${name}.yaml"
  if [ -f "$f" ]; then
    python3 -c "import yaml; c=yaml.safe_load(open('$f')); print('  $f: K=%d M=%d epochs=%d q_max=%s' % (c['K'], c['phase2']['M'], c['phase2']['num_epochs'], c.get('q_max','?')))"
  else
    echo "  MISSING: $f" && FAIL=$((FAIL+1))
  fi
done

# 3. Config generation test
echo ""
echo "--- 3. Config generation (dry run) ---"
rm -rf /tmp/preflight_petro /tmp/preflight_eq
python scripts/historical_bank_generate_configs.py \
  --grid results/historical_adjusted/petroleum/param_grid.json \
  --base-config config/historical_bank_qmax.yaml \
  --out-dir /tmp/preflight_petro 2>&1 | head -3
N_P=$(ls /tmp/preflight_petro/gp_*.yaml 2>/dev/null | wc -l)
echo "  Petroleum: $N_P configs generated"
[ "$N_P" -ne 50 ] && echo "  *** EXPECTED 50 ***" && FAIL=$((FAIL+1))

python scripts/historical_bank_generate_configs.py \
  --grid results/equities/V_MA/15min/param_grid.json \
  --base-config config/historical_bank_equities_qmax.yaml \
  --out-dir /tmp/preflight_eq 2>&1 | head -3
N_E=$(ls /tmp/preflight_eq/gp_*.yaml 2>/dev/null | wc -l)
echo "  Equities: $N_E configs generated"
[ "$N_E" -ne 50 ] && echo "  *** EXPECTED 50 ***" && FAIL=$((FAIL+1))

# Verify K in generated config
python3 -c "import yaml; c=yaml.safe_load(open('/tmp/preflight_petro/gp_000.yaml')); print('  petro gp_000: K=%d M=%d' % (c['K'], c['phase2']['M']))"
python3 -c "import yaml; c=yaml.safe_load(open('/tmp/preflight_eq/gp_000.yaml')); print('  equities gp_000: K=%d M=%d' % (c['K'], c['phase2']['M']))"
rm -rf /tmp/preflight_petro /tmp/preflight_eq

# 4. LSTM feature paths (Tier 1 + Tier 2)
echo ""
echo "--- 4. LSTM feature paths ---"
for H in 0p125 0p25 0p375 0p5 0p75; do
  for S in 0 1 2 3 4; do
    F1="results/phase2/features/20260224_123331/level_L1/H_${H}/seed_${S}/integrator_exact/pool_Z_fp32.npy"
    F2="results/phase2/features/20260301_141024/tier_T2/level_L1/H_${H}/seed_${S}/integrator_exact/pool_Z_fp32.npy"
    [ ! -f "$F1" ] && echo "  MISSING T1: H=$H seed=$S" && FAIL=$((FAIL+1))
    [ ! -f "$F2" ] && echo "  MISSING T2: H=$H seed=$S" && FAIL=$((FAIL+1))
  done
done
T1_COUNT=$(ls results/phase2/features/20260224_123331/level_L1/H_*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
T2_COUNT=$(ls results/phase2/features/20260301_141024/tier_T2/level_L1/H_*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
echo "  Tier 1: ${T1_COUNT}/25 feature sets found"
echo "  Tier 2: ${T2_COUNT}/25 feature sets found"

# 5. run_train.py argparse test
echo ""
echo "--- 5. run_train.py argparse ---"
python3 -c "
import sys, argparse
sys.argv = ['run_train.py', '--config', 'config/default.yaml', '--tier', 'T1', '--arch', 'alstm', '--H', '0.5', '--seed', '0', '--run-id', 'preflight_test']
from scripts.run_train import _parse_args
args = _parse_args()
print('  OK: tier=%s arch=%s H=%s N=%s' % (args.tier, args.arch, args.H, args.N))
" 2>&1 || { echo "  *** FAILED ***"; FAIL=$((FAIL+1)); }

# 6. iisignature logsigjoin
echo ""
echo "--- 6. iisignature ---"
python3 -c "
import iisignature
if hasattr(iisignature, 'logsigjoin'):
    print('  logsigjoin: available')
else:
    print('  logsigjoin: MISSING'); import sys; sys.exit(1)
" 2>&1 || FAIL=$((FAIL+1))

# 7. Existing precompute progress
echo ""
echo "--- 7. Existing precompute progress ---"
P_DONE=$(ls results/phase2/features/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
E_DONE=$(ls results/equities/V_MA/features/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/pool_Z_fp32.npy 2>/dev/null | wc -l)
echo "  Petroleum precompute: ${P_DONE}/150 tasks done"
echo "  Equities precompute: ${E_DONE}/150 tasks done"

# 8. Stuck dependency jobs
echo ""
echo "--- 8. Queue status ---"
squeue -u $USER -l 2>/dev/null | head -20

echo ""
echo "============================================"
if [ "$FAIL" -gt 0 ]; then
  echo " FAILED: $FAIL check(s) did not pass"
  echo " DO NOT SUBMIT until all checks pass."
else
  echo " ALL CHECKS PASSED"
  echo " Safe to submit."
fi
echo "============================================"
