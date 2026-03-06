#!/bin/bash
# Compare CPU vs GPU benchmark results.
# Run after both benchmark jobs complete:
#   bash scripts/slurm/benchmark_cpu_vs_gpu_check.sh
set -euo pipefail

GP_IDX="000"
SEED="0"

GRID_JSON="results/historical/petroleum/param_grid.json"
H=$(python3 -c "
import json
g = json.load(open('${GRID_JSON}'))
print(g['grid_points'][0]['H'])
")

h_tag() {
  python3 -c "
s = f'{float(\"$1\"):.6f}'.rstrip('0').rstrip('.')
print(s.replace('-','m').replace('.','p'))
"
}
H_TAG=$(h_tag "$H")

CPU_DIR="results/phase2/runs/benchmark_cpu_gp${GP_IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_adnn"
GPU_DIR="results/phase2/runs/benchmark_gpu_gp${GP_IDX}/tier_T2/level_L1/H_${H_TAG}/seed_${SEED}/integrator_exact/N_4/arch_adnn"

echo "============================================"
echo " CPU vs GPU Benchmark Comparison"
echo " gp_${GP_IDX}  H=${H}  seed=${SEED}"
echo "============================================"
echo ""

for TAG in cpu gpu; do
  DIR_VAR="${TAG^^}_DIR"
  DIR="${!DIR_VAR}"
  SUMMARY="${DIR}/summary.json"

  if [ ! -f "$SUMMARY" ]; then
    echo "  ${TAG^^}: NOT COMPLETED (${SUMMARY} missing)"
    continue
  fi

  python3 -c "
import json
s = json.load(open('${SUMMARY}'))
device = s.get('device', '?')
elapsed = s.get('elapsed_seconds', 0)
epochs = s.get('total_epochs', '?')
test_j = s.get('test_J', 0)
val_j = s.get('val_J', 0)
rm = s.get('risk_metrics', {})
sharpe = rm.get('sharpe', '?')
mdd = rm.get('mean_mdd', '?')

print(f'  ${TAG^^}:')
print(f'    device:          {device}')
print(f'    total_epochs:    {epochs}')
print(f'    elapsed:         {elapsed:.0f}s  ({elapsed/3600:.2f}h)')
print(f'    test_J:          {test_j:.6f}')
print(f'    val_J:           {val_j:.6f}')
print(f'    sharpe:          {sharpe}')
print(f'    mean_mdd:        {mdd}')
print()
"
done

# --- Comparison ---
if [ -f "${CPU_DIR}/summary.json" ] && [ -f "${GPU_DIR}/summary.json" ]; then
  python3 -c "
import json

cpu = json.load(open('${CPU_DIR}/summary.json'))
gpu = json.load(open('${GPU_DIR}/summary.json'))

cpu_t = cpu.get('elapsed_seconds', 1)
gpu_t = gpu.get('elapsed_seconds', 1)
cpu_j = cpu.get('test_J', 0)
gpu_j = gpu.get('test_J', 0)

speedup = cpu_t / gpu_t if gpu_t > 0 else float('inf')
j_diff = abs(cpu_j - gpu_j) / max(abs(cpu_j), 1e-12) * 100

print('  ─────────────────────────────────')
print(f'  Speedup:     {speedup:.2f}x  (CPU {cpu_t/3600:.2f}h → GPU {gpu_t/3600:.2f}h)')
print(f'  test_J diff: {j_diff:.4f}%  (cpu={cpu_j:.6f}, gpu={gpu_j:.6f})')
print()
if j_diff > 1.0:
    print('  WARNING: test_J differs by >1% — check for numerical divergence')
elif j_diff > 0.1:
    print('  NOTE: test_J differs by >0.1% — minor FP differences (expected)')
else:
    print('  OK: Results match closely (<0.1% difference)')

print()
if speedup > 2:
    print(f'  VERDICT: GPU is {speedup:.1f}x faster — worth switching to GPU partition')
elif speedup > 1.2:
    print(f'  VERDICT: GPU is {speedup:.1f}x faster — modest improvement')
elif speedup > 0.8:
    print(f'  VERDICT: Roughly equal — GPU overhead offsets compute gain')
else:
    print(f'  VERDICT: CPU is faster ({1/speedup:.1f}x) — stick with CPU partition')
"
fi

echo ""
echo "  CPU summary: ${CPU_DIR}/summary.json"
echo "  GPU summary: ${GPU_DIR}/summary.json"
