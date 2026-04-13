#!/bin/bash
# Check ALL feature completeness across ALL pipelines.
# For each (grid_point, seed), verifies:
#   - pool_Z_fp32.npy (spread paths)
#   - pool_logsig_N4_fp32.npy (prefix logsig)
#   - pool_logsig_N4_w{W}_fp32.npy (each windowed logsig)
#   - norm_stats_prefix_N4.npz
#   - train_idx.npy, test_idx.npy
# Reports exactly what's missing and why.
# Usage: bash scripts/slurm/check_all_features.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " FEATURE COMPLETENESS CHECK — $(date)"
echo "============================================================"

check_features () {
    local label="$1" grid_json="$2" feat_root="$3" run_id_prefix="$4"
    local windows="$5"  # comma-separated, e.g. "3,7,35"
    local tasklist="$6"

    echo ""
    echo "=== ${label} ==="

    python3 -c "
import json, os

grid = json.load(open('${grid_json}'))
gps = grid['grid_points']
windows = [int(w) for w in '${windows}'.split(',')]
prefix = '${run_id_prefix}'
feat_root = '${feat_root}'

complete = 0
partial = 0
missing = 0
issues = []

for gp in gps:
    idx = f'{gp[\"idx\"]:03d}'
    H = gp['H']
    ht = f'{H:.6f}'.rstrip('0').rstrip('.').replace('.','p')

    for seed in [0, 1, 2]:
        feat_dir = f'{feat_root}/{prefix}{idx}/tier_T2/level_L1/H_{ht}/seed_{seed}/integrator_exact'

        files = {
            'pool_Z': os.path.exists(f'{feat_dir}/pool_Z_fp32.npy'),
            'pool_logsig_prefix': os.path.exists(f'{feat_dir}/pool_logsig_N4_fp32.npy'),
            'train_idx': os.path.exists(f'{feat_dir}/train_idx.npy'),
            'test_idx': os.path.exists(f'{feat_dir}/test_idx.npy'),
            'norm_stats': os.path.exists(f'{feat_dir}/norm_stats_prefix_N4.npz'),
        }
        for w in windows:
            files[f'pool_logsig_w{w}'] = os.path.exists(f'{feat_dir}/pool_logsig_N4_w{w}_fp32.npy')

        n_present = sum(files.values())
        n_total = len(files)

        if n_present == n_total:
            complete += 1
        elif n_present == 0:
            missing += 1
            issues.append(f'  EMPTY: gp_{idx} seed={seed} (no files at H_{ht})')
        else:
            partial += 1
            missing_files = [k for k, v in files.items() if not v]
            issues.append(f'  PARTIAL: gp_{idx} seed={seed} missing: {missing_files}')

total = complete + partial + missing
print(f'  Complete: {complete}/{total}')
print(f'  Partial:  {partial}/{total}')
print(f'  Empty:    {missing}/{total}')

if issues:
    print()
    for iss in issues[:20]:
        print(iss)
    if len(issues) > 20:
        print(f'  ... and {len(issues) - 20} more')
else:
    print('  ALL FEATURES COMPLETE')
"
}

# Petroleum historical
check_features \
    "Petroleum historical (50 gp x 3 seeds = 150)" \
    "results/historical/petroleum/param_grid.json" \
    "results/phase2/features" \
    "petro_qm_gp" \
    "3,7,35" \
    "config/petroleum_qmax_tasklist.txt"

# Equities historical
check_features \
    "Equities historical (50 gp x 3 seeds = 150)" \
    "results/equities/V_MA/15min/param_grid.json" \
    "results/equities/V_MA/features" \
    "eq_vma_qm_gp" \
    "12,26,130" \
    "config/equities_qmax_precompute_tasklist.txt"

# Synthetic T2 (uses fixed H grid, not param_grid.json)
echo ""
echo "=== Synthetic T2 (5H x 5seeds = 25) ==="

python3 -c "
import os

feat_root = 'results/phase2/features/20260301_141024/tier_T2/level_L1'
windows = [5, 20, 50]
complete = 0
partial = 0
missing = 0
issues = []

for H_tag in ['H_0p125', 'H_0p25', 'H_0p375', 'H_0p5', 'H_0p75']:
    for seed in range(5):
        feat_dir = f'{feat_root}/{H_tag}/seed_{seed}/integrator_exact'
        files = {
            'pool_Z': os.path.exists(f'{feat_dir}/pool_Z_fp32.npy'),
            'pool_logsig_prefix': os.path.exists(f'{feat_dir}/pool_logsig_N4_fp32.npy'),
            'train_idx': os.path.exists(f'{feat_dir}/train_idx.npy'),
            'test_idx': os.path.exists(f'{feat_dir}/test_idx.npy'),
            'norm_stats': os.path.exists(f'{feat_dir}/norm_stats_prefix_N4.npz'),
        }
        for w in windows:
            files[f'pool_logsig_w{w}'] = os.path.exists(f'{feat_dir}/pool_logsig_N4_w{w}_fp32.npy')

        n_present = sum(files.values())
        n_total = len(files)

        if n_present == n_total:
            complete += 1
        elif n_present == 0:
            missing += 1
            issues.append(f'  EMPTY: {H_tag} seed={seed}')
        else:
            partial += 1
            missing_files = [k for k, v in files.items() if not v]
            issues.append(f'  PARTIAL: {H_tag} seed={seed} missing: {missing_files}')

total = complete + partial + missing
print(f'  Complete: {complete}/{total}')
print(f'  Partial:  {partial}/{total}')
print(f'  Empty:    {missing}/{total}')
if issues:
    print()
    for iss in issues:
        print(iss)
else:
    print('  ALL FEATURES COMPLETE')
"

# Synthetic T1 (LSTM reads from this)
echo ""
echo "=== Synthetic T1 (5H x 5seeds = 25, LSTM feature source) ==="

python3 -c "
import os

feat_root = 'results/phase2/features/20260224_123331/level_L1'
complete = 0
missing = 0
issues = []

for H_tag in ['H_0p125', 'H_0p25', 'H_0p375', 'H_0p5', 'H_0p75']:
    for seed in range(5):
        feat_dir = f'{feat_root}/{H_tag}/seed_{seed}/integrator_exact'
        has_z = os.path.exists(f'{feat_dir}/pool_Z_fp32.npy')
        has_train = os.path.exists(f'{feat_dir}/train_idx.npy')
        has_test = os.path.exists(f'{feat_dir}/test_idx.npy')
        if has_z and has_train and has_test:
            complete += 1
        else:
            missing += 1
            issues.append(f'  MISSING: {H_tag} seed={seed} (Z={has_z} train={has_train} test={has_test})')

print(f'  Complete: {complete}/25 (LSTM only needs pool_Z + indices)')
if issues:
    for iss in issues:
        print(iss)
else:
    print('  ALL FEATURES COMPLETE')
"

echo ""
echo "[feature-check] $(date)"
