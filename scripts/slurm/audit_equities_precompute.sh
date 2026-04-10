#!/bin/bash
# Audit equities Q-MAX precompute features against the CURRENT grid.
#
# For each (idx, seed) tuple expected by the current tasklist, this script:
#   1. computes the EXACT H tag that the current grid's H value maps to
#      (using the same f"{H:.6f}".rstrip('0').rstrip('.').replace('.','p')
#      formula that phase2_precompute.py uses);
#   2. checks whether pool_Z_fp32.npy exists at that exact H tag (NOT a glob
#      across H_* — that is what fooled the previous launcher, which counted
#      stale files from earlier runs as "done");
#   3. detects stale pool_Z_fp32.npy files at OTHER H tags (left over from
#      runs with a different grid);
#   4. prints per-task status, a summary, a rerun candidate list (tasklist
#      format) and a stale-file path list.
#
# Read-only. Never deletes or modifies anything.
#
# Usage:
#   bash scripts/slurm/audit_equities_precompute.sh
#
# Exit codes:
#   0 = all expected tasks have a feature file at the expected H tag
#   1 = at least one task is missing (rerun candidates printed)

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TASKLIST="config/equities_qmax_precompute_tasklist.txt"
FEATURE_ROOT="results/equities/V_MA/features"

if [ ! -f "$TASKLIST" ]; then
    echo "ERROR: $TASKLIST not found."
    echo "Run scripts/slurm/equities_qmax_setup.sbatch first."
    exit 2
fi
if [ ! -d "$FEATURE_ROOT" ]; then
    echo "ERROR: $FEATURE_ROOT not found."
    exit 2
fi

python3 - "$TASKLIST" "$FEATURE_ROOT" <<'PYEOF'
import os
import sys
from datetime import datetime

TASKLIST, FEATURE_ROOT = sys.argv[1], sys.argv[2]


def h_tag(h: float) -> str:
    """Match phase2_precompute.py: f'{H:.6f}', strip trailing 0s and dot, replace . with p."""
    s = f"{h:.6f}".rstrip("0").rstrip(".")
    return "H_" + s.replace(".", "p")


def fmt_mtime(path: str) -> str:
    try:
        ts = os.path.getmtime(path)
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except OSError:
        return "?"


def fmt_size(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} PB"


# --- Load expected (idx, h, seed) tuples from the current tasklist ---
expected = []
with open(TASKLIST) as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        idx, h_str, seed = parts
        expected.append((idx, float(h_str), seed))

print("=" * 70)
print(" Equities Q-MAX precompute audit")
print(f" Tasklist:     {TASKLIST}  ({len(expected)} expected tasks)")
print(f" Feature root: {FEATURE_ROOT}")
print(f" Run at:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)
print()

# --- Group by gp_idx so the per-gp output is grouped together ---
by_gp = {}
for idx, h, seed in expected:
    by_gp.setdefault(idx, []).append((h, seed))

ok_tasks = []          # list of (idx, seed)
missing_tasks = []     # list of (idx, h_float, seed) for rerun
stale_files = []       # list of (path, mtime_str, size_bytes)
gp_with_only_stale = set()
gp_with_no_files = set()

print("=== Per-task status ===")
print()
for idx in sorted(by_gp):
    rows = by_gp[idx]
    h_curr = rows[0][0]              # all seeds for one gp_idx share the same H
    expected_tag = h_tag(h_curr)
    gp_dir = f"{FEATURE_ROOT}/eq_vma_qm_gp{idx}/tier_T2/level_L1"

    # What H_* dirs actually exist on disk?
    found_tags = set()
    if os.path.isdir(gp_dir):
        try:
            for entry in os.listdir(gp_dir):
                if entry.startswith("H_"):
                    found_tags.add(entry)
        except OSError:
            pass

    # Header line for this gp
    if not found_tags:
        gp_with_no_files.add(idx)
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  NO H_* DIRS PRESENT")
    elif expected_tag not in found_tags:
        gp_with_only_stale.add(idx)
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  EXPECTED TAG MISSING; found: {sorted(found_tags)}")
    elif found_tags - {expected_tag}:
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  also has stale: {sorted(found_tags - {expected_tag})}")
    else:
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}")

    for h_val, seed in rows:
        expected_path = f"{gp_dir}/{expected_tag}/seed_{seed}/integrator_exact/pool_Z_fp32.npy"
        if os.path.isfile(expected_path):
            mt = fmt_mtime(expected_path)
            print(f"  seed_{seed}: OK   ({mt})")
            ok_tasks.append((idx, seed))
        else:
            print(f"  seed_{seed}: MISS")
            missing_tasks.append((idx, h_val, seed))
            # Look for stale files at other H tags for this same seed
            for stale_tag in sorted(found_tags - {expected_tag}):
                stale_path = f"{gp_dir}/{stale_tag}/seed_{seed}/integrator_exact/pool_Z_fp32.npy"
                if os.path.isfile(stale_path):
                    try:
                        sz = os.path.getsize(stale_path)
                    except OSError:
                        sz = 0
                    mt = fmt_mtime(stale_path)
                    stale_files.append((stale_path, mt, sz))
                    print(f"            STALE at {stale_tag} ({mt}, {fmt_size(sz)})")

# Also collect stale files for OK seeds (so the user sees full disk usage of leftovers)
for idx in sorted(by_gp):
    rows = by_gp[idx]
    h_curr = rows[0][0]
    expected_tag = h_tag(h_curr)
    gp_dir = f"{FEATURE_ROOT}/eq_vma_qm_gp{idx}/tier_T2/level_L1"
    if not os.path.isdir(gp_dir):
        continue
    try:
        all_tags = [e for e in os.listdir(gp_dir) if e.startswith("H_")]
    except OSError:
        continue
    for stale_tag in all_tags:
        if stale_tag == expected_tag:
            continue
        stale_seed_dir = f"{gp_dir}/{stale_tag}"
        if not os.path.isdir(stale_seed_dir):
            continue
        try:
            seed_dirs = os.listdir(stale_seed_dir)
        except OSError:
            continue
        for seed_dir in seed_dirs:
            if not seed_dir.startswith("seed_"):
                continue
            seed = seed_dir[len("seed_"):]
            stale_path = f"{stale_seed_dir}/{seed_dir}/integrator_exact/pool_Z_fp32.npy"
            if os.path.isfile(stale_path):
                # avoid double-counting if already collected above
                if not any(p == stale_path for p, _, _ in stale_files):
                    try:
                        sz = os.path.getsize(stale_path)
                    except OSError:
                        sz = 0
                    mt = fmt_mtime(stale_path)
                    stale_files.append((stale_path, mt, sz))

# ============================
# SUMMARY
# ============================
print()
print("=" * 70)
print(" SUMMARY")
print("=" * 70)
print(f"Expected tasks (tasklist):                {len(expected)}")
print(f"OK (file at expected H tag):              {len(ok_tasks)}")
print(f"MISSING (no file at expected H tag):      {len(missing_tasks)}")
print(f"Stale files at other H tags:              {len(stale_files)}")
print(f"  total stale size:                       {fmt_size(sum(s for _, _, s in stale_files))}")
if gp_with_no_files:
    print(f"gp_idx with NO files at all:              {len(gp_with_no_files)}  ({sorted(gp_with_no_files)})")
if gp_with_only_stale:
    print(f"gp_idx with ONLY stale files:             {len(gp_with_only_stale)}  ({sorted(gp_with_only_stale)})")
print()

# ============================
# RERUN CANDIDATES (tasklist format)
# ============================
if missing_tasks:
    print("=" * 70)
    print(" RERUN CANDIDATES (tasklist format: idx h seed)")
    print("=" * 70)
    for idx, h, seed in missing_tasks:
        print(f"{idx} {h:.6f} {seed}")
    print()

# ============================
# STALE FILE PATHS
# ============================
if stale_files:
    print("=" * 70)
    print(" STALE FILE PATHS (would be safe to delete)")
    print("=" * 70)
    for path, mt, sz in sorted(stale_files):
        print(f"{path}  ({mt}, {fmt_size(sz)})")
    print()

sys.exit(0 if not missing_tasks else 1)
PYEOF
