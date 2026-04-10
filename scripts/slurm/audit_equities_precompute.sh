#!/bin/bash
# Audit equities Q-MAX precompute features against the CURRENT grid.
#
# For each (idx, seed) tuple expected by the current tasklist, this script:
#   1. Computes the EXACT H tag the current grid maps to (same formula as
#      phase2_precompute.py: f"{H:.6f}".rstrip('0').rstrip('.').replace('.','p')).
#   2. Verifies pool_Z_fp32.npy exists at the EXACT expected path (not a glob
#      across H_*, which is what fooled the previous launcher).
#   3. Detects stale files at OTHER H tags under the same gp_idx (left over
#      from earlier runs with a different grid).
#   4. Picks a known-good task as a TEMPLATE and verifies every other task
#      has (a) the same file inventory and (b) sizes within +/- 5%.
#   5. Checks that all files within a single task were written within 10 min
#      of each other (catches mtime drift = mixed-run directories).
#   6. If numpy is importable (running inside venv), loads the .npy header
#      of every pool_Z_fp32.npy and verifies (shape, dtype) is consistent
#      across all tasks.
#
# Read-only. Never deletes or modifies anything.
#
# Usage:
#   bash scripts/slurm/audit_equities_precompute.sh
#   bash scripts/slurm/audit_equities_precompute.sh | tee results/slurm/equities_audit.log
#
# To enable the numpy header check, activate the venv first:
#   source venv/bin/activate
#   bash scripts/slurm/audit_equities_precompute.sh
#
# Exit codes:
#   0 = every expected task is OK and consistent with template
#   1 = at least one missing or anomalous task

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TASKLIST="config/equities_qmax_precompute_tasklist.txt"
FEATURE_ROOT="results/equities/V_MA/features"

if [ ! -f "$TASKLIST" ]; then
    echo "ERROR: $TASKLIST not found."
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

# Tolerances for the deep checks
SIZE_TOL = 0.05            # +/- 5% per file vs template
MTIME_SPREAD_LIMIT = 600   # max seconds between oldest and newest file in a task

# Try numpy import (only available if venv is active)
try:
    import numpy as np  # noqa: F401
    NUMPY_OK = True
except Exception:
    NUMPY_OK = False


def h_tag(h: float) -> str:
    s = f"{h:.6f}".rstrip("0").rstrip(".")
    return "H_" + s.replace(".", "p")


def fmt_mtime(ts: float) -> str:
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except (OSError, ValueError):
        return "?"


def fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def task_dir(idx: str, h: float, seed: str) -> str:
    return f"{FEATURE_ROOT}/eq_vma_qm_gp{idx}/tier_T2/level_L1/{h_tag(h)}/seed_{seed}/integrator_exact"


def list_files(d: str):
    """Return {filename: (size, mtime)} for regular files in d."""
    out = {}
    if not os.path.isdir(d):
        return out
    try:
        for fname in os.listdir(d):
            fpath = os.path.join(d, fname)
            try:
                st = os.stat(fpath)
            except OSError:
                continue
            from stat import S_ISREG
            if S_ISREG(st.st_mode):
                out[fname] = (st.st_size, st.st_mtime)
    except OSError:
        pass
    return out


# --- Load expected (idx, h, seed) tuples from the current tasklist ---
expected = []
with open(TASKLIST) as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        idx, h_str, seed = parts
        expected.append((idx, float(h_str), seed))

print("=" * 78)
print(" Equities Q-MAX precompute audit (DEEP)")
print(f" Tasklist:     {TASKLIST}  ({len(expected)} expected tasks)")
print(f" Feature root: {FEATURE_ROOT}")
print(f" Run at:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f" numpy:        {'available (header check enabled)' if NUMPY_OK else 'not available (header check skipped)'}")
print("=" * 78)
print()

# ============================
# PASS 1: per-task existence + per-gp summary
# ============================
by_gp = {}
for idx, h, seed in expected:
    by_gp.setdefault(idx, []).append((h, seed))

ok_tasks = []          # list of (idx, h, seed)
missing_tasks = []     # list of (idx, h, seed)
stale_files = []       # list of (path, mtime_str, size)
gp_with_no_files = set()
gp_with_only_stale = set()

print("=== Per-task status (existence at expected H tag) ===")
print()
for idx in sorted(by_gp):
    rows = by_gp[idx]
    h_curr = rows[0][0]
    expected_tag = h_tag(h_curr)
    gp_dir = f"{FEATURE_ROOT}/eq_vma_qm_gp{idx}/tier_T2/level_L1"

    found_tags = set()
    if os.path.isdir(gp_dir):
        try:
            for entry in os.listdir(gp_dir):
                if entry.startswith("H_"):
                    found_tags.add(entry)
        except OSError:
            pass

    if not found_tags:
        gp_with_no_files.add(idx)
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  NO H_* DIRS")
    elif expected_tag not in found_tags:
        gp_with_only_stale.add(idx)
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  EXPECTED TAG ABSENT; have: {sorted(found_tags)}")
    elif found_tags - {expected_tag}:
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}  --  also has stale: {sorted(found_tags - {expected_tag})}")
    else:
        print(f"gp_{idx}  H={h_curr:.6f}  expected: {expected_tag}")

    for h_val, seed in rows:
        zpath = f"{gp_dir}/{expected_tag}/seed_{seed}/integrator_exact/pool_Z_fp32.npy"
        if os.path.isfile(zpath):
            try:
                mt = fmt_mtime(os.path.getmtime(zpath))
            except OSError:
                mt = "?"
            print(f"  seed_{seed}: OK   ({mt})")
            ok_tasks.append((idx, h_val, seed))
        else:
            print(f"  seed_{seed}: MISS")
            missing_tasks.append((idx, h_val, seed))
            for stale_tag in sorted(found_tags - {expected_tag}):
                stale_path = f"{gp_dir}/{stale_tag}/seed_{seed}/integrator_exact/pool_Z_fp32.npy"
                if os.path.isfile(stale_path):
                    try:
                        sz = os.path.getsize(stale_path)
                        smt = fmt_mtime(os.path.getmtime(stale_path))
                    except OSError:
                        sz, smt = 0, "?"
                    stale_files.append((stale_path, smt, sz))
                    print(f"            STALE at {stale_tag} ({smt}, {fmt_size(sz)})")

# Sweep for stale files in OK seeds too
for idx in sorted(by_gp):
    rows = by_gp[idx]
    expected_tag = h_tag(rows[0][0])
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
        sdir = f"{gp_dir}/{stale_tag}"
        if not os.path.isdir(sdir):
            continue
        try:
            for sd in os.listdir(sdir):
                if not sd.startswith("seed_"):
                    continue
                stale_path = f"{sdir}/{sd}/integrator_exact/pool_Z_fp32.npy"
                if os.path.isfile(stale_path):
                    if not any(p == stale_path for p, _, _ in stale_files):
                        try:
                            sz = os.path.getsize(stale_path)
                            smt = fmt_mtime(os.path.getmtime(stale_path))
                        except OSError:
                            sz, smt = 0, "?"
                        stale_files.append((stale_path, smt, sz))
        except OSError:
            pass

print()
print("=" * 78)
print(" PASS 1 SUMMARY (existence)")
print("=" * 78)
print(f"Expected tasks:                       {len(expected)}")
print(f"OK (file at expected H tag):          {len(ok_tasks)}")
print(f"MISSING (no file at expected H tag):  {len(missing_tasks)}")
print(f"Stale files at other H tags:          {len(stale_files)}")
if gp_with_no_files:
    print(f"gp_idx with NO files:                 {sorted(gp_with_no_files)}")
if gp_with_only_stale:
    print(f"gp_idx with ONLY stale files:         {sorted(gp_with_only_stale)}")
print()

if missing_tasks:
    print("=" * 78)
    print(" RERUN CANDIDATES (tasklist format: idx h seed)")
    print("=" * 78)
    for idx, h, seed in missing_tasks:
        print(f"{idx} {h:.6f} {seed}")
    print()

if stale_files:
    print("=" * 78)
    print(" STALE FILE PATHS")
    print("=" * 78)
    print(f"Total: {len(stale_files)} files, {fmt_size(sum(s for _, _, s in stale_files))}")
    for path, mt, sz in sorted(stale_files):
        print(f"  {path}  ({mt}, {fmt_size(sz)})")
    print()

# ============================
# PASS 2: deep checks (template + size + mtime spread)
# ============================
if not ok_tasks:
    print("No OK tasks; skipping deep audit.")
    sys.exit(1 if missing_tasks else 0)

# Pick a template task: prefer one in the middle of the OK list and NOT gp_000
# (because gp_000 is the suspicious one we want to check against, not use as
# the template). If gp_000 is the only option, fall back to it.
non_gp000 = [t for t in ok_tasks if t[0] != "000"]
if non_gp000:
    template = non_gp000[len(non_gp000) // 2]
else:
    template = ok_tasks[len(ok_tasks) // 2]
template_idx, template_h, template_seed = template
template_dir = task_dir(template_idx, template_h, template_seed)
template_files = list_files(template_dir)

print("=" * 78)
print(" PASS 2: TEMPLATE INVENTORY")
print("=" * 78)
print(f"Template task: gp_{template_idx} seed_{template_seed}  ({template_dir})")
print(f"Files in template ({len(template_files)}):")
for fname in sorted(template_files):
    sz, mt = template_files[fname]
    print(f"  {fname:35s}  {fmt_size(sz):>14s}  {fmt_mtime(mt)}")
total_per_task = sum(sz for sz, _ in template_files.values())
print(f"Total per task: {fmt_size(total_per_task)}")
print(f"Implied dataset size for 150 tasks: {fmt_size(total_per_task * 150)}")
print()

# Compare every OK task to the template
anomalies = []  # list of (idx, seed, severity, msg) where severity in {WARN, FAIL}
for idx, h, seed in ok_tasks:
    d = task_dir(idx, h, seed)
    files = list_files(d)

    # Missing files
    for tname in template_files:
        if tname not in files:
            anomalies.append((idx, seed, "FAIL", f"missing file: {tname}"))

    # Size mismatch
    for tname, (tsize, _) in template_files.items():
        if tname in files:
            asize = files[tname][0]
            if tsize > 0:
                ratio = abs(asize - tsize) / tsize
                if ratio > SIZE_TOL:
                    pct = (asize / tsize - 1) * 100
                    sev = "FAIL" if ratio > 0.20 else "WARN"
                    anomalies.append((idx, seed, sev,
                        f"{tname}: {fmt_size(asize)} vs template {fmt_size(tsize)} ({pct:+.1f}%)"))

    # Extra files
    extra = set(files) - set(template_files)
    for ename in sorted(extra):
        anomalies.append((idx, seed, "WARN", f"extra file (not in template): {ename}"))

    # mtime spread within this task
    mtimes = [m for _, m in files.values()]
    if mtimes:
        spread = max(mtimes) - min(mtimes)
        if spread > MTIME_SPREAD_LIMIT:
            anomalies.append((idx, seed, "WARN",
                f"mtime spread {spread/60:.1f} min  oldest={fmt_mtime(min(mtimes))}  newest={fmt_mtime(max(mtimes))}"))

print("=" * 78)
print(" PASS 2 RESULT (template comparison)")
print("=" * 78)
n_fail = sum(1 for *_, sev, _ in anomalies if sev == "FAIL")
n_warn = sum(1 for *_, sev, _ in anomalies if sev == "WARN")
print(f"Tasks audited: {len(ok_tasks)}")
print(f"Anomalies:     {len(anomalies)}  ({n_fail} FAIL, {n_warn} WARN)")
if anomalies:
    print()
    for idx, seed, sev, msg in anomalies:
        print(f"  [{sev}] gp_{idx} seed_{seed}: {msg}")
else:
    print("  No anomalies. Every task has the template's file inventory and"
          " sizes within +/- 5%, and all files within a task were written"
          f" within {MTIME_SPREAD_LIMIT//60} minutes of each other.")
print()

# ============================
# PASS 3: numpy header check (only if numpy is importable)
# ============================
if NUMPY_OK:
    import numpy as np
    print("=" * 78)
    print(" PASS 3: NUMPY HEADER CHECK (pool_Z_fp32.npy of every task)")
    print("=" * 78)
    headers = {}  # (shape, dtype) -> list of (idx, seed)
    bad_loads = []
    for idx, h, seed in ok_tasks:
        path = os.path.join(task_dir(idx, h, seed), "pool_Z_fp32.npy")
        if not os.path.isfile(path):
            continue
        try:
            arr = np.load(path, mmap_mode="r")
            sig = (tuple(arr.shape), str(arr.dtype))
            headers.setdefault(sig, []).append((idx, seed))
        except Exception as e:
            bad_loads.append((idx, seed, str(e)))

    print(f"Distinct (shape, dtype) signatures: {len(headers)}")
    for (shape, dtype), tasks in sorted(headers.items()):
        print(f"  shape={shape} dtype={dtype}: {len(tasks)} tasks")
        if len(headers) > 1:
            sample = ", ".join(f"gp_{i}/s{s}" for i, s in tasks[:5])
            more = "..." if len(tasks) > 5 else ""
            print(f"    examples: {sample}{more}")

    if bad_loads:
        print(f"\nFAILED loads ({len(bad_loads)}):")
        for idx, seed, err in bad_loads:
            print(f"  gp_{idx} seed_{seed}: {err}")

    if len(headers) <= 1 and not bad_loads:
        print("  All pool_Z_fp32.npy files have identical (shape, dtype) and load cleanly.")
else:
    print("=" * 78)
    print(" PASS 3: NUMPY HEADER CHECK")
    print("=" * 78)
    print("  Skipped (numpy not importable). To enable:")
    print("    source venv/bin/activate")
    print("    bash scripts/slurm/audit_equities_precompute.sh")
print()

# ============================
# OVERALL VERDICT
# ============================
print("=" * 78)
print(" OVERALL VERDICT")
print("=" * 78)
fail_conditions = []
if missing_tasks:
    fail_conditions.append(f"{len(missing_tasks)} missing tasks")
if n_fail:
    fail_conditions.append(f"{n_fail} FAIL anomalies")

if fail_conditions:
    print("  NOT OK -- " + ", ".join(fail_conditions))
    sys.exit(1)
elif n_warn:
    print(f"  OK with {n_warn} warnings (not blocking)")
    sys.exit(0)
else:
    print("  OK -- all 150 tasks present, file inventory consistent with template,")
    print("  sizes within +/- 5%, mtime spread within limits.")
    sys.exit(0)
PYEOF
