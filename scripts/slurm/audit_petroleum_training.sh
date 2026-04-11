#!/bin/bash
# audit_petroleum_training.sh
#
# Definitive audit of the petroleum Q-MAX training run. Answers:
#   1. How many summary.json files are on disk? (expected 150)
#   2. Does every gp_idx have all 3 seeds? (50 gp x 3 seeds = 150 tasks)
#   3. Does every summary contain valid val_J and test_J?
#   4. Is the val/test agreement healthy (no overfit)?
#   5. What does SLURM's sacct say about the master training job?
#   6. What are the top/bottom tasks by val_J?
#   7. Final VERDICT: ready for analysis or something missing?
#
# Read-only. Never modifies, deletes, or kills anything.
#
# Usage:
#   bash scripts/slurm/audit_petroleum_training.sh
#   bash scripts/slurm/audit_petroleum_training.sh 3898499  # custom sacct master jobid
#   bash scripts/slurm/audit_petroleum_training.sh | tee results/slurm/petro_audit.log

set -uo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

# Default master training job ID; override with first arg if needed
MASTER_JID="${1:-3898499}"

RUNS_GLOB="results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/H_*/seed_*/integrator_exact/N_4/arch_adnn/summary.json"
EXPECTED_GP=50
EXPECTED_SEEDS=3
EXPECTED_TOTAL=$((EXPECTED_GP * EXPECTED_SEEDS))

echo "=============================================================================="
echo " PETROLEUM Q-MAX TRAINING AUDIT"
echo " Date: $(date)"
echo " Master training job ID (for sacct): ${MASTER_JID}"
echo " Expected: ${EXPECTED_GP} gp_idx x ${EXPECTED_SEEDS} seeds = ${EXPECTED_TOTAL} tasks"
echo "=============================================================================="

python3 - "${RUNS_GLOB}" "${EXPECTED_GP}" "${EXPECTED_SEEDS}" <<'PYEOF'
import json
import glob
import sys
import statistics

RUNS_GLOB = sys.argv[1]
EXPECTED_GP = int(sys.argv[2])
EXPECTED_SEEDS = int(sys.argv[3])
EXPECTED_TOTAL = EXPECTED_GP * EXPECTED_SEEDS

# ============================================================================
# 1. File inventory
# ============================================================================
files = sorted(glob.glob(RUNS_GLOB))
print()
print("=== 1. FILE INVENTORY ===")
print(f"Total summary.json files found: {len(files)} / {EXPECTED_TOTAL} expected")
if len(files) == EXPECTED_TOTAL:
    print("  STATUS: count matches expected")
elif len(files) < EXPECTED_TOTAL:
    print(f"  STATUS: SHORT by {EXPECTED_TOTAL - len(files)} files")
else:
    print(f"  STATUS: OVER by {len(files) - EXPECTED_TOTAL} files (possible stale leftovers)")

# ============================================================================
# 2. Per gp_idx coverage
# ============================================================================
by_gp = {}
for f in files:
    parts = f.split("/")
    gp = next(p.replace("petro_qm_gp", "") for p in parts if p.startswith("petro_qm_gp"))
    seed = next(p.replace("seed_", "") for p in parts if p.startswith("seed_"))
    by_gp.setdefault(gp, set()).add(seed)

expected_gp_ids = [f"{i:03d}" for i in range(EXPECTED_GP)]
expected_seed_ids = set(str(s) for s in range(EXPECTED_SEEDS))

missing_gps = [g for g in expected_gp_ids if g not in by_gp]
incomplete_gps = [
    (g, sorted(by_gp[g]), sorted(expected_seed_ids - by_gp[g]))
    for g in expected_gp_ids
    if g in by_gp and by_gp[g] != expected_seed_ids
]
extra_gps = [g for g in by_gp if g not in expected_gp_ids]

print()
print("=== 2. PER gp_idx COVERAGE ===")
if not missing_gps and not incomplete_gps and not extra_gps:
    print(f"  STATUS: all {EXPECTED_GP} gp_idx have all {EXPECTED_SEEDS} seeds")
else:
    if missing_gps:
        print(f"  MISSING gp_idx (zero summaries): {missing_gps}")
    if incomplete_gps:
        print(f"  INCOMPLETE gp_idx (some seeds missing):")
        for g, have, miss in incomplete_gps:
            print(f"    gp_{g}: have seeds {have}, MISSING seeds {miss}")
    if extra_gps:
        print(f"  EXTRA gp_idx (not in expected range 000-{EXPECTED_GP-1:03d}): {extra_gps}")

# ============================================================================
# 3. Summary content validation
# ============================================================================
print()
print("=== 3. SUMMARY CONTENT VALIDATION ===")
n_valid = 0
n_invalid = 0
invalid_files = []
val_js = []
test_js = []
records = []  # (gp, seed, val_J, test_J)

for f in files:
    try:
        d = json.load(open(f))
    except Exception as e:
        n_invalid += 1
        invalid_files.append((f, f"parse error: {e}"))
        continue

    # Tolerate either schema variant
    val_j = d.get("best_val_J", d.get("val_J"))
    test_j = d.get("test_J")
    if test_j is None and isinstance(d.get("test_metrics"), dict):
        test_j = d["test_metrics"].get("J")

    if val_j is None or test_j is None:
        n_invalid += 1
        reasons = []
        if val_j is None:
            reasons.append("no val_J/best_val_J")
        if test_j is None:
            reasons.append("no test_J")
        invalid_files.append((f, ", ".join(reasons)))
        continue

    n_valid += 1
    val_js.append(val_j)
    test_js.append(test_j)

    parts = f.split("/")
    gp = next(p.replace("petro_qm_gp", "") for p in parts if p.startswith("petro_qm_gp"))
    seed = next(p.replace("seed_", "") for p in parts if p.startswith("seed_"))
    records.append((gp, seed, val_j, test_j))

print(f"  Valid (val_J + test_J present): {n_valid} / {len(files)}")
if n_invalid:
    print(f"  INVALID: {n_invalid}")
    for f, reason in invalid_files[:10]:
        print(f"    {f}")
        print(f"      reason: {reason}")
    if len(invalid_files) > 10:
        print(f"    ... and {len(invalid_files) - 10} more")

# ============================================================================
# 4. val_J / test_J distributions
# ============================================================================
def fmt_stats(name, xs):
    if not xs:
        return f"  {name}: (no data)"
    xs = sorted(xs)
    n = len(xs)
    q1 = xs[n // 4]
    median = xs[n // 2]
    q3 = xs[3 * n // 4]
    mean = sum(xs) / n
    return (
        f"  {name}:  n={n}  min={xs[0]:+.6f}  Q1={q1:+.6f}  "
        f"median={median:+.6f}  Q3={q3:+.6f}  max={xs[-1]:+.6f}  mean={mean:+.6f}"
    )

print()
print("=== 4. val_J / test_J DISTRIBUTIONS ===")
print(fmt_stats("val_J ", val_js))
print(fmt_stats("test_J", test_js))

# ============================================================================
# 5. val vs test agreement (overfit check)
# ============================================================================
print()
print("=== 5. val/test AGREEMENT (overfit check) ===")
if records:
    diffs = [abs(v - t) for _, _, v, t in records]
    diffs_sorted = sorted(diffs)
    n = len(diffs_sorted)
    print(f"  |val - test|:  n={n}")
    print(f"    median: {diffs_sorted[n // 2]:.6f}")
    print(f"    max:    {diffs_sorted[-1]:.6f}")
    print(f"    mean:   {sum(diffs_sorted) / n:.6f}")
    if diffs_sorted[-1] < 0.01:
        print("  STATUS: val and test agree very closely (no overfit)")
    elif diffs_sorted[-1] < 0.05:
        print("  STATUS: small val/test gap (mild overfit)")
    else:
        n_large = sum(1 for d in diffs_sorted if d > 0.05)
        print(f"  STATUS: {n_large} task(s) with |val-test| > 0.05 (notable overfit)")
        worst = sorted(records, key=lambda r: abs(r[2] - r[3]), reverse=True)[:5]
        print("  Worst gap (top 5):")
        for gp, seed, v, t in worst:
            print(f"    gp_{gp} seed_{seed}: val={v:+.6f} test={t:+.6f} gap={abs(v - t):.6f}")

# ============================================================================
# 6. Top / bottom tasks by val_J
# ============================================================================
print()
print("=== 6. TOP / BOTTOM TASKS BY val_J ===")
records.sort(key=lambda r: r[2], reverse=True)
print("  TOP 10 (best val_J):")
for gp, seed, v, t in records[:10]:
    print(f"    gp_{gp} seed_{seed}: val={v:+.6f} test={t:+.6f}")
print("  BOTTOM 10 (worst val_J):")
for gp, seed, v, t in records[-10:]:
    print(f"    gp_{gp} seed_{seed}: val={v:+.6f} test={t:+.6f}")

# ============================================================================
# 7. VERDICT
# ============================================================================
print()
print("=" * 78)
print(" VERDICT")
print("=" * 78)

problems = []
if len(files) != EXPECTED_TOTAL:
    problems.append(f"file count {len(files)} != expected {EXPECTED_TOTAL}")
if missing_gps:
    problems.append(f"{len(missing_gps)} gp_idx missing entirely")
if incomplete_gps:
    problems.append(f"{len(incomplete_gps)} gp_idx incomplete (missing seeds)")
if extra_gps:
    problems.append(f"{len(extra_gps)} unexpected gp_idx (stale data?)")
if n_invalid:
    problems.append(f"{n_invalid} corrupt or incomplete summaries")

if not problems:
    print(f"  PETRO TRAINING COMPLETE: {n_valid}/{EXPECTED_TOTAL} valid summaries.")
    print(f"  val_J range: {min(val_js):+.6f} to {max(val_js):+.6f}")
    print(f"  Ready for downstream analysis.")
    exit_code = 0
else:
    print("  PROBLEMS FOUND:")
    for p in problems:
        print(f"    - {p}")
    print()
    print("  Petro training is NOT fully clean. Investigate the items above.")
    exit_code = 1

import sys as _sys
_sys.exit(exit_code)
PYEOF
PYTHON_RC=$?

# ============================================================================
# 8. SLURM record cross-check (separate from python so it always runs)
# ============================================================================
echo ""
echo "=== 8. SLURM sacct CROSS-CHECK ==="
sacct_states=$(sacct -j "${MASTER_JID}" --format=State -nXP 2>/dev/null \
    | grep -v '^$' | sort | uniq -c)

if [ -z "${sacct_states}" ]; then
    echo "  (sacct returned no records for ${MASTER_JID})"
else
    echo "  State distribution for job ${MASTER_JID}:"
    echo "${sacct_states}" | sed 's/^/    /'

    n_completed=$(echo "${sacct_states}" | awk '/COMPLETED/ {print $1}')
    : "${n_completed:=0}"
    if [ "${n_completed}" -eq "${EXPECTED_TOTAL}" ]; then
        echo "  STATUS: SLURM agrees - ${n_completed}/${EXPECTED_TOTAL} COMPLETED"
    else
        echo "  STATUS: SLURM shows ${n_completed} COMPLETED, expected ${EXPECTED_TOTAL}"
    fi
fi

echo ""
echo "=============================================================================="
echo " END OF AUDIT (python rc=${PYTHON_RC})"
echo "=============================================================================="

exit ${PYTHON_RC}
