#!/bin/bash
# auto_repair_equities_precompute.sh
#
# Single end-to-end orchestrator for the equities Q-MAX precompute pipeline.
# Audits the feature directory, classifies every (gp_idx, seed) task as
# OK / MISSING / CORRUPT, automatically deletes the corrupt directories,
# submits one parallel rerun job per task that needs redoing, and chains
# the training job behind all reruns with --dependency=afterok.
#
# Classification rules (a task is CORRUPT if ANY of):
#   - missing files compared to a known-good template task
#   - any file size differs from the template by more than +/- 10%
#   - mtime spread within the directory exceeds 30 minutes
#     (= files from two different runs in the same dir; this is exactly
#     what happened to gp_000 after 3898591/3904830 left mixed leftovers)
#   - pool_Z_fp32.npy fails to load via numpy.load(mmap_mode='r')
#   - pool_Z_fp32.npy has a (shape, dtype) signature different from template
#
# A task is MISSING if its expected H_tag directory has no files at all.
# A task is OK if it passes every check.
#
# Safety:
#   - Default mode is DRY RUN (prints plan, makes NO changes).
#   - --apply must be passed explicitly to delete and submit.
#   - SAFETY_DELETE_CAP refuses to proceed if more than N tasks would be
#     deleted (almost certainly a sign the template is wrong).
#   - The plan is printed BEFORE any destructive operation.
#   - Template selection deliberately avoids gp_000 (the historically
#     suspicious one) so it gets compared against, not used as the standard.
#
# Usage:
#   bash scripts/slurm/auto_repair_equities_precompute.sh             # DRY RUN
#   bash scripts/slurm/auto_repair_equities_precompute.sh --apply     # ACTUALLY repair
#   bash scripts/slurm/auto_repair_equities_precompute.sh --help      # show usage
#
# Prerequisites (already in the repo):
#   - config/equities_qmax_precompute_tasklist.txt   (from equities_qmax_setup.sbatch)
#   - scripts/slurm/equities_qmax_precompute_rerun.sbatch  (one-shot rerun sbatch)
#   - scripts/slurm/equities_qmax_train.sbatch       (training sbatch)

set -euo pipefail

# ----------------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------------
APPLY=0
case "${1:-}" in
    --apply)
        APPLY=1
        ;;
    --dry-run|"")
        APPLY=0
        ;;
    --help|-h)
        sed -n '2,40p' "$0"
        exit 0
        ;;
    *)
        echo "Unknown argument: $1"
        echo "Use --help for usage."
        exit 1
        ;;
esac

# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

TASKLIST="config/equities_qmax_precompute_tasklist.txt"
FEATURE_ROOT="results/equities/V_MA/features"
RERUN_SBATCH="scripts/slurm/equities_qmax_precompute_rerun.sbatch"
TRAIN_SBATCH="scripts/slurm/equities_qmax_train.sbatch"
SAFETY_DELETE_CAP=20

# Pre-flight: every required file must exist
missing_prereqs=0
for f in "$TASKLIST" "$RERUN_SBATCH" "$TRAIN_SBATCH"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: required file not found: $f"
        missing_prereqs=1
    fi
done
if [ ! -d "$FEATURE_ROOT" ]; then
    echo "ERROR: feature root not found: $FEATURE_ROOT"
    missing_prereqs=1
fi
[ $missing_prereqs -eq 1 ] && exit 2

# Activate venv if available so the numpy header check works.
if [ -f venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate || true
fi

# Tmp dir for plan JSON. Cleaned up on exit.
TMPDIR=$(mktemp -d)
trap 'rm -rf "$TMPDIR"' EXIT
PLAN_JSON="${TMPDIR}/plan.json"

echo "=============================================================================="
echo " AUTO-REPAIR equities Q-MAX precompute"
[ $APPLY -eq 1 ] && echo " Mode: APPLY (will delete + submit)" || echo " Mode: DRY RUN (no changes; pass --apply to commit)"
echo " Date: $(date)"
echo "=============================================================================="
echo ""

# ----------------------------------------------------------------------------
# Phase 1: audit & classify (python heredoc, dumps JSON to PLAN_JSON)
# ----------------------------------------------------------------------------
python3 - "$TASKLIST" "$FEATURE_ROOT" "$PLAN_JSON" <<'PYEOF'
import os
import sys
import json
from datetime import datetime
from stat import S_ISREG

TASKLIST, FEATURE_ROOT, PLAN_JSON = sys.argv[1], sys.argv[2], sys.argv[3]

SIZE_TOL = 0.10               # +/- 10% per file vs template
MTIME_SPREAD_LIMIT = 1800     # 30 minutes max spread within a task

try:
    import numpy as np
    NUMPY_OK = True
except Exception:
    NUMPY_OK = False


def h_tag(h):
    s = f"{h:.6f}".rstrip("0").rstrip(".")
    return "H_" + s.replace(".", "p")


def task_dir(idx, h, seed):
    return f"{FEATURE_ROOT}/eq_vma_qm_gp{idx}/tier_T2/level_L1/{h_tag(h)}/seed_{seed}/integrator_exact"


def list_files(d):
    out = {}
    if not os.path.isdir(d):
        return out
    try:
        for fname in os.listdir(d):
            fpath = os.path.join(d, fname)
            try:
                st = os.stat(fpath)
                if S_ISREG(st.st_mode):
                    out[fname] = (st.st_size, st.st_mtime)
            except OSError:
                continue
    except OSError:
        pass
    return out


def fmt_size(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


# --- Load expected (idx, h, seed) tuples ---
expected = []
with open(TASKLIST) as f:
    for line in f:
        parts = line.split()
        if len(parts) != 3:
            continue
        idx, h_str, seed = parts
        expected.append((idx, float(h_str), seed))

# --- Pick a template task (NOT gp_000; from the middle of the list) ---
candidates = [(i, h, s) for (i, h, s) in expected if i != "000"]
candidates.sort(key=lambda t: int(t[0]))
mid = len(candidates) // 2
order = candidates[mid:] + candidates[:mid]

template = None
for idx, h, seed in order:
    d = task_dir(idx, h, seed)
    files = list_files(d)
    if len(files) >= 5:  # template should have multiple files
        # also require: mtime spread is sane (not itself dirty)
        mtimes = [m for _, m in files.values()]
        if mtimes and (max(mtimes) - min(mtimes)) <= MTIME_SPREAD_LIMIT:
            template = (idx, h, seed, files)
            break

if template is None:
    print("FATAL: could not find any non-gp_000 task with a sane file inventory to use as template.", file=sys.stderr)
    sys.exit(2)

template_idx, template_h, template_seed, template_files = template
template_sig = {fname: sz for fname, (sz, _) in template_files.items()}
template_total = sum(template_sig.values())

template_pool_z_sig = None
if NUMPY_OK and "pool_Z_fp32.npy" in template_sig:
    try:
        arr = np.load(
            os.path.join(task_dir(template_idx, template_h, template_seed), "pool_Z_fp32.npy"),
            mmap_mode="r",
        )
        template_pool_z_sig = (tuple(arr.shape), str(arr.dtype))
    except Exception:
        pass

# --- Classify every task ---
results = {"ok": [], "missing": [], "corrupt": []}

for idx, h, seed in expected:
    d = task_dir(idx, h, seed)
    files = list_files(d)

    if not files:
        results["missing"].append({
            "idx": idx, "h": h, "seed": seed,
            "dir": d,
            "reason": "no files in expected H tag dir",
        })
        continue

    reasons = []

    # Inventory check
    missing_files = sorted(set(template_sig) - set(files))
    if missing_files:
        reasons.append(f"missing files: {missing_files}")

    # Size check
    for tname, tsize in template_sig.items():
        if tname in files:
            asize = files[tname][0]
            if tsize > 0 and abs(asize - tsize) / tsize > SIZE_TOL:
                pct = (asize / tsize - 1) * 100
                reasons.append(
                    f"{tname}: {fmt_size(asize)} vs template {fmt_size(tsize)} ({pct:+.1f}%)"
                )

    # mtime spread check
    mtimes = [m for _, m in files.values()]
    if mtimes:
        spread = max(mtimes) - min(mtimes)
        if spread > MTIME_SPREAD_LIMIT:
            oldest = datetime.fromtimestamp(min(mtimes)).strftime("%Y-%m-%d %H:%M")
            newest = datetime.fromtimestamp(max(mtimes)).strftime("%Y-%m-%d %H:%M")
            reasons.append(f"mtime spread {spread/60:.1f} min (oldest {oldest}, newest {newest})")

    # numpy header check
    if NUMPY_OK and template_pool_z_sig is not None:
        zpath = os.path.join(d, "pool_Z_fp32.npy")
        if os.path.isfile(zpath):
            try:
                arr = np.load(zpath, mmap_mode="r")
                sig = (tuple(arr.shape), str(arr.dtype))
                if sig != template_pool_z_sig:
                    reasons.append(f"pool_Z signature {sig} vs template {template_pool_z_sig}")
            except Exception as e:
                reasons.append(f"pool_Z numpy load error: {e}")

    if reasons:
        results["corrupt"].append({
            "idx": idx, "h": h, "seed": seed,
            "dir": d,
            "reasons": reasons,
        })
    else:
        results["ok"].append({"idx": idx, "h": h, "seed": seed})

# --- Print human-readable report ---
print(f"Template task: gp_{template_idx} seed_{template_seed}")
print(f"  files: {len(template_sig)}, total {fmt_size(template_total)}")
if template_pool_z_sig is not None:
    print(f"  pool_Z signature: shape={template_pool_z_sig[0]} dtype={template_pool_z_sig[1]}")
elif NUMPY_OK:
    print("  pool_Z signature: <numpy load failed>")
else:
    print("  pool_Z signature: <numpy not available, header check skipped>")
print()

print(f"OK:      {len(results['ok'])}")
print(f"MISSING: {len(results['missing'])}")
print(f"CORRUPT: {len(results['corrupt'])}")
print()

if results["missing"]:
    print("MISSING tasks:")
    for r in results["missing"]:
        print(f"  gp_{r['idx']} seed_{r['seed']}: {r['reason']}")
    print()

if results["corrupt"]:
    print("CORRUPT tasks (will be DELETED and re-run):")
    for r in results["corrupt"]:
        print(f"  gp_{r['idx']} seed_{r['seed']}:")
        for reason in r["reasons"]:
            print(f"    - {reason}")
        print(f"    dir: {r['dir']}")
    print()

# --- Save plan as JSON for the bash side ---
with open(PLAN_JSON, "w") as f:
    json.dump({
        "template": {"idx": template_idx, "seed": template_seed},
        "ok": results["ok"],
        "missing": results["missing"],
        "corrupt": results["corrupt"],
    }, f)
PYEOF

# ----------------------------------------------------------------------------
# Read counts from the plan
# ----------------------------------------------------------------------------
N_OK=$(python3 -c "import json; print(len(json.load(open('${PLAN_JSON}'))['ok']))")
N_MISSING=$(python3 -c "import json; print(len(json.load(open('${PLAN_JSON}'))['missing']))")
N_CORRUPT=$(python3 -c "import json; print(len(json.load(open('${PLAN_JSON}'))['corrupt']))")
N_TOREDO=$(( N_MISSING + N_CORRUPT ))

echo "=============================================================================="
echo " PLAN"
echo "=============================================================================="
echo "  OK:           ${N_OK} tasks"
echo "  MISSING:      ${N_MISSING} tasks (will be submitted)"
echo "  CORRUPT:      ${N_CORRUPT} tasks (will be DELETED and re-submitted)"
echo "  Total reruns: ${N_TOREDO} tasks"
echo ""

# ----------------------------------------------------------------------------
# Edge case: nothing to do
# ----------------------------------------------------------------------------
if [ "$N_TOREDO" -eq 0 ]; then
    echo "Nothing to repair. All ${N_OK} tasks are clean."
    if [ $APPLY -eq 1 ]; then
        echo "Submitting training job directly (no precompute dependency)..."
        JOB_TRAIN=$(sbatch --parsable "${TRAIN_SBATCH}")
        echo "Training submitted: ${JOB_TRAIN}"
        echo ""
        echo "Reminder: scancel any leftover DependencyNeverSatisfied jobs:"
        echo "  squeue -u \$USER"
    else
        echo "(dry run) would submit: sbatch ${TRAIN_SBATCH}"
        echo ""
        echo "To actually submit, re-run with --apply"
    fi
    exit 0
fi

# ----------------------------------------------------------------------------
# Safety cap
# ----------------------------------------------------------------------------
if [ "$N_CORRUPT" -gt "$SAFETY_DELETE_CAP" ]; then
    echo "ABORT: ${N_CORRUPT} corrupt tasks exceeds safety cap of ${SAFETY_DELETE_CAP}."
    echo "If this is intentional, edit SAFETY_DELETE_CAP at the top of this script."
    exit 1
fi

# ----------------------------------------------------------------------------
# Dry run exit
# ----------------------------------------------------------------------------
if [ $APPLY -eq 0 ]; then
    echo "DRY RUN -- no changes made."
    echo ""
    echo "To actually repair, run:"
    echo "  bash scripts/slurm/auto_repair_equities_precompute.sh --apply"
    exit 0
fi

# ----------------------------------------------------------------------------
# APPLY mode: delete corrupt dirs, submit reruns, chain training
# ----------------------------------------------------------------------------
echo "APPLY mode -- making changes."
echo ""

# Step 1: delete corrupt dirs (if any)
if [ "$N_CORRUPT" -gt 0 ]; then
    echo "[1/3] Deleting ${N_CORRUPT} corrupt directories..."
    python3 - "$PLAN_JSON" <<'PYEOF'
import json
import sys
import shutil
import os
plan = json.load(open(sys.argv[1]))
for r in plan["corrupt"]:
    d = r["dir"]
    if os.path.isdir(d):
        print(f"  rm -rf {d}")
        shutil.rmtree(d)
    else:
        print(f"  (already gone) {d}")
PYEOF
    echo ""
fi

# Step 2: submit one parallel rerun job per (missing + corrupt) task.
# Python prints the colon-separated dependency list to stdout, status to stderr.
echo "[2/3] Submitting ${N_TOREDO} parallel rerun jobs..."
DEP_LIST=$(python3 - "$PLAN_JSON" "$RERUN_SBATCH" <<'PYEOF'
import json
import sys
import subprocess

plan = json.load(open(sys.argv[1]))
rerun_sbatch = sys.argv[2]
job_ids = []
# Stagger the start times by 45 s per job using --begin=now+N. This is the
# Option C defense against the same-node python startup race: even if SLURM
# bin-packs multiple reruns onto one node, their python startups are spaced
# 45 s apart and never collide on the numpy/iisignature import race window.
# Combined with PYTHONDONTWRITEBYTECODE=1 inside the sbatch (Option A) this
# makes --exclusive unnecessary.
STAGGER_SECONDS = 45
job_index = 0
for kind in ("missing", "corrupt"):
    for r in plan[kind]:
        idx = r["idx"]
        h = r["h"]
        seed = r["seed"]
        begin_offset = job_index * STAGGER_SECONDS
        job_index += 1
        cmd = [
            "sbatch", "--parsable",
            f"--job-name=eqr-gp{idx}-s{seed}",
            f"--begin=now+{begin_offset}",
            f"--export=ALL,IDX={idx},H={h:.6f},SEED={seed}",
            rerun_sbatch,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"  ERROR submitting gp_{idx} seed_{seed}: {e.stderr.strip()}", file=sys.stderr)
            sys.exit(3)
        job_id = result.stdout.strip()
        job_ids.append(job_id)
        print(f"  gp_{idx} seed_{seed}  ->  job {job_id}  (begin=now+{begin_offset}s)", file=sys.stderr)
print(":".join(job_ids))
PYEOF
)
echo ""

if [ -z "$DEP_LIST" ]; then
    echo "ERROR: no rerun jobs were submitted. Aborting before training."
    exit 3
fi
echo "Dependency list: afterok:${DEP_LIST}"
echo ""

# Step 3: chain the training job
echo "[3/3] Submitting training job with --dependency=afterok:${DEP_LIST}..."
JOB_TRAIN=$(sbatch --parsable --dependency=afterok:${DEP_LIST} "${TRAIN_SBATCH}")
echo "Training submitted: ${JOB_TRAIN}"
echo "  (starts after all ${N_TOREDO} rerun jobs complete successfully)"
echo ""

echo "=============================================================================="
echo " DONE"
echo "=============================================================================="
echo "  Deleted:    ${N_CORRUPT} corrupt directories"
echo "  Submitted:  ${N_TOREDO} parallel precompute reruns"
echo "  Training:   job ${JOB_TRAIN} (depends on all reruns)"
echo ""
echo "Monitor: squeue -u \$USER"
echo ""
echo "Reminder: scancel any leftover DependencyNeverSatisfied jobs (e.g. 3904831):"
echo "  scancel 3904831"
