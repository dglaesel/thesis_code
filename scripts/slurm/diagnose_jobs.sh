#!/bin/bash
# diagnose_jobs.sh
#
# Comprehensive read-only diagnostic for currently-running SLURM jobs in this
# project. The killer feature is the "two snapshots 30s apart" delta: if the
# .out file is the same size after 30 seconds AND no python progress lines
# have been written, the job is hanging (regardless of what SLURM thinks).
#
# Auto-detects RUNNING jobs by name pattern:
#   - eqr-gp*    -> equities Q-MAX precompute reruns
#   - t1-lstm    -> LSTM Tier 1 array tasks
#   - t2-lstm    -> LSTM Tier 2 array tasks
#
# Optionally takes job IDs as positional arguments to override auto-detection.
#
# Per job, the script reports:
#   - state, elapsed wall, node assignment
#   - .out file size (twice, 30s apart) + growth delta
#   - .out file last 5 lines
#   - .err file size and tail (if non-empty)
#   - sstat live CPU + memory (if available)
#   - job-type-specific progress markers:
#       eqr-gp* : count of "[phase2_precompute]" lines (= past python startup)
#       t*-lstm : count of "ep=" lines (= epochs reached)
#   - VERDICT: HEALTHY / HANGING / SUSPECT / UNCERTAIN / NO_OUTPUT
#
# Read-only. Never modifies, deletes, or kills anything.
#
# Usage:
#   bash scripts/slurm/diagnose_jobs.sh                    # auto-detect
#   bash scripts/slurm/diagnose_jobs.sh 3906618 3906619    # explicit list
#   bash scripts/slurm/diagnose_jobs.sh | tee /tmp/diag.log

set -uo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"

# ----------------------------------------------------------------------------
# Job detection
# ----------------------------------------------------------------------------
declare -a JOBS_JID
declare -a JOBS_JNAME

if [ $# -gt 0 ]; then
    # User-provided list — get names from squeue
    for jid in "$@"; do
        jname=$(squeue -j "$jid" -h --format="%j" 2>/dev/null)
        if [ -n "$jname" ]; then
            JOBS_JID+=("$jid")
            JOBS_JNAME+=("$jname")
        else
            echo "WARNING: job ${jid} not found in queue, skipping"
        fi
    done
else
    while IFS= read -r line; do
        jid=$(echo "$line" | awk '{print $1}')
        jname=$(echo "$line" | awk '{print $2}')
        case "$jname" in
            eqr-gp*|t1-lstm|t2-lstm)
                JOBS_JID+=("$jid")
                JOBS_JNAME+=("$jname")
                ;;
        esac
    done < <(squeue -u "$USER" --states=R --format="%i %j" -h)
fi

N=${#JOBS_JID[@]}
echo "=============================================================================="
echo " JOB DIAGNOSTIC  $(date)"
echo " Watching ${N} running job(s)"
echo "=============================================================================="

if [ "$N" -eq 0 ]; then
    echo "No matching RUNNING jobs found."
    exit 0
fi

echo ""
echo "Jobs to diagnose:"
for i in "${!JOBS_JID[@]}"; do
    echo "  ${JOBS_JID[$i]}  ${JOBS_JNAME[$i]}"
done

# ----------------------------------------------------------------------------
# Helper: map (jid, jname) -> .out file path
# ----------------------------------------------------------------------------
get_outfile() {
    local jid=$1
    local jname=$2
    case "$jname" in
        eqr-gp*) echo "results/slurm/eqm_pre_rerun_${jid}.out" ;;
        t1-lstm) echo "results/slurm/lstm_t1_${jid}.out" ;;
        t2-lstm) echo "results/slurm/lstm_t2_${jid}.out" ;;
        *)       echo "" ;;
    esac
}

# Helper: convert HH:MM:SS or MM:SS or SS to total seconds
to_seconds() {
    local t=$1
    python3 -c "
t = '${t}'
# strip days prefix if any (e.g. '1-02:03:04')
if '-' in t:
    days, t = t.split('-', 1)
    days = int(days)
else:
    days = 0
parts = [int(p) for p in t.split(':')]
if len(parts) == 3:
    print(days*86400 + parts[0]*3600 + parts[1]*60 + parts[2])
elif len(parts) == 2:
    print(days*86400 + parts[0]*60 + parts[1])
else:
    print(days*86400 + parts[0])
" 2>/dev/null || echo 0
}

# ----------------------------------------------------------------------------
# Snapshot 1
# ----------------------------------------------------------------------------
echo ""
echo "------------------------------------------------------------------------------"
echo " Taking snapshot 1 of all .out files..."
echo "------------------------------------------------------------------------------"
declare -a SIZE_T0
declare -a LASTLINE_T0
for i in "${!JOBS_JID[@]}"; do
    jid=${JOBS_JID[$i]}
    jname=${JOBS_JNAME[$i]}
    out=$(get_outfile "$jid" "$jname")
    if [ -n "$out" ] && [ -f "$out" ]; then
        SIZE_T0+=("$(stat -c '%s' "$out" 2>/dev/null || echo -1)")
        LASTLINE_T0+=("$(tail -1 "$out" 2>/dev/null || echo '')")
    else
        SIZE_T0+=("-1")
        LASTLINE_T0+=("(no out file)")
    fi
done

echo "Sleeping 30 seconds to detect progress..."
sleep 30

echo "Taking snapshot 2..."
declare -a SIZE_T30
declare -a LASTLINE_T30
for i in "${!JOBS_JID[@]}"; do
    jid=${JOBS_JID[$i]}
    jname=${JOBS_JNAME[$i]}
    out=$(get_outfile "$jid" "$jname")
    if [ -n "$out" ] && [ -f "$out" ]; then
        SIZE_T30+=("$(stat -c '%s' "$out" 2>/dev/null || echo -1)")
        LASTLINE_T30+=("$(tail -1 "$out" 2>/dev/null || echo '')")
    else
        SIZE_T30+=("-1")
        LASTLINE_T30+=("(no out file)")
    fi
done

# ----------------------------------------------------------------------------
# Per-job report
# ----------------------------------------------------------------------------
declare -a VERDICTS

for i in "${!JOBS_JID[@]}"; do
    jid=${JOBS_JID[$i]}
    jname=${JOBS_JNAME[$i]}

    echo ""
    echo "=============================================================================="
    echo " JOB ${jid}  (${jname})"
    echo "=============================================================================="

    # ---- live squeue info ----
    sq=$(squeue -j "$jid" -h -o "%T %M %R %B %C %m" 2>/dev/null)
    if [ -z "$sq" ]; then
        echo "  (job no longer in queue — finished or cancelled)"
        VERDICTS+=("GONE")
        continue
    fi
    state=$(echo "$sq"  | awk '{print $1}')
    elapsed=$(echo "$sq" | awk '{print $2}')
    reason=$(echo "$sq" | awk '{print $3}')
    nodes=$(echo "$sq"  | awk '{print $4}')
    cpus=$(echo "$sq"   | awk '{print $5}')
    mem=$(echo "$sq"    | awk '{print $6}')
    echo "  state:      ${state}"
    echo "  elapsed:    ${elapsed}"
    echo "  node:       ${nodes}"
    echo "  cpus:       ${cpus}"
    echo "  mem_alloc:  ${mem}"

    # ---- .out file ----
    out=$(get_outfile "$jid" "$jname")
    echo "  out_file:   ${out}"
    if [ -z "$out" ] || [ ! -f "$out" ]; then
        echo "  out:        (file does not exist yet)"
        VERDICTS+=("NO_OUTPUT")
        continue
    fi

    s0=${SIZE_T0[$i]}
    s30=${SIZE_T30[$i]}
    delta=$((s30 - s0))
    nlines=$(wc -l < "$out" 2>/dev/null || echo 0)
    echo "  out_size:   ${s30} bytes (${nlines} lines)"
    echo "  size_t0:    ${s0} bytes"
    echo "  size_t30:   ${s30} bytes"
    if [ "$delta" -gt 0 ]; then
        echo "  delta_30s:  +${delta} bytes  (file is being written)"
    else
        echo "  delta_30s:  ${delta} bytes  (no change in 30s)"
    fi

    echo "  last 5 lines of out:"
    tail -5 "$out" 2>/dev/null | sed 's/^/    /'

    # ---- .err file ----
    err="${out%.out}.err"
    if [ -f "$err" ]; then
        esize=$(stat -c '%s' "$err" 2>/dev/null || echo 0)
        if [ "$esize" -gt 0 ]; then
            echo "  err_size:   ${esize} bytes"
            echo "  last err lines:"
            tail -5 "$err" 2>/dev/null | sed 's/^/    /'
        else
            echo "  err:        empty"
        fi
    fi

    # ---- live sstat (best-effort; sstat is finicky) ----
    sstat_line=$(sstat -j "$jid" --format=AveCPU,MaxRSS -n -P 2>/dev/null | head -1)
    if [ -n "$sstat_line" ]; then
        avecpu=$(echo "$sstat_line" | awk -F'|' '{print $1}')
        maxrss=$(echo "$sstat_line" | awk -F'|' '{print $2}')
        echo "  sstat_avecpu: ${avecpu:-?}"
        echo "  sstat_maxrss: ${maxrss:-?}"
    fi

    # ---- job-type-specific verdict ----
    case "$jname" in
        eqr-gp*)
            past_startup=$(grep -c '^\[phase2_precompute\]' "$out" 2>/dev/null || echo 0)
            past_startup=${past_startup//[^0-9]/}  # strip newlines
            echo "  past_startup: ${past_startup} python progress lines"
            if [ "${past_startup:-0}" -gt 0 ]; then
                last_progress=$(grep '^\[phase2_precompute\]' "$out" | tail -1)
                echo "  last_progress: ${last_progress}"
            fi

            elapsed_sec=$(to_seconds "$elapsed")
            if [ "${past_startup:-0}" -eq 0 ] && [ "$delta" -le 0 ] && [ "$elapsed_sec" -gt 120 ]; then
                echo "  VERDICT:    HANGING"
                echo "             (no python output AND no growth in 30s AND wall>2min)"
                echo "             This is the SAME signature as the 3904830 hang."
                VERDICTS+=("HANG")
            elif [ "${past_startup:-0}" -gt 0 ] || [ "$delta" -gt 0 ]; then
                echo "  VERDICT:    HEALTHY"
                VERDICTS+=("OK")
            else
                echo "  VERDICT:    UNCERTAIN (just started; re-check in 1-2 min)"
                VERDICTS+=("UNCERTAIN")
            fi
            ;;

        t1-lstm|t2-lstm)
            ep_count=$(grep -c 'ep=' "$out" 2>/dev/null || echo 0)
            ep_count=${ep_count//[^0-9]/}
            echo "  epochs_logged: ${ep_count}"
            if [ "${ep_count:-0}" -gt 0 ]; then
                last_ep=$(grep 'ep=' "$out" | tail -1)
                echo "  last_epoch:   ${last_ep}"
            fi

            elapsed_sec=$(to_seconds "$elapsed")
            HEALTHY_MAX_SEC=14400  # 4h (max observed healthy: ~3h05)

            if [ "$elapsed_sec" -gt "$HEALTHY_MAX_SEC" ] && [ "$delta" -le 0 ]; then
                echo "  VERDICT:    SUSPECT"
                echo "             (>4h wall AND no .out growth in 30s; max healthy ~3h05)"
                VERDICTS+=("SUSPECT")
            elif [ "$delta" -gt 0 ] || [ "${ep_count:-0}" -gt 0 ]; then
                echo "  VERDICT:    HEALTHY"
                VERDICTS+=("OK")
            elif [ "$elapsed_sec" -lt 300 ]; then
                echo "  VERDICT:    UNCERTAIN (just started)"
                VERDICTS+=("UNCERTAIN")
            else
                echo "  VERDICT:    SUSPECT (no epochs logged AND no growth)"
                VERDICTS+=("SUSPECT")
            fi
            ;;

        *)
            VERDICTS+=("UNKNOWN")
            ;;
    esac
done

# ----------------------------------------------------------------------------
# Cluster co-location summary (which jobs share a node)
# ----------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo " NODE CO-LOCATION"
echo "=============================================================================="
declare -A NODE_JOBS
for i in "${!JOBS_JID[@]}"; do
    jid=${JOBS_JID[$i]}
    n=$(squeue -j "$jid" -h -o "%B" 2>/dev/null)
    [ -z "$n" ] && continue
    if [ -z "${NODE_JOBS[$n]:-}" ]; then
        NODE_JOBS[$n]="$jid"
    else
        NODE_JOBS[$n]="${NODE_JOBS[$n]} $jid"
    fi
done
for n in "${!NODE_JOBS[@]}"; do
    cnt=$(echo "${NODE_JOBS[$n]}" | wc -w)
    echo "  ${n}:  ${cnt} job(s) -> ${NODE_JOBS[$n]}"
done

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
echo ""
echo "=============================================================================="
echo " SUMMARY"
echo "=============================================================================="
n_ok=0; n_hang=0; n_suspect=0; n_uncertain=0; n_no_output=0; n_gone=0; n_unknown=0
for v in "${VERDICTS[@]}"; do
    case "$v" in
        OK)         n_ok=$((n_ok + 1)) ;;
        HANG)       n_hang=$((n_hang + 1)) ;;
        SUSPECT)    n_suspect=$((n_suspect + 1)) ;;
        UNCERTAIN)  n_uncertain=$((n_uncertain + 1)) ;;
        NO_OUTPUT)  n_no_output=$((n_no_output + 1)) ;;
        GONE)       n_gone=$((n_gone + 1)) ;;
        UNKNOWN)    n_unknown=$((n_unknown + 1)) ;;
    esac
done
echo "  HEALTHY:    ${n_ok}"
echo "  HANGING:    ${n_hang}"
echo "  SUSPECT:    ${n_suspect}"
echo "  UNCERTAIN:  ${n_uncertain}"
echo "  NO_OUTPUT:  ${n_no_output}"
echo "  GONE:       ${n_gone}"
echo "  UNKNOWN:    ${n_unknown}"
echo ""

if [ "$n_hang" -gt 0 ]; then
    echo "ACTION: ${n_hang} job(s) are hanging."
    echo "  scancel them and resubmit with stronger node-isolation"
    echo "  (e.g. add --exclusive to the rerun sbatch)."
fi
if [ "$n_suspect" -gt 0 ]; then
    echo "REVIEW: ${n_suspect} job(s) are over expected wall and not progressing."
    echo "  Inspect their .out files manually before deciding."
fi
if [ "$n_hang" -eq 0 ] && [ "$n_suspect" -eq 0 ]; then
    echo "All ${N} watched jobs look fine (or just need more time)."
fi
