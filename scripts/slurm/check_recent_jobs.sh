#!/bin/bash
# check_recent_jobs.sh — Show the 20 most recent SLURM jobs with status,
# and for any FAILED/TIMEOUT/OOM jobs, print the tail of their .out/.err files.
#
# Usage:  bash scripts/slurm/check_recent_jobs.sh
#         bash scripts/slurm/check_recent_jobs.sh 50   # override count

set -euo pipefail

N="${1:-20}"
SLURM_DIR="results/slurm"
USER="$(whoami)"
TAIL_LINES=30          # how many lines to show from failed job logs
SEP="────────────────────────────────────────────────────────"

# ── 1. Query sacct for the N most recent jobs ──────────────────────────────
echo "Querying last ${N} jobs for user ${USER} ..."
echo ""

# We pull a parseable format first (pipe-delimited), then pretty-print.
RAW=$(sacct -u "${USER}" \
      --format=JobID%25,JobName%35,State%18,ExitCode%8,Elapsed%12,MaxRSS%12,End%22 \
      --noheader --parsable2 \
      -S 2026-04-01 \
    | grep -v '\.batch' \
    | grep -v '\.extern' \
    | tail -"${N}")

if [ -z "${RAW}" ]; then
    echo "No jobs found."
    exit 0
fi

# ── 2. Pretty-print the table ──────────────────────────────────────────────
printf "%-25s %-35s %-18s %-8s %-12s %-12s %-22s\n" \
       "JobID" "JobName" "State" "Exit" "Elapsed" "MaxRSS" "End"
echo "${SEP}${SEP}"

echo "${RAW}" | while IFS='|' read -r jobid name state exit_code elapsed maxrss end_time; do
    printf "%-25s %-35s %-18s %-8s %-12s %-12s %-22s\n" \
           "${jobid}" "${name}" "${state}" "${exit_code}" "${elapsed}" "${maxrss}" "${end_time}"
done

# ── 3. For failed jobs, find and print their log files ─────────────────────
FAILED_JOBS=$(echo "${RAW}" | while IFS='|' read -r jobid name state exit_code elapsed maxrss end_time; do
    case "${state}" in
        COMPLETED) ;;   # skip
        RUNNING|PENDING|REQUEUED) ;;  # skip active
        *)  # FAILED, TIMEOUT, OUT_OF_MEMORY, CANCELLED, NODE_FAIL, etc.
            echo "${jobid}|${name}|${state}|${exit_code}"
            ;;
    esac
done)

if [ -z "${FAILED_JOBS}" ]; then
    echo ""
    echo "All ${N} jobs completed successfully."
    exit 0
fi

N_FAILED=$(echo "${FAILED_JOBS}" | wc -l)
echo ""
echo "Found ${N_FAILED} non-successful job(s). Checking logs..."
echo ""

echo "${FAILED_JOBS}" | while IFS='|' read -r jobid name state exit_code; do
    echo "${SEP}"
    echo "JOB: ${jobid}  NAME: ${name}  STATE: ${state}  EXIT: ${exit_code}"
    echo "${SEP}"

    # Strip array task suffix for finding files:
    #   "3947900_5" -> base=3947900, task=5  (array)
    #   "3947900"   -> base=3947900, task="" (non-array)
    base_id="${jobid%%_*}"
    task_id=""
    if [[ "${jobid}" == *_* ]]; then
        task_id="${jobid#*_}"
    fi

    # Search for matching .out and .err files
    out_files=()
    err_files=()

    if [ -d "${SLURM_DIR}" ]; then
        if [ -n "${task_id}" ]; then
            # Array job: look for *_BASEID_TASKID.{out,err}
            mapfile -t out_files < <(find "${SLURM_DIR}" -name "*_${base_id}_${task_id}.out" 2>/dev/null)
            mapfile -t err_files < <(find "${SLURM_DIR}" -name "*_${base_id}_${task_id}.err" 2>/dev/null)
            # Also try *_JOBID.{out,err} (some scripts use %j which gives BASEID_TASKID)
            if [ ${#out_files[@]} -eq 0 ]; then
                mapfile -t out_files < <(find "${SLURM_DIR}" -name "*_${jobid}.out" 2>/dev/null)
                mapfile -t err_files < <(find "${SLURM_DIR}" -name "*_${jobid}.err" 2>/dev/null)
            fi
        else
            # Non-array job: look for *_JOBID.{out,err}
            mapfile -t out_files < <(find "${SLURM_DIR}" -name "*_${base_id}.out" 2>/dev/null)
            mapfile -t err_files < <(find "${SLURM_DIR}" -name "*_${base_id}.err" 2>/dev/null)
        fi
    fi

    # Print .err file (most useful for failures)
    if [ ${#err_files[@]} -gt 0 ]; then
        for f in "${err_files[@]}"; do
            size=$(stat --format=%s "${f}" 2>/dev/null || echo "0")
            if [ "${size}" -gt 0 ]; then
                echo ""
                echo "  ERR: ${f} (${size} bytes)"
                echo "  --- last ${TAIL_LINES} lines ---"
                tail -"${TAIL_LINES}" "${f}" | sed 's/^/  | /'
            else
                echo "  ERR: ${f} (empty)"
            fi
        done
    else
        echo "  ERR: (no .err file found in ${SLURM_DIR})"
    fi

    # Print .out file tail
    if [ ${#out_files[@]} -gt 0 ]; then
        for f in "${out_files[@]}"; do
            size=$(stat --format=%s "${f}" 2>/dev/null || echo "0")
            if [ "${size}" -gt 0 ]; then
                echo ""
                echo "  OUT: ${f} (${size} bytes)"
                echo "  --- last ${TAIL_LINES} lines ---"
                tail -"${TAIL_LINES}" "${f}" | sed 's/^/  | /'
            else
                echo "  OUT: ${f} (empty)"
            fi
        done
    else
        echo "  OUT: (no .out file found in ${SLURM_DIR})"
    fi

    echo ""
done

echo "${SEP}"
echo "Done. Checked ${N_FAILED} failed/timed-out job(s)."
