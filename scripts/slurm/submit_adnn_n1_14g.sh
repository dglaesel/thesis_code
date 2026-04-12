#!/bin/bash
# Submit T2 adnn N=1 with 14G. One command.
# Usage: bash scripts/slurm/submit_adnn_n1_14g.sh

sbatch --export=ALL,RUN_ID=20260301_141024,N=1,TASKLIST=config/t2_adnn_rerun_tasklist.txt \
    --array=0-24%150 --exclude=uc3n001 \
    --time=06:00:00 --mem=14G \
    scripts/slurm/phase2_tier2_train_adnn_array_04032026.sbatch
