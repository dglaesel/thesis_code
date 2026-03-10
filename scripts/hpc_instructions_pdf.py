#!/usr/bin/env python3
"""Generate a detailed step-by-step PDF with HPC submission instructions."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path


def add_title_bar(ax, title, fig):
    """Add a coloured title bar at the top of the page."""
    ax.add_patch(plt.Rectangle((0, 0.93), 1, 0.07,
                                transform=ax.transAxes,
                                facecolor='#2c3e50', edgecolor='none'))
    ax.text(0.5, 0.965, title,
            transform=ax.transAxes, fontsize=14, fontweight='bold',
            color='white', ha='center', va='center',
            fontfamily='monospace')


def add_body(ax, text, top=0.90):
    """Add monospace body text to the page."""
    ax.text(0.04, top, text,
            transform=ax.transAxes, fontsize=7.8,
            fontfamily='monospace', verticalalignment='top',
            linespacing=1.45, color='#1a1a1a')


def new_page(pdf):
    """Create a new blank page with no axes."""
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    return fig, ax


def main():
    out_dir = Path(r"C:\Users\danie\Documents\Dateien_Lenovo\thesis_claude\empiricalstudy_clean\results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hpc_instructions.pdf"

    with PdfPages(str(out_path)) as pdf:

        # ── Page 1 ──────────────────────────────────────────────────────
        fig, ax = new_page(pdf)
        add_title_bar(ax, "Step 1 \u2014 Git Push (Local Machine)", fig)
        add_body(ax, """\
Working directory:
  C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\empiricalstudy_clean

Commands:
  cd C:\\Users\\danie\\Documents\\Dateien_Lenovo\\thesis_claude\\empiricalstudy_clean
  git add .
  git commit -m "Add screening + pipeline scripts for petroleum/equities/crypto"
  git push


What this uploads (32 files):
  \u2022 14 Python scripts      (scripts/*.py)
  \u2022 16 SLURM scripts       (scripts/slurm/*.sbatch + upload_all.sh)
  \u2022  1 audit report         (results/crypto/audit_report.md)
  \u2022  1 .gitignore update


What is NOT uploaded (gitignored):
  \u2022 data/          (equity CSVs, crypto parquet \u2014 use scp instead)
  \u2022 results/       (except audit_report.md)
  \u2022 venv/, __pycache__, logs, etc.


\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

NOTE:  If you have uncommitted changes, review them first with
       git status   and   git diff
       to make sure nothing sensitive is staged.""")
        pdf.savefig(fig)
        plt.close(fig)

        # ── Page 2 ──────────────────────────────────────────────────────
        fig, ax = new_page(pdf)
        add_title_bar(ax, "Step 2 \u2014 SSH + Git Pull + SCP Data", fig)
        add_body(ax, """\
Connect to HPC:
  ssh ma_dglaesel@uc3.scc.kit.edu
  cd /pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical
  git pull


Then open a NEW local terminal (keep HPC terminal open)
and run from empiricalstudy_clean/:

Option A \u2014 Upload helper (recommended):
  bash scripts/slurm/upload_all.sh --data-only

  This uploads:
    data/equities/          (~640K)   7 pairs, daily Yahoo CSVs
    data/crypto/raw/        (~171M)   Binance 5-min kline CSVs
    data/crypto/processed/  (~152M)   prepared parquet + funding + RV

  This SKIPS:
    data/historical/raw/              petroleum 1-min CSVs already on HPC


Option B \u2014 Manual scp:
  WS=ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/\\
      ma_dglaesel-thesis/thesis-empirical

  scp -r data/equities/         ${{WS}}/data/equities/
  scp -r data/crypto/processed/ ${{WS}}/data/crypto/processed/
  scp -r data/crypto/raw/       ${{WS}}/data/crypto/raw/


Verify on HPC:
  ls data/equities/XLE_VDE/daily.csv              # should exist
  ls data/crypto/processed/SOL_ETH/bars_5m.parquet # should exist
  ls data/historical/raw/HO_1m.csv                 # already there""")
        pdf.savefig(fig)
        plt.close(fig)

        # ── Page 3 ──────────────────────────────────────────────────────
        fig, ax = new_page(pdf)
        add_title_bar(ax, "Step 3 \u2014 Submit Jobs on HPC", fig)
        add_body(ax, """\
All three jobs are INDEPENDENT \u2014 submit all at once.
Go back to your HPC terminal:

  cd /pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical


  # Job 1: Petroleum adjusted pipeline (~4h walltime)
  # Runs: ratio adjust \u2192 aggregate \u2192 verify \u2192 calibrate
  #        \u2192 backtest_v2 \u2192 grid \u2192 seasonal coint
  sbatch scripts/slurm/petroleum_adjusted_full_pipeline.sbatch


  # Job 2: Equities screening (~15min walltime)
  # Runs: transaction costs \u2192 screening battery (7 pairs) \u2192 PDF report
  sbatch scripts/slurm/equities_screening.sbatch


  # Job 3: Crypto pipeline (~2h walltime)
  # Runs: prepare \u2192 calibrate \u2192 cointegration \u2192 backtest
  sbatch scripts/slurm/crypto_pipeline.sbatch


Monitor progress:
  squeue -u ma_dglaesel

Check logs (while running):
  tail -f results/slurm/petro_adj_pipe_*.out
  tail -f results/slurm/eq_screen_*.out
  tail -f results/slurm/crypto_pipe_*.out


\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

TIP:  All sbatch scripts are self-contained. No environment
      variables need to be set manually before submission.""")
        pdf.savefig(fig)
        plt.close(fig)

        # ── Page 4 ──────────────────────────────────────────────────────
        fig, ax = new_page(pdf)
        add_title_bar(ax, "Step 4 \u2014 Download Results", fig)
        add_body(ax, """\
Each job auto-tars results and prints an scp download command.
Check the .out log for the scp line.

Expected tar files:

  1. results/historical_adjusted/petroleum_adjusted_results.tar.gz
     Contains: adjusted data, calibrations, backtest_v2, grid,
               seasonal cointegration, plots
     \u2192 Review verification plots  (STOP 2)
     \u2192 Review grid comparison     (STOP 4)

  2. results/equities/equities_screening_results.tar.gz
     Contains: 7x screening_results.json,
               transaction_cost_analysis.json,
               screening_report.pdf, screening_report.md
     \u2192 Review PDF, select pairs   (STOP 1)

  3. results/crypto/crypto_pipeline_results.tar.gz
     Contains: calibrations, cointegration results,
               backtest metrics
     \u2192 Review alongside audit_report.md  (STOP 3)


Download (from local terminal):

  WS=ma_dglaesel@uc3.scc.kit.edu:/pfs/work9/workspace/scratch/\\
      ma_dglaesel-thesis/thesis-empirical

  scp ${{WS}}/results/historical_adjusted/\\
      petroleum_adjusted_results.tar.gz .

  scp ${{WS}}/results/equities/\\
      equities_screening_results.tar.gz .

  scp ${{WS}}/results/crypto/\\
      crypto_pipeline_results.tar.gz .""")
        pdf.savefig(fig)
        plt.close(fig)

        # ── Page 5 ──────────────────────────────────────────────────────
        fig, ax = new_page(pdf)
        add_title_bar(ax, "STOP Gates \u2014 What to Review", fig)
        add_body(ax, """\
STOP 1  (after equities_screening ~15min):
  Review:  results/equities/screening_report.pdf
  Decide:  Which pair(s) to run full pipeline on?
           Buy Databento intraday data?
  Then:    sbatch --export=ALL,PAIR_NAME=XLE_VDE \\
               scripts/slurm/equities_pipeline.sbatch

STOP 2  (after petroleum adjusted pipeline ~4h):
  Review:  Verification plots in tar
           (price overlay, roll-day histograms, spread comparison)
  Decide:  Does the ratio adjustment look correct?
  Then:    Proceed to training (if grid changed materially)

STOP 3  (after crypto pipeline ~2h):
  Review:  results/crypto/audit_report.md  (already done locally)
           + crypto pipeline results
           (calibrations, cointegration, backtest)
  Decide:  Fix audit issues before training?
  Then:    Submit crypto precompute \u2192 train \u2192 carryforward

STOP 4  (part of petroleum pipeline output):
  Review:  Compare adjusted vs unadjusted calibration grid
  Decide:  Grid changed materially? Need to retrain?
  Then:    Submit petroleum precompute \u2192 train \u2192 carryforward

\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

ALREADY COMPLETED LOCALLY:
  \u2022 Transaction cost analysis:
      results/equities/transaction_cost_analysis.json
  \u2022 Crypto SOL/ETH screening:
      results/crypto/SOL_ETH/screening_results.json
  \u2022 Crypto audit:
      results/crypto/audit_report.md
  \u2022 Local results PDF:
      results/local_results_report.pdf
  \u2022 Yahoo data download:
      data/equities/*/daily.csv  (7 pairs, 2765 obs each)""")
        pdf.savefig(fig)
        plt.close(fig)

    print(f"PDF saved to: {out_path}")
    print(f"Pages: 5")


if __name__ == "__main__":
    main()
