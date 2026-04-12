#!/usr/bin/env python3
"""Derive Q-max position limit from IS data.

Usage:
    # Petroleum (self-referencing, should give Q_max ≈ 3.0):
    python scripts/run_derive_qmax.py \
        --bar-file data/historical/petroleum/hourly.csv \
        --cal-path results/historical/petroleum/calibrations.json \
        --close-a close_HO --close-b close_RB --time-col hour_bin \
        --tz America/Chicago --is-cutoff 2021-01-01 \
        --output-dir results/historical/petroleum

    # Equities (calibrated from petroleum reference):
    python scripts/run_derive_qmax.py \
        --bar-file data/historical/V_MA/bars_15min.csv \
        --cal-path results/historical/V_MA/calibrations.json \
        --close-a close_a --close-b close_b --time-col datetime \
        --tz America/New_York --is-cutoff 2022-01-01 \
        --ref-sigma-daily 0.01738 --ref-q-max 3.0 \
        --output-dir results/equities/V_MA
"""

from __future__ import annotations

import argparse
import os
import sys

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from scripts.pretraining.config import QMaxConfig
from scripts.pretraining.qmax_deriver import QMaxDeriver


def main():
    parser = argparse.ArgumentParser(description="Derive Q-max position limit from IS data.")
    parser.add_argument("--bar-file", required=True, help="Path to bar CSV")
    parser.add_argument("--cal-path", required=True, help="Path to calibrations.json")
    parser.add_argument("--close-a", required=True, help="Asset A close column")
    parser.add_argument("--close-b", required=True, help="Asset B close column")
    parser.add_argument("--time-col", required=True, help="Timestamp column")
    parser.add_argument("--tz", default="America/Chicago", help="Timezone")
    parser.add_argument("--is-cutoff", default="2021-01-01", help="IS end date")
    parser.add_argument("--confidence", type=float, default=0.99)
    parser.add_argument("--ref-q-max", type=float, default=3.0,
                        help="Reference Q_max (petroleum=3.0)")
    parser.add_argument("--ref-sigma-daily", type=float, default=None,
                        help="Reference sigma_daily. If None, compute from bar-file (self-referencing).")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    args = parser.parse_args()

    config = QMaxConfig(
        is_cutoff=args.is_cutoff,
        bar_file=args.bar_file,
        cal_path=args.cal_path,
        close_a_col=args.close_a,
        close_b_col=args.close_b,
        time_col=args.time_col,
        tz=args.tz,
        confidence=args.confidence,
        reference_q_max=args.ref_q_max,
        reference_sigma_daily=args.ref_sigma_daily,
        output_dir=args.output_dir,
    )

    deriver = QMaxDeriver(config)
    result = deriver.run()

    print(f"\n{'='*50}")
    print(f"Q-Max Derivation Result")
    print(f"{'='*50}")
    print(f"  sigma_daily (IS):     {result.sigma_daily:.6f}")
    print(f"  k_sigma (VaR):        {result.k_sigma:.3f}")
    print(f"  max_loss_per_dollar:  {result.max_loss_per_dollar:.6f}")
    print(f"  Q_max (raw):          {result.q_max_raw:.2f}")
    print(f"  Q_max (rounded):      {result.q_max}")
    print(f"  IS trading days:      {result.n_days_is}")
    print(f"  Reference Q_max:      {result.reference_q_max}")
    print(f"  Reference sigma:      {result.reference_sigma_daily:.6f}")


if __name__ == "__main__":
    main()
