"""Q-Max position limit derivation from in-sample data.

Derives a data-driven Q_max for any asset pair by:
  1. Computing daily spread volatility from IS bar data
  2. Calibrating a risk tolerance from a reference asset (petroleum Q_max=3.0)
  3. Applying the same risk tolerance to the target asset

Formula:
    max_loss_per_dollar = Q_max_ref * sigma_daily_ref * k_sigma
    q_max = max_loss_per_dollar / (sigma_daily * k_sigma)

This is asset-agnostic — works for futures, equities, or crypto.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from scripts.pretraining.config import QMaxConfig, QMaxResult


class QMaxDeriver:
    """Derive Q-max position limit from IS spread volatility."""

    def __init__(self, config: QMaxConfig) -> None:
        self.config = config

    def run(self) -> QMaxResult:
        """Execute the full Q-max derivation pipeline."""
        cfg = self.config
        k_sigma = float(norm.ppf(cfg.confidence))

        # 1. Load bar data and calibrations
        df = pd.read_csv(cfg.bar_file)
        df[cfg.time_col] = pd.to_datetime(df[cfg.time_col], utc=True)
        df["local_time"] = df[cfg.time_col].dt.tz_convert(cfg.tz)
        df["date"] = df["local_time"].dt.date.astype(str)

        # 2. Build spread using rolling hedge ratio from calibrations
        with open(cfg.cal_path) as f:
            cal_data = json.load(f)
        calibrations = cal_data if isinstance(cal_data, list) else cal_data.get("calibrations", cal_data)

        lp_a = np.log(df[cfg.close_a_col].values.astype(np.float64))
        lp_b = np.log(df[cfg.close_b_col].values.astype(np.float64))

        cal_hedge_by_date = {}
        for c in calibrations:
            # Handle both petroleum/equities ("date") and crypto ("timestamp")
            date_key = c.get("date") or str(c.get("timestamp", ""))[:10]
            cal_hedge_by_date[date_key] = c.get("hedge_ratio", 1.0)
        cal_dates_sorted = sorted(cal_hedge_by_date.keys())

        # Handle both "date" and "timestamp" column names
        if "date" in df.columns:
            date_strs = df["date"].values
        else:
            df["date"] = pd.to_datetime(df[cfg.time_col], utc=True).dt.date.astype(str)
            date_strs = df["date"].values
        hedge_ratios = np.empty(len(df), dtype=np.float64)
        current_hr = cal_hedge_by_date.get(cal_dates_sorted[0], 1.0)
        cal_idx = 0
        for i in range(len(df)):
            d = date_strs[i]
            while cal_idx < len(cal_dates_sorted) - 1 and cal_dates_sorted[cal_idx + 1] <= d:
                cal_idx += 1
            if cal_dates_sorted[cal_idx] <= d:
                current_hr = cal_hedge_by_date[cal_dates_sorted[cal_idx]]
            hedge_ratios[i] = current_hr

        df["spread"] = lp_a - hedge_ratios * lp_b

        # 3. Filter to IS period
        is_mask = df["date"].astype(str) < cfg.is_cutoff
        df_is = df[is_mask].copy()
        if len(df_is) == 0:
            raise ValueError(f"No IS data found before {cfg.is_cutoff}")

        # 4. Compute daily spread volatility
        daily_spread = df_is.groupby("date")["spread"].last()
        daily_dZ = daily_spread.diff().dropna()
        sigma_daily = float(daily_dZ.std())
        n_days_is = len(daily_dZ)

        if sigma_daily < 1e-10:
            raise ValueError(f"Daily spread volatility is near zero: {sigma_daily}")

        # 5. Calibrate risk tolerance from reference
        if cfg.reference_sigma_daily is not None:
            ref_sigma = cfg.reference_sigma_daily
        else:
            # Compute from the same data (self-referencing for petroleum)
            ref_sigma = sigma_daily

        max_loss_per_dollar = cfg.reference_q_max * ref_sigma * k_sigma

        # 6. Derive Q-max for target asset
        q_max_raw = max_loss_per_dollar / (sigma_daily * k_sigma)

        # 7. Round down to nearest 0.5
        q_max = math.floor(q_max_raw * 2) / 2.0
        q_max = max(q_max, 0.5)  # floor at 0.5

        result = QMaxResult(
            q_max=q_max,
            q_max_raw=q_max_raw,
            sigma_daily=sigma_daily,
            max_loss_per_dollar=max_loss_per_dollar,
            k_sigma=k_sigma,
            n_days_is=n_days_is,
            reference_q_max=cfg.reference_q_max,
            reference_sigma_daily=ref_sigma,
        )

        # 8. Save result
        self._save(result)
        return result

    def _save(self, result: QMaxResult) -> None:
        """Save result to qmax_result.json."""
        import dataclasses
        out_dir = self.config.output_dir
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "qmax_result.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dataclasses.asdict(result), f, indent=2)
        print(f"[qmax_deriver] Saved {out_path}")
