#!/usr/bin/env python3
"""
Unified model validation backtest (v2) for all asset classes.

Supports petroleum (CIR vol, NYMEX hourly bars), equities (CIR vol, daily
bars), and crypto (3/2 vol or CIR, 5-min bars subsampled to hourly).

Coverage improvements over the original v1:
  - Hourly evaluation granularity (35+ comparison points vs 6 daily)
  - Ensemble Hurst estimation (median of 5 working estimators)
  - Hedge ratio clamping to economic bounds
  - Realised-vol scaling to correct CIR underestimation
  - Blowup detection (rho_ols >= 1.0 flagging)
  - Coverage excludes trivial step 0 (all paths start at Z0)
  - Pooled PIT uniformity test across all windows
  - Per-step CRPS (proper scoring rule)

Extended metrics retained:
  - Dual horizons: configurable forward horizons per asset class
  - Extended metrics: PIT, energy score, KS tests, ACF, skew/kurtosis,
    tracking error, MAE, max_deviation

Usage:
    # Petroleum (default, reproduces old behaviour):
    python scripts/historical_backtest_v2.py \\
        --asset-class petroleum \\
        --data-dir data/historical --results-dir results/historical

    # Equities:
    python scripts/historical_backtest_v2.py \\
        --asset-class equities --pair-name V_MA --freq 30min \\
        --data-dir data/historical --results-dir results/historical

    # Crypto (3/2 vol):
    python scripts/historical_backtest_v2.py \\
        --asset-class crypto --pair-name SOL_ETH --vol-model three_halves \\
        --data-dir data/historical --results-dir results/historical

    # Reproduce old petroleum-only behaviour (daily, single H, no clamp):
    python scripts/historical_backtest_v2.py \\
        --asset-class petroleum \\
        --eval-granularity daily --h-method log_qv \\
        --no-hedge-clamp --no-rv-scaling
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _script_dir)

from historical_backtest import (
    simulate_fbm_cholesky_np,
    simulate_cir_exact_np,
    simulate_spread_euler_np,
    simulate_32_exact_np,
    compute_backtest_metrics,
    select_eval_dates,
)


# ---------------------------------------------------------------------------
# AssetConfig — dataclass describing per-asset-class conventions
# ---------------------------------------------------------------------------
@dataclass
class AssetConfig:
    """Configuration for one asset class / pair.

    Encodes data layout, vol model, trading calendar, and column names so that
    the backtest runner is fully generic.
    """
    asset_class: str          # "petroleum", "equities", "crypto"
    pair_name: str
    tz: str                   # IANA timezone
    trading_hours: list[int] | None  # hour bins that count as day session; None = 24/7
    bars_per_day: int         # number of intraday bars in one trading day
    annualization: int        # trading/calendar days per year
    vol_model: str            # "cir" or "three_halves"
    hedge_bounds: tuple[float, float]
    close_a_col: str          # column name for asset A close
    close_b_col: str          # column name for asset B close
    time_col: str             # primary time column in bar file
    bar_file: str             # relative to data_dir
    cal_subdir: str           # relative to results_dir (where calibrations.json lives)
    cal_is_list: bool         # True if calibrations.json is a plain list (crypto)
    rv_col: str | None        # column in daily_rv file; None = no RV file
    rv_file: str | None       # relative to data_dir; None = no RV file
    rv_date_col: str          # date column in daily_rv file
    spread_precomputed: bool  # True if bar file has a "spread" column

    # -- Factory classmethods for each asset class --

    @classmethod
    def petroleum(cls, pair_name: str = "petroleum") -> "AssetConfig":
        return cls(
            asset_class="petroleum",
            pair_name=pair_name,
            tz="America/Chicago",
            trading_hours=list(range(8, 15)),   # NYMEX day session
            bars_per_day=7,
            annualization=252,
            vol_model="cir",
            hedge_bounds=(0.3, 2.0),
            close_a_col="close_HO",
            close_b_col="close_RB",
            time_col="hour_bin",
            bar_file=f"{pair_name}/hourly.csv",
            cal_subdir=pair_name,
            cal_is_list=False,
            rv_col="rv_HO",
            rv_file=f"{pair_name}/daily_rv.csv",
            rv_date_col="trading_date",
            spread_precomputed=False,
        )

    @classmethod
    def equities(cls, pair_name: str = "V_MA", freq: str = "30min") -> "AssetConfig":
        return cls(
            asset_class="equities",
            pair_name=pair_name,
            tz="America/New_York",
            trading_hours=None,     # daily data, no hour filter
            bars_per_day=1,
            annualization=252,
            vol_model="cir",
            hedge_bounds=(0.3, 3.0),
            close_a_col="close_a",
            close_b_col="close_b",
            time_col="date",
            bar_file=f"{pair_name}/daily.csv",
            cal_subdir=f"{pair_name}/{freq}",
            cal_is_list=False,
            rv_col="rv_a",
            rv_file=f"{pair_name}/daily_rv.csv",
            rv_date_col="date",
            spread_precomputed=False,
        )

    @classmethod
    def crypto(cls, pair_name: str = "SOL_ETH",
               vol_model: str = "three_halves") -> "AssetConfig":
        return cls(
            asset_class="crypto",
            pair_name=pair_name,
            tz="UTC",
            trading_hours=None,     # 24/7
            bars_per_day=288,       # 5-min bars
            annualization=365,
            vol_model=vol_model,
            hedge_bounds=(0.3, 3.0),
            close_a_col="close_a",
            close_b_col="close_b",
            time_col="timestamp",
            bar_file=f"{pair_name}/bars_5m.csv",
            cal_subdir=pair_name,
            cal_is_list=True,
            rv_col=None,
            rv_file=None,
            rv_date_col="date",
            spread_precomputed=True,
        )


# ---------------------------------------------------------------------------
# Helpers (unchanged from prior v2 — metric support)
# ---------------------------------------------------------------------------

# Corrected H ensemble: 4 classical estimators (removed H_log_qv and H_seg_sig
# which are systematically biased upward — see grid_mismatch_investigation_report)
ENSEMBLE_H_KEYS = ["H_dfa", "H_rs", "H_variogram", "H_gph"]


def _autocorrelation(x: np.ndarray, lag: int) -> float:
    """Sample autocorrelation at given lag."""
    n = len(x)
    if n <= lag:
        return np.nan
    xm = x - x.mean()
    c0 = float(np.dot(xm, xm))
    if c0 == 0:
        return 0.0
    clag = float(np.dot(xm[: n - lag], xm[lag:]))
    return clag / c0


def _get_ensemble_H(cal: dict, method: str = "ensemble") -> float | None:
    """Extract Hurst exponent from calibration record.

    method="ensemble": median of 4 corrected estimators (robust).
    method="log_qv":   single estimator (original behaviour, deprecated).
    """
    if method == "ensemble":
        candidates = []
        for key in ENSEMBLE_H_KEYS:
            val = cal.get(key)
            if val is not None and np.isfinite(val) and 0.05 < val < 0.95:
                candidates.append(val)
        if not candidates:
            return None
        return float(np.median(candidates))
    else:
        key = f"H_{method}" if not method.startswith("H_") else method
        H = cal.get(key) or cal.get("H")
        if H is None or not np.isfinite(H):
            return None
        return float(np.clip(H, 0.05, 0.95))


def _compute_rv_scale(
    rv_df, rv_col: str, eval_date: str,
    all_dates, date_to_idx: dict,
    theta_cir: float,
    lookback: int = 20,
    threshold: float = 1.5,
    rv_date_col: str = "trading_date",
) -> float:
    """Compute realised-vol scaling factor.

    If recent ``lookback``-day mean annualised RV exceeds theta_CIR by more
    than ``threshold``, returns sqrt(ratio) so that simulation variance V can
    be scaled by ratio (i.e. sqrt(V) scales by sqrt(ratio)).
    """
    cal_idx = date_to_idx.get(eval_date)
    if cal_idx is None or theta_cir <= 0:
        return 1.0

    start_idx = max(0, cal_idx - lookback)
    recent_dates = set(all_dates[start_idx:cal_idx])

    rv_mask = rv_df[rv_date_col].dt.date.isin(recent_dates)
    rv_recent = rv_df.loc[rv_mask, rv_col].dropna().values

    if len(rv_recent) < 5:
        return 1.0

    rv_annual = float(np.mean(rv_recent)) * 252.0
    r_scale = rv_annual / theta_cir

    if r_scale > threshold:
        return math.sqrt(r_scale)
    return 1.0


# ---------------------------------------------------------------------------
# Extended metrics (v2) — identical computation, asset-class agnostic
# ---------------------------------------------------------------------------
def compute_backtest_metrics_v2(
    Z_sim: np.ndarray, Z_actual: np.ndarray,
) -> dict:
    """Extended backtest metrics.

    Coverage excludes step 0 (trivially within band since all paths
    start at Z0).  PIT values also exclude step 0.

    Parameters
    ----------
    Z_sim : (M, K+1) simulated spread paths.
    Z_actual : (K+1,) observed spread path.

    Returns
    -------
    dict with coverage_90, rmse, variance_ratio, terminal_percentile,
    pit_values, pit_ks_stat/pvalue, mean_crps, energy_score,
    ks_returns_stat/pvalue, acf_comparison, skew/kurtosis,
    tracking_error_pctls, mean_absolute_error, max_deviation.
    """
    from scipy import stats as sp_stats

    # Base metrics from v1 (includes step-0 coverage -- we override below)
    base = compute_backtest_metrics(Z_sim, Z_actual)

    M, Kp1 = Z_sim.shape
    K = Kp1 - 1

    # --- Override coverage: exclude step 0 ---
    if K >= 1:
        q05 = np.percentile(Z_sim[:, 1:], 5, axis=0)
        q95 = np.percentile(Z_sim[:, 1:], 95, axis=0)
        within = (Z_actual[1:] >= q05) & (Z_actual[1:] <= q95)
        base["coverage_90"] = round(float(within.mean()), 4)
    base["n_eval_points"] = K  # non-trivial comparison points

    # --- PIT values (exclude step 0) + KS test ---
    pit = np.array([
        float(np.mean(Z_sim[:, k] <= Z_actual[k]))
        for k in range(1, Kp1)
    ])
    base["pit_values"] = [round(float(p), 6) for p in pit]
    if len(pit) >= 4:
        ks_result = sp_stats.kstest(pit, "uniform")
        base["pit_ks_stat"] = round(float(ks_result.statistic), 6)
        base["pit_ks_pvalue"] = round(float(ks_result.pvalue), 6)
    else:
        base["pit_ks_stat"] = None
        base["pit_ks_pvalue"] = None

    # --- Per-step CRPS (proper scoring rule, exclude step 0) ---
    rng_es = np.random.default_rng(0)
    n_mc = min(500, M * (M - 1) // 2)
    idx_i = rng_es.integers(0, M, size=n_mc)
    idx_j = rng_es.integers(0, M, size=n_mc)

    crps_steps = []
    for k in range(1, Kp1):
        term1 = float(np.mean(np.abs(Z_sim[:, k] - Z_actual[k])))
        term2 = 0.5 * float(np.mean(np.abs(Z_sim[idx_i, k] - Z_sim[idx_j, k])))
        crps_steps.append(term1 - term2)
    base["mean_crps"] = round(float(np.mean(crps_steps)), 8) if crps_steps else None
    base["energy_score"] = round(crps_steps[-1], 8) if crps_steps else None

    # --- KS test: simulated vs actual returns ---
    actual_returns = np.diff(Z_actual)
    sim_returns = np.diff(Z_sim, axis=1)  # (M, K)
    sim_returns_pooled = sim_returns.ravel()

    if len(actual_returns) >= 3 and len(sim_returns_pooled) >= 3:
        ks_ret = sp_stats.ks_2samp(actual_returns, sim_returns_pooled)
        base["ks_returns_stat"] = round(float(ks_ret.statistic), 6)
        base["ks_returns_pvalue"] = round(float(ks_ret.pvalue), 6)
    else:
        base["ks_returns_stat"] = None
        base["ks_returns_pvalue"] = None

    # --- ACF comparison (lag 1, 2, 5) ---
    acf_lags = [1, 2, 5]
    actual_acf = {}
    sim_median_acf = {}
    for lag in acf_lags:
        if K >= lag + 2:
            actual_acf[lag] = round(_autocorrelation(actual_returns, lag), 6)
            per_path = np.array([
                _autocorrelation(sim_returns[m], lag)
                for m in range(M)
            ])
            per_path = per_path[np.isfinite(per_path)]
            sim_median_acf[lag] = round(float(np.median(per_path)), 6) if len(per_path) > 0 else None
        else:
            actual_acf[lag] = None
            sim_median_acf[lag] = None

    base["acf_comparison"] = {
        "actual_acf": actual_acf,
        "sim_median_acf": sim_median_acf,
    }

    # --- Skewness / kurtosis ---
    if len(actual_returns) >= 4:
        base["skew_actual"] = round(float(sp_stats.skew(actual_returns)), 6)
        base["kurtosis_actual"] = round(float(sp_stats.kurtosis(actual_returns)), 6)

        per_path_skew = np.array([
            float(sp_stats.skew(sim_returns[m])) for m in range(M)
        ])
        per_path_kurt = np.array([
            float(sp_stats.kurtosis(sim_returns[m])) for m in range(M)
        ])
        per_path_skew = per_path_skew[np.isfinite(per_path_skew)]
        per_path_kurt = per_path_kurt[np.isfinite(per_path_kurt)]

        base["skew_sim_median"] = (
            round(float(np.median(per_path_skew)), 6)
            if len(per_path_skew) > 0 else None
        )
        base["kurtosis_sim_median"] = (
            round(float(np.median(per_path_kurt)), 6)
            if len(per_path_kurt) > 0 else None
        )
    else:
        base["skew_actual"] = None
        base["kurtosis_actual"] = None
        base["skew_sim_median"] = None
        base["kurtosis_sim_median"] = None

    # --- Tracking error percentiles ---
    per_path_rmse = np.sqrt(np.mean((Z_sim - Z_actual[None, :]) ** 2, axis=1))
    base["tracking_error_pctls"] = {
        "p25": round(float(np.percentile(per_path_rmse, 25)), 6),
        "p50": round(float(np.percentile(per_path_rmse, 50)), 6),
        "p75": round(float(np.percentile(per_path_rmse, 75)), 6),
        "p95": round(float(np.percentile(per_path_rmse, 95)), 6),
    }

    # --- Mean absolute error (sim mean vs actual) ---
    sim_mean = Z_sim.mean(axis=0)
    base["mean_absolute_error"] = round(float(np.mean(np.abs(sim_mean - Z_actual))), 6)

    # --- Max deviation (sim mean vs actual) ---
    base["max_deviation"] = round(float(np.max(np.abs(sim_mean - Z_actual))), 6)

    return base


# ---------------------------------------------------------------------------
# BacktestRunner — unified OOP backtest engine
# ---------------------------------------------------------------------------
class BacktestRunner:
    """Runs forward-simulation backtest for any asset class.

    Data loading, calibration parsing, vol simulation, and forward-data
    extraction are dispatched through the AssetConfig; all metric computation
    is shared.
    """

    def __init__(
        self,
        config: AssetConfig,
        data_dir: str,
        results_dir: str,
        n_eval: int = 400,
        n_paths: int = 1000,
        horizons: list[int] | None = None,
        substeps: int = 10,
        base_seed: int = 42,
        eval_granularity: str = "hourly",
        h_method: str = "ensemble",
        hedge_clamp: bool = True,
        rv_scaling: bool = True,
        rv_lookback: int = 20,
        rv_threshold: float = 1.5,
        calibrations_override: str | None = None,
        output_suffix: str = "",
    ):
        self.cfg = config
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.n_eval = n_eval
        self.n_paths = n_paths
        self.substeps = substeps
        self.base_seed = base_seed
        self.h_method = h_method
        self.hedge_clamp = hedge_clamp
        self.rv_scaling = rv_scaling
        self.rv_lookback = rv_lookback
        self.rv_threshold = rv_threshold
        self.calibrations_override = calibrations_override
        self.output_suffix = output_suffix

        # Default horizons per asset class
        if horizons is None:
            horizons = (
                [1, 5, 10] if config.asset_class != "crypto" else [1, 3]
            )
        self.horizons = horizons

        # Force daily eval for equities (no intraday bars)
        if config.asset_class == "equities":
            self.eval_granularity = "daily"
        else:
            self.eval_granularity = eval_granularity

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_bars(self):
        """Load bar data. Returns DataFrame with date column and is_day flag."""
        import pandas as pd

        path = os.path.join(self.data_dir, self.cfg.bar_file)
        df = pd.read_csv(path)

        if self.cfg.asset_class == "petroleum":
            df["hour_bin"] = pd.to_datetime(df["hour_bin"], utc=True)
            df["hour_ct"] = df["hour_bin"].dt.tz_convert(self.cfg.tz)
            df["date"] = df["hour_ct"].dt.date
            df["is_day"] = df["hour_ct"].dt.hour.isin(self.cfg.trading_hours)

        elif self.cfg.asset_class == "equities":
            df["date"] = pd.to_datetime(df["date"]).dt.date
            df["is_day"] = True  # all daily bars are "day session"

        elif self.cfg.asset_class == "crypto":
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df["date"] = df["timestamp"].dt.date
            df["is_day"] = True  # 24/7

        return df

    def _load_calibrations(self) -> tuple[list[str], dict]:
        """Load calibrations. Returns (sorted_date_keys, {key: cal_record})."""
        if self.calibrations_override:
            cal_path = self.calibrations_override
        else:
            cal_path = os.path.join(
                self.results_dir, self.cfg.cal_subdir, "calibrations.json"
            )
        with open(cal_path) as f:
            raw = json.load(f)

        import pandas as pd

        if self.cfg.cal_is_list:
            # Crypto: plain list of records with "timestamp" and "bar_index"
            cals = raw if isinstance(raw, list) else raw.get("calibrations", raw)
            cal_by_date: dict[str, dict] = {}
            for c in cals:
                ts = c.get("timestamp", c.get("date"))
                date_str = str(pd.Timestamp(ts).date())
                if date_str not in cal_by_date:
                    cal_by_date[date_str] = c  # first calibration of each day
        else:
            # Petroleum / Equities: dict with "calibrations" key
            cals = raw["calibrations"]
            cal_by_date = {c["date"]: c for c in cals}

        cal_dates = sorted(cal_by_date.keys())
        return cal_dates, cal_by_date

    def _load_rv(self):
        """Load daily realised-vol DataFrame, or None."""
        import pandas as pd

        if not self.rv_scaling or self.cfg.rv_file is None:
            return None
        rv_path = os.path.join(self.data_dir, self.cfg.rv_file)
        if not os.path.exists(rv_path):
            print(f"  WARNING: {rv_path} not found, disabling RV scaling")
            self.rv_scaling = False
            return None
        rv_df = pd.read_csv(rv_path, parse_dates=[self.cfg.rv_date_col])
        print(f"  Loaded {len(rv_df)} daily RV records")
        return rv_df

    # ------------------------------------------------------------------
    # Parameter extraction
    # ------------------------------------------------------------------

    def _get_vol_params(self, cal: dict) -> tuple:
        """Extract vol model params.

        Returns (alpha, theta_or_beta, xi, V0, model_name).
        For CIR: (alpha_cir, theta_cir, xi_cir, V0, "cir")
        For 3/2: (alpha_32, beta_32, xi_32, V0_annualized, "three_halves")
        """
        if self.cfg.vol_model == "three_halves":
            alpha_32 = cal.get("alpha_32", 50.0)
            beta_32 = cal.get("beta_32", 10.0)
            xi_32 = cal.get("xi_32", 1.0)
            V0_raw = cal.get("V0_current", cal.get("V0_32", 0.01))
            if V0_raw is None or V0_raw <= 0:
                V0_raw = 0.01
            # Annualise V0_current (sum of 72 5-min squared returns)
            V0_ANNUALIZATION = 105120.0 / 72.0  # 1460
            V0 = V0_raw * V0_ANNUALIZATION
            return alpha_32, beta_32, xi_32, V0, "three_halves"
        else:
            # CIR model (petroleum, equities, or crypto with CIR mapping)
            # Prefer bias-corrected params if present
            if "alpha_cir_corrected" in cal:
                alpha = cal["alpha_cir_corrected"]
                theta = cal["theta_cir_corrected"]
                xi = cal["xi_cir_corrected"]
                V0 = cal.get("V0_cir") or theta
            elif "alpha_cir" in cal:
                alpha = cal["alpha_cir"]
                theta = cal["theta_cir"]
                xi = cal["xi_cir"]
                V0 = cal.get("V0_cir") or theta
            elif "alpha_32" in cal:
                # Crypto: approximate CIR from 3/2 params
                alpha = cal["alpha_32"]
                V0_raw = cal.get("V0_current", 0.01)
                if V0_raw is None or V0_raw <= 0:
                    V0_raw = 0.01
                V0_ANNUALIZATION = 105120.0 / 72.0
                theta = cal.get(
                    "theta_equiv", V0_raw * V0_ANNUALIZATION
                )
                xi = cal["xi_32"] * 0.1  # heuristic: 3/2 xi >> CIR xi
                V0 = V0_raw * V0_ANNUALIZATION
            else:
                raise ValueError(
                    f"Cannot extract vol params from calibration: "
                    f"{list(cal.keys())[:10]}"
                )
            if V0 is None or V0 <= 0:
                V0 = theta
            return alpha, theta, xi, V0, "cir"

    def _simulate_vol(
        self, model: str,
        alpha: float, theta_or_beta: float, xi: float, V0: float,
        K_sim: int, T: float, n_paths: int, rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate volatility process. Returns (n_paths, K_sim+1)."""
        if model == "three_halves":
            return simulate_32_exact_np(
                n_paths, K_sim, T, alpha, theta_or_beta, xi, V0, rng,
            )
        else:
            # CIR: enforce Feller condition
            feller_prod = 2.0 * alpha * theta_or_beta * 0.95
            xi_safe = (
                min(xi, math.sqrt(feller_prod)) if feller_prod > 0 else xi
            )
            xi_safe = max(xi_safe, 0.01)
            return simulate_cir_exact_np(
                n_paths, K_sim, T, alpha, theta_or_beta, xi_safe, V0, rng,
            )

    # ------------------------------------------------------------------
    # Forward data extraction (asset-class dispatched)
    # ------------------------------------------------------------------

    def _extract_forward_data(
        self, df, eval_date_idx: int, all_dates, forward_days: int,
        hedge_ratio: float,
    ):
        """Extract forward actual spread data for comparison.

        Returns (Z0, Z_actual, K_bars) or None if insufficient data.

        - Petroleum hourly: Z0 from last bar of eval_date, forward hourly bars
        - Crypto: subsample 5-min to hourly (every 12th bar)
        - Equities / petroleum daily: daily closing prices
        """
        name_a_col = self.cfg.close_a_col
        name_b_col = self.cfg.close_b_col

        if self.cfg.asset_class == "petroleum" and self.eval_granularity == "hourly":
            # Hourly evaluation: Z0 from last bar of eval_date, forward hourly bars
            eval_date_obj = all_dates[eval_date_idx]
            eval_mask = (df["date"] == eval_date_obj) & df["is_day"]
            eval_bars = df.loc[eval_mask].sort_values("hour_bin")
            if len(eval_bars) == 0:
                return None
            z0_pa = float(eval_bars[name_a_col].iloc[-1])
            z0_pb = float(eval_bars[name_b_col].iloc[-1])
            Z0 = math.log(z0_pa) - hedge_ratio * math.log(z0_pb)

            end_idx = eval_date_idx + forward_days + 1
            if end_idx > len(all_dates):
                return None
            fwd_dates_list = all_dates[eval_date_idx + 1: end_idx]
            fwd_mask = df["date"].isin(fwd_dates_list) & df["is_day"]
            fwd_bars = df.loc[fwd_mask].sort_values("hour_bin")
            K_bars = len(fwd_bars)
            if K_bars < forward_days * 5:  # need >= 5 bars/day
                return None

            pa_fwd = fwd_bars[name_a_col].values
            pb_fwd = fwd_bars[name_b_col].values
            Z_fwd = np.log(pa_fwd) - hedge_ratio * np.log(pb_fwd)
            Z_actual = np.concatenate([[Z0], Z_fwd])
            return Z0, Z_actual, K_bars

        elif self.cfg.asset_class == "crypto":
            # Crypto: use date indices, subsample 5-min to hourly (every 12th)
            eval_date_obj = all_dates[eval_date_idx]
            end_idx = eval_date_idx + forward_days
            if end_idx >= len(all_dates):
                return None
            fwd_dates = set(all_dates[eval_date_idx: end_idx + 1])
            mask = df["date"].isin(fwd_dates)
            fwd = df.loc[mask].sort_values(self.cfg.time_col)

            if self.cfg.spread_precomputed:
                Z_all = fwd["spread"].values
            else:
                pa = fwd[name_a_col].values
                pb = fwd[name_b_col].values
                Z_all = np.log(pa) - hedge_ratio * np.log(pb)

            min_bars = self.cfg.bars_per_day * forward_days
            if len(Z_all) < min_bars:
                return None

            # Subsample to hourly (every 12th bar at 5min) for eval points.
            # This keeps Cholesky manageable: 24 hourly points/day.
            subsample = 12  # 5min -> hourly
            Z_actual = Z_all[::subsample]
            Z0 = float(Z_actual[0])
            K_bars = len(Z_actual) - 1
            if K_bars < 10:
                return None
            return Z0, Z_actual, K_bars

        else:
            # Daily evaluation (equities, or petroleum daily mode)
            end_idx = eval_date_idx + forward_days + 1
            if end_idx > len(all_dates):
                return None
            fwd_dates = all_dates[eval_date_idx: end_idx]

            if self.cfg.asset_class == "equities":
                fwd_mask = df["date"].isin(fwd_dates)
                fwd = df.loc[fwd_mask].sort_values("date").drop_duplicates("date")
            else:
                # Petroleum daily: use last bar of each day
                fwd_mask = df["date"].isin(fwd_dates) & df["is_day"]
                fwd = df.loc[fwd_mask].groupby("date").last()

            if len(fwd) < forward_days + 1:
                return None

            pa = fwd[name_a_col].values[: forward_days + 1]
            pb = fwd[name_b_col].values[: forward_days + 1]
            Z_actual = np.log(pa) - hedge_ratio * np.log(pb)
            Z0 = float(Z_actual[0])
            K_bars = forward_days
            return Z0, Z_actual, K_bars

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Main backtest loop.  Returns dict with horizon results.

        Output structure::

            {
                "horizon_1d": {"summary": {...}, "windows": [...]},
                "horizon_5d": {"summary": {...}, "windows": [...]},
                ...
            }
        """
        import pandas as pd

        cfg = self.cfg

        print(f"  Asset class: {cfg.asset_class}")
        print(f"  Pair: {cfg.pair_name}")
        print(f"  Vol model: {cfg.vol_model}")
        print(f"  Eval granularity: {self.eval_granularity}")
        print(f"  H method: {self.h_method}")
        print(f"  Hedge clamp: {self.hedge_clamp} {cfg.hedge_bounds}")
        print(f"  RV scaling: {self.rv_scaling} "
              f"(lookback={self.rv_lookback}, threshold={self.rv_threshold})")

        # --- Load data ---
        df = self._load_bars()
        cal_dates, cal_by_date = self._load_calibrations()
        rv_df = self._load_rv()

        print(f"  Loaded {len(cal_by_date)} calibration records")

        # Build date list from day-session bars
        day_df = df.loc[df["is_day"]]
        all_dates = sorted(day_df["date"].unique())
        all_dates_str = [str(d) for d in all_dates]
        date_to_idx = {d: i for i, d in enumerate(all_dates_str)}

        # Only consider calibration dates present in bar data
        day_date_set = set(all_dates_str)
        cal_dates_valid = [d for d in cal_dates if d in day_date_set]

        combined_results = {}

        for forward_days in self.horizons:
            horizon_key = f"horizon_{forward_days}d"
            print(f"\n{'=' * 60}")
            print(f"  Horizon: {forward_days} trading days ({self.eval_granularity})")
            print(f"{'=' * 60}")

            # Select evaluation dates for this horizon
            eval_dates = select_eval_dates(
                cal_dates_valid, all_dates_str, self.n_eval, forward_days,
            )
            print(f"  Selected {len(eval_dates)} evaluation dates")
            if not eval_dates:
                print("  WARNING: No eligible evaluation dates found")
                combined_results[horizon_key] = {"summary": {}, "windows": []}
                continue

            # Annualised time for this horizon
            T = forward_days / float(cfg.annualization)

            # Determine substep strategy.
            # Petroleum hourly: 2 Euler substeps per hourly bar
            # Crypto hourly (subsampled): 2 substeps per hourly eval point
            # Daily (equities / petroleum daily): user-specified substeps per day
            hourly_subs = 2

            windows = []
            all_pit_values = []  # pooled across all windows

            for wi, eval_date in enumerate(eval_dates):
                cal = cal_by_date[eval_date]

                # --- Hurst exponent ---
                H = _get_ensemble_H(cal, method=self.h_method)
                if H is None:
                    continue
                H = float(np.clip(H, 0.05, 0.95))

                # --- Spread parameters ---
                kappa0 = cal.get("kappa0", 5.0) or 5.0
                delta_kappa = cal.get("delta_kappa", 0.0) or 0.0
                gamma = cal.get("gamma", 0.0) or 0.0
                mu = cal.get("mu", 0.0) or 0.0
                hedge_ratio = cal.get("hedge_ratio", 1.0)
                rho_ols = cal.get("rho_ols")

                # --- Hedge ratio clamp ---
                hedge_ratio_raw = hedge_ratio
                if self.hedge_clamp:
                    hedge_ratio = float(
                        np.clip(hedge_ratio, *cfg.hedge_bounds)
                    )

                # --- Blowup detection (rho >= 1.0 is a blowup classifier) ---
                is_blowup = rho_ols is not None and rho_ols >= 1.0

                # --- Vol parameters ---
                alpha, theta_or_beta, xi, V0, vol_model = self._get_vol_params(cal)

                # --- RV scaling (CIR only) ---
                vol_scale = 1.0
                if (
                    self.rv_scaling
                    and rv_df is not None
                    and vol_model == "cir"
                    and cfg.rv_col is not None
                ):
                    vol_scale = _compute_rv_scale(
                        rv_df, cfg.rv_col, eval_date, all_dates, date_to_idx,
                        theta_or_beta,
                        lookback=self.rv_lookback,
                        threshold=self.rv_threshold,
                        rv_date_col=cfg.rv_date_col,
                    )

                # --- Forward data extraction ---
                eval_date_idx = date_to_idx.get(eval_date)
                if eval_date_idx is None:
                    continue

                result = self._extract_forward_data(
                    df, eval_date_idx, all_dates, forward_days, hedge_ratio,
                )
                if result is None:
                    continue
                Z0, Z_actual, K_bars = result

                # --- Simulation grid ---
                if self.eval_granularity == "hourly":
                    K_sim = K_bars * hourly_subs
                    subs = hourly_subs
                else:
                    K_sim = K_bars * self.substeps
                    subs = self.substeps

                # --- Simulate fBm ---
                rng = np.random.default_rng(
                    self.base_seed + wi + forward_days * 10000
                )
                B_H = simulate_fbm_cholesky_np(
                    H, T, K_sim, self.n_paths, rng,
                )

                # --- Simulate vol ---
                V = self._simulate_vol(
                    vol_model, alpha, theta_or_beta, xi, V0,
                    K_sim, T, self.n_paths, rng,
                )

                # Apply RV vol scaling (scale V so sqrt(V) scales by vol_scale)
                if vol_scale > 1.0:
                    V = V * (vol_scale ** 2)

                # --- Simulate spread (Euler) ---
                Z_sim_fine = simulate_spread_euler_np(
                    B_H, V, Z0, mu, kappa0, delta_kappa, gamma, T, K_sim,
                )

                # Downsample to evaluation points
                bar_idx = np.arange(0, K_sim + 1, subs)
                Z_sim = Z_sim_fine[:, bar_idx]

                # --- Skip non-finite ---
                if not np.all(np.isfinite(Z_sim)):
                    continue

                # Trim Z_actual to match Z_sim length (may differ by +/-1 due
                # to rounding in crypto subsampling)
                n_pts = min(Z_sim.shape[1], len(Z_actual))
                Z_sim = Z_sim[:, :n_pts]
                Z_actual_trimmed = Z_actual[:n_pts]

                # --- Metrics ---
                metrics = compute_backtest_metrics_v2(Z_sim, Z_actual_trimmed)

                # Collect PIT values for pooled test
                pit_vals = metrics.get("pit_values", [])
                all_pit_values.extend(pit_vals)

                window_record = {
                    "eval_date": eval_date,
                    "asset_class": cfg.asset_class,
                    "vol_model": vol_model,
                    "H": round(H, 4),
                    "h_method": self.h_method,
                    "kappa0": round(kappa0, 4),
                    "delta_kappa": round(delta_kappa, 4),
                    "alpha_vol": round(alpha, 4),
                    "theta_or_beta_vol": round(theta_or_beta, 6),
                    "xi_vol": round(xi, 4),
                    "V0": round(V0, 6),
                    "mu": round(mu, 6),
                    "hedge_ratio": round(hedge_ratio, 6),
                    "hedge_ratio_raw": round(hedge_ratio_raw, 6),
                    "hedge_clamped": hedge_ratio != hedge_ratio_raw,
                    "rho_ols": (
                        round(rho_ols, 6) if rho_ols is not None else None
                    ),
                    "is_blowup": is_blowup,
                    "vol_scale": round(vol_scale, 4),
                    "Z0": round(Z0, 6),
                    "Z_actual_T": round(float(Z_actual_trimmed[-1]), 6),
                    "n_eval_points": metrics.get("n_eval_points", K_bars),
                    "eval_granularity": self.eval_granularity,
                    **metrics,
                }
                windows.append(window_record)

                if wi % 50 == 0 or wi == len(eval_dates) - 1:
                    blowup_tag = " [BLOWUP]" if is_blowup else ""
                    clamp_tag = (
                        " [clamp]"
                        if hedge_ratio != hedge_ratio_raw
                        else ""
                    )
                    scale_tag = (
                        f" [rv*{vol_scale:.1f}]"
                        if vol_scale > 1.0
                        else ""
                    )
                    print(
                        f"    [{wi + 1}/{len(eval_dates)}] {eval_date}: "
                        f"cov={metrics['coverage_90']:.2f}  "
                        f"rmse={metrics['rmse']:.4f}  "
                        f"vr={metrics['variance_ratio']:.2f}  "
                        f"crps={metrics.get('mean_crps', 0):.4f}  "
                        f"pts={metrics.get('n_eval_points', '?')}"
                        f"{blowup_tag}{clamp_tag}{scale_tag}"
                    )

            # --- Summary aggregation ---
            if windows:
                from scipy import stats as sp_stats

                def _safe_mean(key, wlist):
                    vals = [
                        w[key] for w in wlist
                        if w.get(key) is not None and np.isfinite(w[key])
                    ]
                    return round(float(np.mean(vals)), 6) if vals else None

                def _safe_median(key, wlist):
                    vals = [
                        w[key] for w in wlist
                        if w.get(key) is not None and np.isfinite(w[key])
                    ]
                    return round(float(np.median(vals)), 6) if vals else None

                # Split by blowup
                normal = [
                    w for w in windows if not w.get("is_blowup", False)
                ]
                blowup = [
                    w for w in windows if w.get("is_blowup", False)
                ]
                clean = [w for w in windows if w["rmse"] < 1.0]
                n_hedge_clamped = sum(
                    1 for w in windows if w.get("hedge_clamped", False)
                )
                n_rv_scaled = sum(
                    1 for w in windows if w.get("vol_scale", 1.0) > 1.0
                )

                # Pooled PIT test
                pit_arr = np.array(all_pit_values)
                pit_arr = pit_arr[np.isfinite(pit_arr)]
                if len(pit_arr) >= 10:
                    pooled_ks = sp_stats.kstest(pit_arr, "uniform")
                    pooled_pit_ks_stat = round(
                        float(pooled_ks.statistic), 6
                    )
                    pooled_pit_ks_pvalue = round(
                        float(pooled_ks.pvalue), 6
                    )
                else:
                    pooled_pit_ks_stat = None
                    pooled_pit_ks_pvalue = None

                summary = {
                    "asset_class": cfg.asset_class,
                    "vol_model": cfg.vol_model,
                    "n_eval_windows": len(windows),
                    "n_blowup_rho": len(blowup),
                    "n_blowup_rmse": len(windows) - len(clean),
                    "n_hedge_clamped": n_hedge_clamped,
                    "n_rv_scaled": n_rv_scaled,
                    "eval_granularity": self.eval_granularity,
                    "h_method": self.h_method,
                    "hedge_clamp": self.hedge_clamp,
                    "rv_scaling": self.rv_scaling,
                    # All windows
                    "mean_coverage": _safe_mean("coverage_90", windows),
                    "mean_rmse": _safe_mean("rmse", windows),
                    "mean_variance_ratio": _safe_mean(
                        "variance_ratio", windows
                    ),
                    "median_variance_ratio": _safe_median(
                        "variance_ratio", windows
                    ),
                    "mean_crps": _safe_mean("mean_crps", windows),
                    "mean_energy_score": _safe_mean(
                        "energy_score", windows
                    ),
                    "mean_terminal_percentile": _safe_mean(
                        "terminal_percentile", windows
                    ),
                    # Pooled PIT
                    "pooled_pit_n": int(len(pit_arr)),
                    "pooled_pit_ks_stat": pooled_pit_ks_stat,
                    "pooled_pit_ks_pvalue": pooled_pit_ks_pvalue,
                    # Normal (non-blowup rho) windows
                    "normal_n": len(normal),
                    "normal_coverage": _safe_mean("coverage_90", normal),
                    "normal_rmse": _safe_mean("rmse", normal),
                    "normal_variance_ratio": _safe_mean(
                        "variance_ratio", normal
                    ),
                    "normal_crps": _safe_mean("mean_crps", normal),
                    # Trimmed (RMSE < 1.0)
                    "trimmed_n": len(clean),
                    "trimmed_coverage": _safe_mean("coverage_90", clean),
                    "trimmed_rmse": _safe_mean("rmse", clean),
                    "trimmed_variance_ratio_mean": _safe_mean(
                        "variance_ratio", clean
                    ),
                    "trimmed_variance_ratio_median": _safe_median(
                        "variance_ratio", clean
                    ),
                    "trimmed_crps": _safe_mean("mean_crps", clean),
                }
            else:
                summary = {"n_eval_windows": 0}
                pooled_pit_ks_stat = None
                pooled_pit_ks_pvalue = None

            horizon_result = {"summary": summary, "windows": windows}
            combined_results[horizon_key] = horizon_result

            # Print summary
            print(f"\n  --- {horizon_key} summary ---")
            if windows:
                def _fmt(v, spec=".3f"):
                    return f"{v:{spec}}" if v is not None else "N/A"

                print(
                    f"  All ({len(windows)}): "
                    f"cov={_fmt(summary['mean_coverage'])}  "
                    f"vr={_fmt(summary['mean_variance_ratio'])}  "
                    f"crps={_fmt(summary['mean_crps'], '.4f')}"
                )
                print(
                    f"  Normal ({summary['normal_n']}, "
                    f"excl {summary['n_blowup_rho']} blowups): "
                    f"cov={_fmt(summary['normal_coverage'])}  "
                    f"vr={_fmt(summary['normal_variance_ratio'])}"
                )
                if summary.get("trimmed_n"):
                    print(
                        f"  Trimmed ({summary['trimmed_n']}): "
                        f"cov={_fmt(summary['trimmed_coverage'])}  "
                        f"vr_med="
                        f"{_fmt(summary.get('trimmed_variance_ratio_median'))}"
                    )
                print(
                    f"  Pooled PIT: n={summary['pooled_pit_n']}, "
                    f"KS={pooled_pit_ks_stat}, p={pooled_pit_ks_pvalue}"
                )
                print(
                    f"  Fixes applied: "
                    f"{n_hedge_clamped} hedge-clamped, "
                    f"{n_rv_scaled} rv-scaled"
                )
            else:
                print("  No valid evaluation windows")

        # --- Save ---
        # Output path: {results_dir}/{cal_subdir}/backtest_v2{suffix}.json
        # For crypto with non-default vol_model: backtest_v2_{vol_model}{suffix}.json
        if cfg.asset_class == "crypto" and cfg.vol_model != "three_halves":
            filename = f"backtest_v2_{cfg.vol_model}{self.output_suffix}.json"
        else:
            filename = f"backtest_v2{self.output_suffix}.json"
        out_path = os.path.join(
            self.results_dir, cfg.cal_subdir, filename,
        )
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(combined_results, f, indent=2)
        print(f"\n  Saved {out_path}")

        return combined_results


# ---------------------------------------------------------------------------
# Backward-compatible functional entry point
# ---------------------------------------------------------------------------
def run_backtest_v2(
    data_dir: str,
    results_dir: str,
    pair_name: str = "petroleum",
    n_eval: int = 400,
    n_paths: int = 1000,
    horizons: list[int] | None = None,
    substeps: int = 10,
    base_seed: int = 42,
    eval_granularity: str = "hourly",
    h_method: str = "ensemble",
    hedge_clamp: bool = True,
    rv_scaling: bool = True,
    rv_lookback: int = 20,
    rv_threshold: float = 1.5,
) -> dict:
    """Backward-compatible wrapper around BacktestRunner for petroleum.

    Matches the old function signature so that existing callers (scripts,
    notebooks) continue to work without changes.
    """
    config = AssetConfig.petroleum(pair_name)
    runner = BacktestRunner(
        config=config,
        data_dir=data_dir,
        results_dir=results_dir,
        n_eval=n_eval,
        n_paths=n_paths,
        horizons=horizons,
        substeps=substeps,
        base_seed=base_seed,
        eval_granularity=eval_granularity,
        h_method=h_method,
        hedge_clamp=hedge_clamp,
        rv_scaling=rv_scaling,
        rv_lookback=rv_lookback,
        rv_threshold=rv_threshold,
    )
    return runner.run()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Unified model validation backtest v2"
    )
    parser.add_argument(
        "--asset-class", required=True,
        choices=["petroleum", "equities", "crypto"],
        help="Asset class to backtest",
    )
    parser.add_argument(
        "--pair-name", default=None,
        help="Pair name (default: auto from asset class)",
    )
    parser.add_argument(
        "--freq", default="30min",
        help="Bar frequency for equities calibration lookup (default: 30min)",
    )
    parser.add_argument(
        "--vol-model", default=None,
        choices=["cir", "three_halves"],
        help="Volatility model (default: cir for petroleum/equities, "
             "three_halves for crypto)",
    )
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--n-eval", type=int, default=400)
    parser.add_argument("--n-paths", type=int, default=1000)
    parser.add_argument(
        "--horizons", default=None,
        help="Comma-separated horizons in trading days "
             "(default: 1,5,10 for petroleum/equities, 1,3 for crypto)",
    )
    parser.add_argument(
        "--substeps", type=int, default=10,
        help="Euler sub-steps per day (daily eval mode only)",
    )
    parser.add_argument("--seed", type=int, default=42)
    # Coverage improvement flags
    parser.add_argument(
        "--eval-granularity", default="hourly",
        choices=["hourly", "daily"],
        help="Compare against hourly bars (35+ pts) or daily close (6 pts)",
    )
    parser.add_argument(
        "--h-method", default="ensemble",
        help="H estimation: 'ensemble' (median of 5) or 'log_qv' (single)",
    )
    parser.add_argument(
        "--no-hedge-clamp", action="store_true",
        help="Disable hedge ratio clamping",
    )
    parser.add_argument(
        "--no-rv-scaling", action="store_true",
        help="Disable realised-vol scaling",
    )
    parser.add_argument(
        "--rv-lookback", type=int, default=20,
        help="Days for RV scaling lookback",
    )
    parser.add_argument(
        "--rv-threshold", type=float, default=1.5,
        help="RV/theta_CIR ratio threshold for scaling",
    )
    parser.add_argument(
        "--calibrations-override", default=None,
        help="Path to alternative calibrations JSON (e.g. corrected_calibrations.json)",
    )
    parser.add_argument(
        "--output-suffix", default="",
        help="Suffix for output filename (e.g. '_corrected' → backtest_v2_corrected.json)",
    )
    args = parser.parse_args()

    # --- Build AssetConfig ---
    pair_defaults = {
        "petroleum": "petroleum",
        "equities": "V_MA",
        "crypto": "SOL_ETH",
    }
    pair_name = args.pair_name or pair_defaults[args.asset_class]

    vol_model = args.vol_model
    if vol_model is None:
        vol_model = (
            "three_halves" if args.asset_class == "crypto" else "cir"
        )

    if args.asset_class == "petroleum":
        config = AssetConfig.petroleum(pair_name)
    elif args.asset_class == "equities":
        config = AssetConfig.equities(pair_name, args.freq)
    else:
        config = AssetConfig.crypto(pair_name, vol_model)

    # --- Default horizons per asset class ---
    if args.horizons:
        horizons = [int(h.strip()) for h in args.horizons.split(",")]
    else:
        horizons = {
            "petroleum": [1, 5, 10],
            "equities": [1, 5, 10],
            "crypto": [1, 3],
        }[args.asset_class]

    print("=" * 60)
    print("Unified Model Validation Backtest (v2)")
    print(f"  Asset class: {args.asset_class}")
    print(f"  Pair: {pair_name}")
    print(f"  Vol model: {vol_model}")
    print(f"  Horizons: {horizons}")
    print(f"  n_eval: {args.n_eval}, n_paths: {args.n_paths}")
    print(f"  Eval granularity: {args.eval_granularity}")
    print(f"  H method: {args.h_method}")
    print(f"  Hedge clamp: {not args.no_hedge_clamp}")
    print(f"  RV scaling: {not args.no_rv_scaling}")
    print("=" * 60)
    t0 = time.perf_counter()

    if args.calibrations_override:
        print(f"  Calibrations override: {args.calibrations_override}")
    if args.output_suffix:
        print(f"  Output suffix: {args.output_suffix}")

    runner = BacktestRunner(
        config=config,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        n_eval=args.n_eval,
        n_paths=args.n_paths,
        horizons=horizons,
        substeps=args.substeps,
        base_seed=args.seed,
        eval_granularity=args.eval_granularity,
        h_method=args.h_method,
        hedge_clamp=not args.no_hedge_clamp,
        rv_scaling=not args.no_rv_scaling,
        rv_lookback=args.rv_lookback,
        rv_threshold=args.rv_threshold,
        calibrations_override=args.calibrations_override,
        output_suffix=args.output_suffix,
    )
    runner.run()

    elapsed = time.perf_counter() - t0
    print(f"\n  Backtest v2 completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
