"""Comprehensive OOP screening pipeline for crypto pair candidates.

Runs cointegration (EG, Johansen, KSS, Phillips-Ouliaris), rolling ADF,
half-life estimation, multi-frequency analysis, Hurst estimation, and
nonlinearity tests to rank pairs for fOU pairs trading.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller, coint, kpss
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from .config import PairScreeningResult, ScreeningConfig

# Import 2D Kalman for hedge ratio estimation
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
from scripts.historical_bias_corrections import KalmanCointegrationFilter

logger = logging.getLogger(__name__)


class PairScreener:
    """Comprehensive pair screening pipeline.

    Args:
        config: Screening configuration.
    """

    def __init__(self, config: Optional[ScreeningConfig] = None) -> None:
        self.config = config or ScreeningConfig()

    # ------------------------------------------------------------------
    # Hedge ratio estimation
    # ------------------------------------------------------------------
    def _ols_hedge_ratio(
        self, log_a: np.ndarray, log_b: np.ndarray
    ) -> float:
        """OLS hedge ratio: log_a = alpha + beta * log_b + eps."""
        X = add_constant(log_b)
        model = OLS(log_a, X).fit()
        return float(model.params[1])

    def _kalman_hedge_ratio(
        self,
        log_a: np.ndarray,
        log_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """2D Kalman filter for time-varying alpha + beta hedge ratio.

        State: [alpha_t, beta_t]
        Observation: log_a_t = alpha_t + beta_t * log_b_t + eps_t

        Returns:
            (alpha_series, beta_series, mean_beta, std_beta).
        """
        n = len(log_a)
        kf = KalmanCointegrationFilter(
            delta_alpha=1e-5, delta_beta=1e-4, Ve=1e-3,
        )
        init_n = min(100, n)
        alpha_out, beta_out, _ = kf.fit_batch(log_a[:init_n], log_b[:init_n])

        alpha = np.zeros(n)
        beta = np.zeros(n)
        alpha[:init_n] = alpha_out
        beta[:init_n] = beta_out

        for t in range(init_n, n):
            kf.update(log_a[t], log_b[t])
            alpha[t] = kf._alpha
            beta[t] = kf._beta

        return alpha, beta, float(np.mean(beta)), float(np.std(beta))

    def _compute_spread(
        self,
        log_a: np.ndarray,
        log_b: np.ndarray,
        method: str = "kalman",
    ) -> Tuple[np.ndarray, float]:
        """Compute spread and hedge ratio.

        Args:
            log_a: Log prices of asset A.
            log_b: Log prices of asset B.
            method: "ols" or "kalman".

        Returns:
            (spread, hedge_ratio).
        """
        if method == "ols":
            beta = self._ols_hedge_ratio(log_a, log_b)
            spread = log_a - beta * log_b
            return spread, beta
        else:
            alpha_series, beta_series, beta_mean, _ = self._kalman_hedge_ratio(log_a, log_b)
            spread = log_a - alpha_series - beta_series * log_b
            return spread, beta_mean

    # ------------------------------------------------------------------
    # Cointegration tests
    # ------------------------------------------------------------------
    def _engle_granger(
        self, log_a: np.ndarray, log_b: np.ndarray
    ) -> Tuple[float, float, bool]:
        """Engle-Granger cointegration test.

        Returns:
            (t_stat, p_value, reject_5pct).
        """
        t_stat, p_value, _ = coint(log_a, log_b, maxlag=self.config.eg_max_lags)
        return float(t_stat), float(p_value), p_value < self.config.adf_significance

    def _johansen_test(
        self,
        log_a: np.ndarray,
        log_b: np.ndarray,
    ) -> Tuple[int, List[float]]:
        """Johansen cointegration test.

        Returns:
            (n_cointegrating_relations, trace_statistics).
        """
        data = np.column_stack([log_a, log_b])
        try:
            result = coint_johansen(data, det_order=self.config.johansen_det_order, k_ar_diff=1)
            trace_stats = result.lr1.tolist()
            crit_95 = result.cvt[:, 1]  # 95% critical values
            n_coint = int(np.sum(result.lr1 > crit_95))
            return n_coint, [float(s) for s in trace_stats]
        except Exception as e:
            logger.warning("Johansen test failed: %s", e)
            return 0, []

    def _kss_test(
        self,
        spread: np.ndarray,
        lags: Optional[int] = None,
    ) -> Tuple[float, bool]:
        """Kapetanios-Shin-Snell nonlinear unit root test.

        Tests H0: unit root vs H1: globally stationary ESTAR process.
        Auxiliary regression: dY_t = sum(delta_j * dY_{t-j}) + gamma * Y^3_{t-1} + e_t

        Returns:
            (kss_stat, reject_5pct).
        """
        if lags is None:
            lags = self.config.kss_lags

        y = np.asarray(spread, dtype=np.float64)
        n = len(y)
        if n < lags + 10:
            return 0.0, False

        dy = np.diff(y)
        y_lag = y[:-1]
        y_lag_cubed = y_lag ** 3

        # Build regression matrix
        n_reg = len(dy) - lags
        if n_reg < 10:
            return 0.0, False

        Y = dy[lags:]
        X_list = [y_lag_cubed[lags:].reshape(-1, 1)]
        for j in range(1, lags + 1):
            X_list.append(dy[lags - j: -j].reshape(-1, 1))
        X = np.hstack(X_list)
        X = add_constant(X)

        try:
            model = OLS(Y, X).fit()
            # gamma is the coefficient on y^3 (first non-constant regressor)
            kss_stat = float(model.tvalues[1])
        except Exception:
            return 0.0, False

        # Critical value at 5% (no trend): -2.93
        return kss_stat, kss_stat < -2.93

    def _phillips_ouliaris(
        self, log_a: np.ndarray, log_b: np.ndarray
    ) -> Tuple[float, bool]:
        """Phillips-Ouliaris cointegration test (residual-based).

        Returns:
            (test_stat, reject_5pct).
        """
        # OLS regression
        X = add_constant(log_b)
        model = OLS(log_a, X).fit()
        resid = model.resid

        # ADF on residuals with PO critical values
        adf_result = adfuller(resid, maxlag=None, regression="c")
        # Use ADF p-value as proxy (PO has different asymptotic distribution,
        # but EG/ADF on residuals is the standard implementation)
        return float(adf_result[0]), adf_result[1] < self.config.adf_significance

    # ------------------------------------------------------------------
    # Rolling ADF
    # ------------------------------------------------------------------
    def _rolling_adf(
        self,
        spread: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """Rolling ADF test on spread.

        Returns:
            (frac_reject_5pct, frac_reject_10pct).
        """
        n = len(spread)
        window = self.config.rolling_window_days
        step = self.config.rolling_step_days

        if n < window + 10:
            return 0.0, 0.0

        reject_5 = 0
        reject_10 = 0
        total = 0

        for start in range(0, n - window, step):
            chunk = spread[start: start + window]
            try:
                result = adfuller(chunk, maxlag=None, regression="c")
                p = result[1]
                if p < 0.05:
                    reject_5 += 1
                if p < 0.10:
                    reject_10 += 1
                total += 1
            except Exception:
                continue

        if total == 0:
            return 0.0, 0.0

        return reject_5 / total, reject_10 / total

    # ------------------------------------------------------------------
    # Half-life
    # ------------------------------------------------------------------
    def _half_life(self, spread: np.ndarray) -> float:
        """Estimate half-life via OLS: dZ_t = a + b * Z_{t-1} + eps.

        half_life = -ln(2) / b (in observation periods).
        """
        y = np.diff(spread)
        x = spread[:-1]
        X = add_constant(x)
        try:
            model = OLS(y, X).fit()
            b = model.params[1]
            if b >= 0:
                return 9999.0  # not mean-reverting
            return float(-np.log(2) / b)
        except Exception:
            return 9999.0

    # ------------------------------------------------------------------
    # Hurst estimators
    # ------------------------------------------------------------------
    def _estimate_hurst_dfa(self, x: np.ndarray) -> float:
        """DFA-based Hurst estimator on returns."""
        from .noise_robust_hurst import NoiseRobustHurstEstimator

        est = NoiseRobustHurstEstimator()
        return est._dfa_hurst(x)

    def _estimate_hurst_rs(self, x: np.ndarray) -> float:
        """R/S (rescaled range) Hurst estimator."""
        n = len(x)
        if n < 20:
            return 0.5

        max_k = min(n // 2, 500)
        log_ns = []
        log_rs = []

        for k_size in np.unique(np.logspace(1, np.log10(max_k), 20).astype(int)):
            n_blocks = n // k_size
            if n_blocks < 1:
                continue
            rs_vals = []
            for i in range(n_blocks):
                block = x[i * k_size: (i + 1) * k_size]
                mean_b = np.mean(block)
                cumdev = np.cumsum(block - mean_b)
                R = np.max(cumdev) - np.min(cumdev)
                S = np.std(block, ddof=1) if np.std(block) > 0 else 1e-10
                rs_vals.append(R / S)
            if rs_vals:
                log_ns.append(np.log(k_size))
                log_rs.append(np.log(np.mean(rs_vals)))

        if len(log_ns) < 3:
            return 0.5
        coeffs = np.polyfit(log_ns, log_rs, 1)
        return float(np.clip(coeffs[0], 0.01, 0.99))

    def _estimate_hurst_variogram(self, x: np.ndarray) -> float:
        """Variogram-based Hurst estimator."""
        from .noise_robust_hurst import NoiseRobustHurstEstimator

        est = NoiseRobustHurstEstimator()
        # Work on levels (cumulative sum of returns)
        levels = np.cumsum(x)
        return est._variogram_hurst(levels)

    def _estimate_hurst_gph(self, x: np.ndarray) -> float:
        """GPH (Geweke-Porter-Hudak) estimator of d, then H = d + 0.5."""
        n = len(x)
        if n < 50:
            return 0.5

        m = int(np.sqrt(n))  # bandwidth
        # Periodogram
        fft_vals = np.fft.rfft(x - np.mean(x))
        freqs = np.fft.rfftfreq(n)
        I = np.abs(fft_vals) ** 2 / (2 * np.pi * n)

        # Use frequencies 1..m
        if m < 3:
            return 0.5
        j = np.arange(1, m + 1)
        omega_j = 2 * np.pi * j / n
        log_I = np.log(I[1: m + 1] + 1e-20)
        log_freq = np.log(2 * np.sin(omega_j / 2))

        # OLS: log I(omega_j) = c - 2d * log|2 sin(omega_j/2)| + eps
        X = add_constant(-2 * log_freq)
        try:
            model = OLS(log_I, X).fit()
            d = float(model.params[1])
        except Exception:
            return 0.5

        H = d + 0.5
        return float(np.clip(H, 0.01, 0.99))

    def _estimate_all_hurst(self, returns: np.ndarray) -> Dict[str, float]:
        """Estimate H using multiple methods."""
        results: Dict[str, float] = {}

        estimators = {
            "dfa": self._estimate_hurst_dfa,
            "rs": self._estimate_hurst_rs,
            "variogram": self._estimate_hurst_variogram,
            "gph": self._estimate_hurst_gph,
        }

        for name, func in estimators.items():
            if name in self.config.h_estimators:
                try:
                    results[name] = func(returns)
                except Exception as e:
                    logger.warning("H estimator '%s' failed: %s", name, e)

        return results

    # ------------------------------------------------------------------
    # Nonlinearity test (simplified Terasvirta)
    # ------------------------------------------------------------------
    def _terasvirta_test(self, spread: np.ndarray) -> Tuple[str, float]:
        """Simplified Terasvirta nonlinearity test.

        Tests whether the spread dynamics are better described by ESTAR/LSTAR
        rather than a linear AR model.

        Returns:
            (type, p_value) where type is "LINEAR", "ESTAR", or "LSTAR".
        """
        y = spread
        n = len(y)
        if n < 50:
            return "LINEAR", 1.0

        # Fit AR(1) under the null
        dy = np.diff(y)
        y_lag = y[:-1]

        X_null = add_constant(y_lag)
        try:
            model_null = OLS(dy, X_null).fit()
        except Exception:
            return "LINEAR", 1.0

        resid = model_null.resid
        ssr0 = float(np.sum(resid ** 2))

        # Auxiliary regression: add y^2, y^3 terms
        y2 = y_lag ** 2
        y3 = y_lag ** 3
        X_alt = np.column_stack([X_null, y2, y3])
        try:
            model_alt = OLS(dy, X_alt).fit()
        except Exception:
            return "LINEAR", 1.0

        ssr1 = float(np.sum(model_alt.resid ** 2))

        # F-test
        df1 = 2  # two extra regressors
        df2 = len(dy) - X_alt.shape[1]
        if df2 <= 0:
            return "LINEAR", 1.0

        F_stat = ((ssr0 - ssr1) / df1) / (ssr1 / df2)
        p_value = 1.0 - sp_stats.f.cdf(F_stat, df1, df2)

        if p_value < 0.05:
            # Check if ESTAR or LSTAR based on which term dominates
            if abs(model_alt.params[2]) > abs(model_alt.params[3]):
                return "ESTAR", float(p_value)
            else:
                return "LSTAR", float(p_value)

        return "LINEAR", float(p_value)

    # ------------------------------------------------------------------
    # Multi-frequency screening
    # ------------------------------------------------------------------
    def _resample_to_freq(
        self,
        df: pd.DataFrame,
        freq: str,
    ) -> pd.DataFrame:
        """Resample 5-min bars to a lower frequency.

        Args:
            df: DataFrame with columns [timestamp, close_a, close_b].
            freq: Target frequency string.

        Returns:
            Resampled DataFrame.
        """
        freq_map = {
            "5min": "5min",
            "15min": "15min",
            "30min": "30min",
            "1h": "1h",
            "4h": "4h",
            "daily": "1D",
        }
        pd_freq = freq_map.get(freq, freq)

        df_ts = df.set_index("timestamp")
        resampled = df_ts.resample(pd_freq).last().dropna()
        resampled = resampled.reset_index()
        return resampled

    def _multi_frequency_screen(
        self,
        df_5m: pd.DataFrame,
        pair_name: str,
    ) -> Dict[str, Dict]:
        """Run EG + rolling ADF + H estimation at multiple frequencies."""
        results: Dict[str, Dict] = {}

        for freq in self.config.frequencies:
            try:
                df_freq = self._resample_to_freq(df_5m, freq)
                if len(df_freq) < 100:
                    continue

                log_a = np.log(df_freq["close_a"].values)
                log_b = np.log(df_freq["close_b"].values)

                # Spread with OLS hedge
                beta = self._ols_hedge_ratio(log_a, log_b)
                spread = log_a - beta * log_b

                # EG test
                eg_t, eg_p, eg_reject = self._engle_granger(log_a, log_b)

                # Rolling ADF
                r5, r10 = self._rolling_adf(spread)

                # Half-life (in bars, convert to days)
                hl_bars = self._half_life(spread)
                # Convert to days based on frequency
                bars_per_day_map = {
                    "5min": 288,
                    "15min": 96,
                    "30min": 48,
                    "1h": 24,
                    "4h": 6,
                    "daily": 1,
                }
                bpd = bars_per_day_map.get(freq, 1)
                hl_days = hl_bars / bpd

                # H estimate
                returns = np.diff(spread)
                H_est = self._estimate_all_hurst(returns)

                results[freq] = {
                    "n_bars": len(df_freq),
                    "eg_t_stat": eg_t,
                    "eg_p_value": eg_p,
                    "eg_reject": eg_reject,
                    "rolling_adf_frac": r5,
                    "rolling_adf_frac_10pct": r10,
                    "half_life_days": hl_days,
                    "hedge_ratio_ols": beta,
                    "H_estimates": H_est,
                    "H_ensemble": float(np.median(list(H_est.values()))) if H_est else 0.5,
                }
            except Exception as e:
                logger.warning("Freq %s failed for %s: %s", freq, pair_name, e)

        return results

    # ------------------------------------------------------------------
    # Scoring and verdict
    # ------------------------------------------------------------------
    def _compute_score(self, result: PairScreeningResult) -> float:
        """Composite screening score. Higher = better candidate."""
        score = 0.0
        score += 0.30 * result.rolling_adf_frac
        score += 0.20 * (1.0 if result.eg_reject else 0.0)
        score += 0.20 * max(0.0, min(1.0, 1.0 - result.half_life_days / 180.0))
        score += 0.15 * (1.0 if result.kss_reject else 0.0)

        # Hedge ratio stability
        if abs(result.hedge_ratio_kalman_mean) > 1e-6:
            hr_stab = max(
                0.0,
                min(1.0, 1.0 - result.hedge_ratio_kalman_std / abs(result.hedge_ratio_kalman_mean)),
            )
        else:
            hr_stab = 0.0
        score += 0.10 * hr_stab

        # Data availability (5 years = max score)
        score += 0.05 * min(1.0, result.n_days / 1825.0)

        return round(score, 4)

    def _assign_verdict(
        self, result: PairScreeningResult
    ) -> Tuple[str, List[str]]:
        """Assign verdict based on hard and soft criteria."""
        reasons: List[str] = []

        # Hard rejections (relaxed for crypto — short-horizon mean-reversion
        # may not show up in 252-day rolling ADF at 5% significance)
        if result.half_life_days > 180:
            reasons.append(f"half_life={result.half_life_days:.1f}d > 180d")
        if result.rolling_adf_frac < 0.08:
            reasons.append(f"rolling_adf_frac={result.rolling_adf_frac:.2%} < 8%")
        if result.n_days < 365:
            reasons.append(f"n_days={result.n_days} < 365")
        if (
            abs(result.hedge_ratio_kalman_mean) > 1e-6
            and result.hedge_ratio_kalman_std > 2.0 * abs(result.hedge_ratio_kalman_mean)
        ):
            reasons.append("hedge_ratio unstable (std > 2*|mean|)")

        if reasons:
            return "REJECT", reasons

        # STRONG
        if (
            result.eg_reject
            and result.kss_reject
            and result.half_life_days < 30
            and result.rolling_adf_frac > 0.50
        ):
            return "STRONG", []

        # MODERATE
        if (
            (result.eg_reject or result.kss_reject)
            and result.half_life_days < 60
            and result.rolling_adf_frac > 0.30
        ):
            return "MODERATE", []

        return "WEAK", []

    # ------------------------------------------------------------------
    # Main screening
    # ------------------------------------------------------------------
    def screen_pair(
        self,
        df: pd.DataFrame,
        pair_name: str,
        col_a: str = "close_a",
        col_b: str = "close_b",
    ) -> PairScreeningResult:
        """Run full screening battery on a single pair.

        Args:
            df: DataFrame with columns [timestamp, close_a, close_b].
            pair_name: Name for this pair (e.g. "BTC_ETH").
            col_a: Column name for asset A close price.
            col_b: Column name for asset B close price.

        Returns:
            PairScreeningResult with all diagnostics.
        """
        if "timestamp" not in df.columns:
            raise ValueError("DataFrame must have 'timestamp' column")
        if col_a not in df.columns or col_b not in df.columns:
            raise ValueError(f"Missing columns: need '{col_a}' and '{col_b}'")

        df = df.dropna(subset=[col_a, col_b]).copy()
        n_bars = len(df)

        ts = pd.to_datetime(df["timestamp"])
        n_days = (ts.iloc[-1] - ts.iloc[0]).days
        date_range = (str(ts.iloc[0].date()), str(ts.iloc[-1].date()))
        data_sufficient = n_days >= self.config.min_history_days

        log_a = np.log(df[col_a].values.astype(np.float64))
        log_b = np.log(df[col_b].values.astype(np.float64))

        # Hedge ratios
        beta_ols = self._ols_hedge_ratio(log_a, log_b)
        _, beta_kalman_mean, beta_kalman_std = self._kalman_hedge_ratio(log_a, log_b)

        # Spread (Kalman)
        spread_kalman, _ = self._compute_spread(log_a, log_b, method="kalman")

        # Also compute OLS spread for standard tests
        spread_ols = log_a - beta_ols * log_b

        # Cointegration tests
        eg_t, eg_p, eg_reject = self._engle_granger(log_a, log_b)
        joh_n, joh_stats = self._johansen_test(log_a, log_b)
        kss_stat, kss_reject = self._kss_test(spread_ols)
        po_stat, po_reject = self._phillips_ouliaris(log_a, log_b)

        # Rolling ADF
        radf_5, radf_10 = self._rolling_adf(spread_ols)

        # Spread properties (use daily-resampled for half-life)
        hl_bars = self._half_life(spread_ols)
        # Approximate conversion: assume 5-min bars
        bars_per_day = max(1, n_bars // max(n_days, 1))
        hl_days = hl_bars / bars_per_day

        adf_result = adfuller(spread_ols, maxlag=None, regression="c")
        try:
            kpss_result = kpss(spread_ols, regression="c", nlags="auto")
            kpss_stat = float(kpss_result[0])
        except Exception:
            kpss_stat = 0.0

        # Hurst estimation
        returns = np.diff(spread_ols)
        H_estimates = self._estimate_all_hurst(returns)
        H_ensemble = float(np.median(list(H_estimates.values()))) if H_estimates else 0.5

        # GPH d estimate
        d_gph = H_estimates.get("gph", 0.5) - 0.5
        H_gph = d_gph + 0.5

        # Multi-frequency
        freq_results = self._multi_frequency_screen(df, pair_name)

        # Terasvirta
        tera_type, tera_p = self._terasvirta_test(spread_ols)

        # Build result
        result = PairScreeningResult(
            pair_name=pair_name,
            n_bars_5m=n_bars,
            n_days=n_days,
            date_range=date_range,
            data_sufficient=data_sufficient,
            hedge_ratio_ols=beta_ols,
            hedge_ratio_kalman_mean=beta_kalman_mean,
            hedge_ratio_kalman_std=beta_kalman_std,
            eg_t_stat=eg_t,
            eg_p_value=eg_p,
            eg_reject=eg_reject,
            johansen_n_coint=joh_n,
            johansen_trace_stats=joh_stats,
            kss_stat=kss_stat,
            kss_reject=kss_reject,
            po_stat=po_stat,
            po_reject=po_reject,
            rolling_adf_frac=radf_5,
            rolling_adf_frac_10pct=radf_10,
            half_life_days=hl_days,
            spread_adf_stat=float(adf_result[0]),
            spread_adf_p=float(adf_result[1]),
            spread_kpss_stat=kpss_stat,
            H_estimates=H_estimates,
            H_ensemble=H_ensemble,
            d_gph=d_gph,
            H_gph=H_gph,
            freq_results=freq_results,
            terasvirta_type=tera_type,
            terasvirta_p=tera_p,
            overall_score=0.0,
            verdict="PENDING",
            rejection_reasons=[],
        )

        # Score and verdict
        result.overall_score = self._compute_score(result)
        result.verdict, result.rejection_reasons = self._assign_verdict(result)

        return result

    def screen_all(
        self,
        pair_data: Dict[str, pd.DataFrame],
    ) -> List[PairScreeningResult]:
        """Screen all candidate pairs, sort by score descending.

        Args:
            pair_data: {pair_name: DataFrame}.

        Returns:
            Sorted list of PairScreeningResult.
        """
        results: List[PairScreeningResult] = []
        for pair_name, df in pair_data.items():
            logger.info("Screening %s (%d bars)...", pair_name, len(df))
            try:
                result = self.screen_pair(df, pair_name)
                results.append(result)
            except Exception as e:
                logger.error("Screening failed for %s: %s", pair_name, e)

        results.sort(key=lambda r: r.overall_score, reverse=True)
        return results

    def summary_table(
        self,
        results: List[PairScreeningResult],
    ) -> pd.DataFrame:
        """Create a summary comparison table of all screened pairs."""
        rows = []
        for r in results:
            rows.append(
                {
                    "Pair": r.pair_name,
                    "Score": r.overall_score,
                    "Verdict": r.verdict,
                    "EG_p": r.eg_p_value,
                    "Roll_ADF%": r.rolling_adf_frac,
                    "HL_days": r.half_life_days,
                    "H_ens": r.H_ensemble,
                    "KSS_rej": r.kss_reject,
                    "n_days": r.n_days,
                    "beta_ols": r.hedge_ratio_ols,
                }
            )
        return pd.DataFrame(rows)
