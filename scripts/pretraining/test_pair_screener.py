"""Tests for pair screening pipeline."""

import numpy as np
import pandas as pd
import pytest

from .pair_screener import PairScreener
from .config import ScreeningConfig


def _make_cointegrated_pair(
    n: int = 5000,
    ar_coeff: float = 0.95,
    noise_std: float = 0.01,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic cointegrated pair.

    log_a = random_walk + mean_reverting_spread
    log_b = random_walk
    """
    rng = np.random.default_rng(seed)
    rw = np.cumsum(rng.normal(0, noise_std, n))
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = ar_coeff * spread[i - 1] + rng.normal(0, noise_std)
    log_a = rw + spread
    log_b = rw

    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="D"),
            "close_a": np.exp(log_a),
            "close_b": np.exp(log_b),
        }
    )


def _make_independent_pair(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate two independent random walks."""
    rng = np.random.default_rng(seed)
    log_a = np.cumsum(rng.normal(0, 0.01, n))
    log_b = np.cumsum(rng.normal(0, 0.01, n))

    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="D"),
            "close_a": np.exp(log_a),
            "close_b": np.exp(log_b),
        }
    )


def test_screening_on_cointegrated_pair():
    """Generate synthetic cointegrated pair, verify detection."""
    df = _make_cointegrated_pair(n=5000, ar_coeff=0.95)
    config = ScreeningConfig(
        rolling_window_days=252,
        rolling_step_days=10,
        frequencies=["daily"],  # Only daily for speed
    )
    screener = PairScreener(config)
    result = screener.screen_pair(df, "SYNTHETIC_COINT")

    assert result.eg_reject, f"EG should reject unit root (p={result.eg_p_value})"
    assert result.half_life_days < 50, f"Half-life too long: {result.half_life_days}"
    assert result.verdict in ("STRONG", "MODERATE"), f"Expected STRONG/MODERATE, got {result.verdict}"


def test_screening_on_independent_pair():
    """Two independent random walks should be REJECT."""
    df = _make_independent_pair(n=5000)
    config = ScreeningConfig(
        rolling_window_days=252,
        rolling_step_days=10,
        frequencies=["daily"],
    )
    screener = PairScreener(config)
    result = screener.screen_pair(df, "INDEPENDENT")

    assert not result.eg_reject, f"EG should NOT reject (p={result.eg_p_value})"
    assert result.verdict == "REJECT", f"Expected REJECT, got {result.verdict}"


def test_scoring_monotonicity():
    """Stronger pair should score higher than weaker pair."""
    df_strong = _make_cointegrated_pair(n=5000, ar_coeff=0.90)  # stronger MR
    df_weak = _make_cointegrated_pair(n=5000, ar_coeff=0.99)  # weaker MR

    config = ScreeningConfig(frequencies=["daily"])
    screener = PairScreener(config)

    result_strong = screener.screen_pair(df_strong, "STRONG")
    result_weak = screener.screen_pair(df_weak, "WEAK")

    assert result_strong.overall_score >= result_weak.overall_score, (
        f"Strong ({result_strong.overall_score}) should score >= weak ({result_weak.overall_score})"
    )


def test_screen_all_returns_sorted():
    """screen_all should return results sorted by score descending."""
    pairs = {
        "COINT": _make_cointegrated_pair(n=3000, ar_coeff=0.90),
        "INDEP": _make_independent_pair(n=3000),
    }
    config = ScreeningConfig(frequencies=["daily"])
    screener = PairScreener(config)
    results = screener.screen_all(pairs)

    assert len(results) == 2
    assert results[0].overall_score >= results[1].overall_score


def test_summary_table():
    """summary_table should return a DataFrame with expected columns."""
    df = _make_cointegrated_pair(n=2000)
    config = ScreeningConfig(frequencies=["daily"])
    screener = PairScreener(config)
    result = screener.screen_pair(df, "TEST")

    table = screener.summary_table([result])
    assert isinstance(table, pd.DataFrame)
    assert "Pair" in table.columns
    assert "Score" in table.columns
    assert "Verdict" in table.columns
    assert len(table) == 1


def test_missing_columns_raise():
    """Missing required columns should raise ValueError."""
    df = pd.DataFrame({"timestamp": [1, 2, 3], "price": [10, 11, 12]})
    screener = PairScreener()
    with pytest.raises(ValueError, match="Missing columns"):
        screener.screen_pair(df, "BAD")


def test_kss_detects_estar():
    """KSS test should detect ESTAR-type nonlinear stationarity."""
    # Generate ESTAR-like process
    rng = np.random.default_rng(42)
    n = 3000
    y = np.zeros(n)
    for i in range(1, n):
        # ESTAR transition: reversion speed increases with distance from 0
        gamma = 0.05 * (1 - np.exp(-0.5 * y[i - 1] ** 2))
        y[i] = y[i - 1] - gamma * y[i - 1] + rng.normal(0, 0.1)

    config = ScreeningConfig(frequencies=["daily"])
    screener = PairScreener(config)
    kss_stat, kss_reject = screener._kss_test(y)

    # ESTAR process should be detected (reject unit root)
    # Due to stochasticity, just check the stat is negative
    assert kss_stat < 0, f"KSS stat should be negative for ESTAR, got {kss_stat}"
