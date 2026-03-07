"""Regime detection for crypto perpetual futures.

Signals: Hurst gate, correlation monitor, optional HMM.
Compatible with src/risk_overlay.py OverlayDecision interface.

Usage:
    python scripts/crypto/crypto_regime_detector.py --config config/crypto.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from scripts.historical_calibrate import estimate_H_log_qv
from src.risk_overlay import OVERLAYS, OverlayDecision


def hurst_gate(
    spread: np.ndarray,
    lookback_bars: int,
    threshold: float = 0.55,
) -> tuple[bool, float]:
    """Check if Hurst exponent is below threshold (mean-reverting).

    Uses log-QV estimator (same calibrated polynomial as petroleum).
    Returns (pass, H_estimate).
    """
    z = spread[-lookback_bars:] if len(spread) > lookback_bars else spread
    H = estimate_H_log_qv(z)
    if np.isnan(H):
        return True, 0.5
    return H < threshold, float(H)


def correlation_monitor(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    lookback_bars: int,
    min_corr: float = 0.60,
) -> dict:
    """Monitor correlation between asset returns over lookback window."""
    ra = returns_a[-lookback_bars:] if len(returns_a) > lookback_bars else returns_a
    rb = returns_b[-lookback_bars:] if len(returns_b) > lookback_bars else returns_b

    n = min(len(ra), len(rb))
    if n < 10:
        return {"pass": True, "correlation": 0.0, "n_obs": n}

    ra, rb = ra[-n:], rb[-n:]
    corr = float(np.corrcoef(ra, rb)[0, 1])
    return {
        "pass": abs(corr) >= min_corr,
        "correlation": round(corr, 4),
        "n_obs": n,
    }


def hmm_regime(spread: np.ndarray, n_states: int = 2) -> dict:
    """Optional HMM regime detection (requires hmmlearn)."""
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        return {"available": False, "error": "hmmlearn not installed"}

    returns = np.diff(spread).reshape(-1, 1)
    if len(returns) < 100:
        return {"available": True, "error": "insufficient_data"}

    model = GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=100)
    model.fit(returns)
    states = model.predict(returns)
    current_state = int(states[-1])

    # Identify regimes by volatility
    vols = [float(np.sqrt(model.covars_[i][0])) for i in range(n_states)]
    means = [float(model.means_[i][0]) for i in range(n_states)]

    return {
        "available": True,
        "current_state": current_state,
        "n_states": n_states,
        "state_vols": vols,
        "state_means": means,
        "state_fractions": [float(np.mean(states == i)) for i in range(n_states)],
    }


class CryptoRegimeDetector:
    """Regime detector compatible with OverlayDecision interface."""
    name = "crypto_regime"

    def __init__(
        self,
        lookback_bars: int = 8640,
        H_threshold: float = 0.55,
        min_corr: float = 0.60,
        use_hmm: bool = False,
    ):
        self.lookback_bars = lookback_bars
        self.H_threshold = H_threshold
        self.min_corr = min_corr
        self.use_hmm = use_hmm

    def evaluate(
        self,
        spread: np.ndarray,
        window_start: int,
        returns_a: np.ndarray | None = None,
        returns_b: np.ndarray | None = None,
    ) -> OverlayDecision:
        """Evaluate regime for a given window start."""
        z = spread[:window_start]
        if len(z) < 100:
            return OverlayDecision(
                trade=True, sizing=1.0,
                info={"variant": "crypto_regime", "reason": "insufficient_data"},
            )

        # Hurst gate
        h_pass, H = hurst_gate(z, self.lookback_bars, self.H_threshold)

        # Correlation monitor
        corr_info = {"pass": True, "correlation": None}
        if returns_a is not None and returns_b is not None:
            ra = returns_a[:window_start]
            rb = returns_b[:window_start]
            corr_info = correlation_monitor(ra, rb, self.lookback_bars, self.min_corr)

        # HMM (optional)
        hmm_info = {}
        if self.use_hmm:
            hmm_info = hmm_regime(z[-self.lookback_bars:])

        # Decision: trade only if Hurst is favorable AND correlation holds
        trade = h_pass and corr_info["pass"]

        # Sizing: ramp based on how far H is below threshold
        if trade:
            h_margin = max(0.0, self.H_threshold - H) / 0.10
            sizing = float(np.clip(h_margin, 0.10, 1.0))
        else:
            sizing = 0.0

        return OverlayDecision(
            trade=trade,
            sizing=sizing,
            info={
                "variant": "crypto_regime",
                "H": round(H, 4),
                "H_pass": h_pass,
                "correlation": corr_info.get("correlation"),
                "corr_pass": corr_info["pass"],
                "sizing": round(sizing, 4),
                **({f"hmm_{k}": v for k, v in hmm_info.items()} if hmm_info else {}),
            },
        )


# Register in OVERLAYS dict
OVERLAYS["crypto_regime"] = CryptoRegimeDetector


def main():
    parser = argparse.ArgumentParser(description="Regime detection for crypto pair")
    parser.add_argument("--config", default="config/crypto.yaml")
    parser.add_argument("--use-hmm", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    proc_dir = config["data"]["processed_dir"]
    results_dir = config["results"]["root"]
    os.makedirs(results_dir, exist_ok=True)

    bars_path = os.path.join(proc_dir, config["data"]["bars_file"])
    bars = pd.read_parquet(bars_path)
    spread = bars["spread"].values
    n_bars = len(spread)

    # Compute returns for correlation monitor
    returns_a = np.diff(np.log(bars["close_a"].values))
    returns_b = np.diff(np.log(bars["close_b"].values))

    detector = CryptoRegimeDetector(
        lookback_bars=config["K"],
        H_threshold=0.55,
        min_corr=0.60,
        use_hmm=args.use_hmm,
    )

    # Evaluate at regular intervals (every 576 bars = 2 days)
    step = 576
    results = []
    for bar_idx in range(config["K"], n_bars, step):
        decision = detector.evaluate(spread, bar_idx, returns_a, returns_b)
        results.append({
            "bar_index": bar_idx,
            "timestamp": str(bars["timestamp"].iloc[bar_idx]),
            "trade": decision.trade,
            "sizing": decision.sizing,
            **decision.info,
        })

    n_trade = sum(1 for r in results if r["trade"])
    print(f"  {len(results)} windows evaluated")
    print(f"  {n_trade} tradeable ({100 * n_trade / max(len(results), 1):.1f}%)")
    print(f"  {len(results) - n_trade} blocked")

    if results:
        H_vals = [r["H"] for r in results if "H" in r]
        print(f"  H range: [{min(H_vals):.3f}, {max(H_vals):.3f}], mean={np.mean(H_vals):.3f}")

    out_path = os.path.join(results_dir, config["results"]["regimes"])
    with open(out_path, "w") as f:
        json.dump({"n_windows": len(results), "n_tradeable": n_trade, "results": results},
                  f, indent=2, default=str)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
