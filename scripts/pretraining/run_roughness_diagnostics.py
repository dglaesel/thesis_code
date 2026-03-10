"""Runner: Multi-scale roughness diagnostics on spread data.

Usage:
    python -m scripts.pretraining.run_roughness_diagnostics \
        --data data/crypto/sol_eth/bars_5m.csv \
        --output results/crypto/sol_eth/roughness/ \
        --pair-name SOL_ETH \
        --freq 5min

    python -m scripts.pretraining.run_roughness_diagnostics \
        --data data/petroleum/hourly.csv \
        --output results/petroleum/roughness/ \
        --pair-name HO_RB \
        --freq 1h
"""

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

from .mfdfa import MFDFA
from .noise_robust_hurst import NoiseRobustHurstEstimator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_spread(
    data_path: str,
    pair_name: str,
    freq: str,
) -> np.ndarray:
    """Load and compute spread from data file.

    Tries to auto-detect column structure:
    - Crypto: [timestamp, close_a, close_b] or [timestamp, ..., close_SOL, close_ETH]
    - Petroleum: [datetime, ..., spread] or compute from HO/RB columns
    """
    df = pd.read_csv(data_path)

    # Try common spread column names
    for col in ["spread", "z_spread", "Z"]:
        if col in df.columns:
            return df[col].dropna().values.astype(np.float64)

    # Try close_a / close_b pattern
    if "close_a" in df.columns and "close_b" in df.columns:
        log_a = np.log(df["close_a"].dropna().values.astype(np.float64))
        log_b = np.log(df["close_b"].dropna().values.astype(np.float64))
        n = min(len(log_a), len(log_b))
        # Simple OLS hedge ratio
        from statsmodels.regression.linear_model import OLS
        from statsmodels.tools import add_constant

        X = add_constant(log_b[:n])
        model = OLS(log_a[:n], X).fit()
        beta = model.params[1]
        return log_a[:n] - beta * log_b[:n]

    # Petroleum: close_HO / close_RB
    ho_cols = [c for c in df.columns if "HO" in c.upper() and "close" in c.lower()]
    rb_cols = [c for c in df.columns if "RB" in c.upper() and "close" in c.lower()]
    if ho_cols and rb_cols:
        log_ho = np.log(df[ho_cols[0]].dropna().values.astype(np.float64))
        log_rb = np.log(df[rb_cols[0]].dropna().values.astype(np.float64))
        n = min(len(log_ho), len(log_rb))
        from statsmodels.regression.linear_model import OLS
        from statsmodels.tools import add_constant

        X = add_constant(log_rb[:n])
        model = OLS(log_ho[:n], X).fit()
        beta = model.params[1]
        return log_ho[:n] - beta * log_rb[:n]

    raise ValueError(
        f"Cannot determine spread columns from {data_path}. "
        f"Columns: {list(df.columns)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-scale roughness diagnostics")
    parser.add_argument("--data", required=True, help="Path to data file (CSV)")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--pair-name", required=True, help="Pair name (e.g. SOL_ETH)")
    parser.add_argument("--freq", default="5min", help="Data frequency")
    parser.add_argument(
        "--q-range",
        nargs=2,
        type=float,
        default=[-5.0, 5.0],
        help="MF-DFA q range",
    )
    parser.add_argument("--n-q", type=int, default=41, help="Number of q values")
    parser.add_argument("--poly-order", type=int, default=2, help="Detrending polynomial order")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # --- Load spread ---
    logger.info("Loading spread from %s", args.data)
    spread = _load_spread(args.data, args.pair_name, args.freq)
    logger.info("Loaded %d observations", len(spread))

    # --- Step 1: Noise-robust Hurst estimation ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 1: Noise-Robust Hurst Estimation")
    logger.info("=" * 60)

    hurst_estimator = NoiseRobustHurstEstimator(
        block_sizes=[5, 10, 20, 50, 100, 200]
    )
    hurst_result = hurst_estimator.estimate(spread)

    logger.info("  Noise variance:   %.6e", hurst_result.noise_variance)
    logger.info("  Signal-to-noise:  %.1f", hurst_result.signal_to_noise)
    logger.info("  H (pre-averaged): %.3f +/- %.3f", hurst_result.H_pre_averaged, hurst_result.H_pre_averaged_se)
    logger.info("")
    logger.info("  Scale-dependent H:")
    for scale, H in sorted(hurst_result.scale_dependent_H.items()):
        logger.info("    scale=%5d:  H = %.3f", scale, H)

    # --- Step 2: MF-DFA ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Multifractal Detrended Fluctuation Analysis")
    logger.info("=" * 60)

    returns = np.diff(spread)
    mfdfa = MFDFA(
        q_range=tuple(args.q_range),
        n_q=args.n_q,
        poly_order=args.poly_order,
    )
    mfdfa_result = mfdfa.fit(returns)

    logger.info("  h(2) = %.3f  (standard Hurst exponent)", mfdfa_result.h_2)
    logger.info("  Δh   = %.3f  (spectrum width)", mfdfa_result.delta_h)
    logger.info(
        "  Multifractal: %s",
        "YES" if mfdfa_result.is_multifractal else "NO",
    )
    logger.info("")
    logger.info("  h(q) table:")
    for q, hq in zip(mfdfa_result.q_values, mfdfa_result.h_q):
        if abs(q) < 0.01 or abs(q - 2.0) < 0.01 or abs(q - round(q)) < 0.01:
            logger.info("    q=%5.1f:  h(q) = %.4f", q, hq)

    # --- Step 3: Verdict ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("VERDICT")
    logger.info("=" * 60)

    if mfdfa_result.is_multifractal:
        logger.info("  MULTIFRACTAL — Δh = %.3f > 0.10 threshold", mfdfa_result.delta_h)
    else:
        logger.info("  MONOFRACTAL — Δh = %.3f <= 0.10 threshold", mfdfa_result.delta_h)

    # Check scale separation
    scales = sorted(hurst_result.scale_dependent_H.keys())
    if len(scales) >= 2:
        H_short = hurst_result.scale_dependent_H[scales[0]]
        H_long = hurst_result.scale_dependent_H[scales[-1]]
        logger.info(
            "  H(short=%d) = %.3f,  H(long=%d) = %.3f",
            scales[0],
            H_short,
            scales[-1],
            H_long,
        )
        if H_short < 0.5 and H_long > 0.5:
            logger.info("  -> ACF mismatch explained by scale separation")
            logger.info("  -> Recommendation: Use scale-dependent H or add supOU component")
        elif abs(H_short - H_long) < 0.05:
            logger.info("  -> H stable across scales. Current model adequate.")
        else:
            logger.info("  -> Moderate scale variation. Consider multi-scale signatures.")

    logger.info("  Microstructure noise variance = %.2e, SNR = %.1f",
                hurst_result.noise_variance, hurst_result.signal_to_noise)

    # --- Save results ---
    output = {
        "pair_name": args.pair_name,
        "freq": args.freq,
        "n_observations": len(spread),
        "hurst": {
            "H_pre_averaged": hurst_result.H_pre_averaged,
            "H_pre_averaged_se": hurst_result.H_pre_averaged_se,
            "noise_variance": hurst_result.noise_variance,
            "signal_to_noise": hurst_result.signal_to_noise,
            "scale_dependent_H": {
                str(k): v for k, v in hurst_result.scale_dependent_H.items()
            },
        },
        "mfdfa": {
            "h_2": mfdfa_result.h_2,
            "delta_h": mfdfa_result.delta_h,
            "is_multifractal": mfdfa_result.is_multifractal,
            "q_values": mfdfa_result.q_values,
            "h_q": mfdfa_result.h_q,
            "tau_q": mfdfa_result.tau_q,
        },
    }

    out_path = os.path.join(args.output, "roughness_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info("")
    logger.info("Saved results to %s", out_path)


if __name__ == "__main__":
    main()
