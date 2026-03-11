"""Runner: Download + screen candidate crypto pairs.

Usage (on Colab or any machine with internet):
    python -m scripts.pretraining.run_crypto_screening \
        --output results/crypto/screening/ \
        --download \
        --pairs ARB_OP AAVE_UNI BTC_ETH ETH_BNB

Usage (on HPC, data pre-downloaded):
    python -m scripts.pretraining.run_crypto_screening \
        --output results/crypto/screening/ \
        --no-download \
        --data-dir data/crypto/
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import CANDIDATE_PAIRS, PairConfig, ScreeningConfig
from .pair_downloader import PairDataDownloader
from .pair_screener import PairScreener

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_cached_pairs(
    data_dir: str,
    pair_names: List[str],
) -> Dict[str, pd.DataFrame]:
    """Load pre-downloaded pair data from disk.

    Args:
        data_dir: Base data directory (e.g. "data/crypto/").
        pair_names: List of pair names to load.

    Returns:
        {pair_name: DataFrame}.
    """
    results: Dict[str, pd.DataFrame] = {}

    for name in pair_names:
        # Try both lower and original case
        for subdir in [name.lower(), name]:
            path = os.path.join(data_dir, subdir, "bars_5m.csv")
            if os.path.exists(path):
                logger.info("Loading cached data: %s", path)
                df = pd.read_csv(path, parse_dates=["timestamp"])
                results[name] = df
                break
        else:
            logger.warning("No cached data found for %s in %s", name, data_dir)

    return results


def _serialize_value(val):
    """Recursively convert numpy types to native Python types."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, dict):
        return {str(k): _serialize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        converted = [_serialize_value(v) for v in val]
        return converted if isinstance(val, list) else converted
    return val


def _serialize_result(result) -> Dict:
    """Serialize PairScreeningResult to JSON-compatible dict."""
    d = {}
    for key, val in vars(result).items():
        d[key] = _serialize_value(val)
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description="Crypto pair screening pipeline")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument(
        "--download",
        action="store_true",
        default=False,
        help="Download data from Binance (requires internet)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        default=False,
        help="Use cached data only (no internet)",
    )
    parser.add_argument("--data-dir", default="data/crypto/", help="Data directory for cached data")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["ARB_OP", "AAVE_UNI", "BTC_ETH", "ETH_BNB"],
        help="Pair names to screen",
    )
    parser.add_argument("--rolling-window", type=int, default=252)
    parser.add_argument("--min-history", type=int, default=365)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Build pair configs
    pair_map = {p.pair_name: p for p in CANDIDATE_PAIRS}
    selected_pairs = [pair_map[name] for name in args.pairs if name in pair_map]

    if not selected_pairs:
        logger.error("No valid pairs selected. Available: %s", list(pair_map.keys()))
        sys.exit(1)

    # --- Step 1: Get data ---
    if args.download and not args.no_download:
        logger.info("=" * 60)
        logger.info("STEP 1: Downloading data from Binance")
        logger.info("=" * 60)
        downloader = PairDataDownloader(base_dir=args.data_dir)
        pair_data = downloader.download_all_candidates(selected_pairs)
    else:
        logger.info("=" * 60)
        logger.info("STEP 1: Loading cached data")
        logger.info("=" * 60)
        pair_data = _load_cached_pairs(args.data_dir, args.pairs)

    if not pair_data:
        logger.error("No pair data available. Use --download or provide --data-dir.")
        sys.exit(1)

    logger.info("Loaded %d pairs: %s", len(pair_data), list(pair_data.keys()))

    # --- Step 2: Screen all pairs ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Screening pairs")
    logger.info("=" * 60)

    config = ScreeningConfig(
        rolling_window_days=args.rolling_window,
        min_history_days=args.min_history,
    )
    screener = PairScreener(config)
    results = screener.screen_all(pair_data)

    # --- Step 3: Print summary ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("CRYPTO PAIR SCREENING RESULTS")
    logger.info("=" * 60)

    summary_df = screener.summary_table(results)
    # Format for printing
    header = (
        f"{'Rank':>4s}  {'Pair':<12s}  {'Score':>5s}  {'Verdict':<10s}  "
        f"{'EG_p':>6s}  {'Roll_ADF%':>9s}  {'HL(d)':>7s}  "
        f"{'H_ens':>5s}  {'KSS':>4s}  {'n_days':>6s}"
    )
    logger.info(header)
    logger.info("-" * len(header))

    for rank, (_, row) in enumerate(summary_df.iterrows(), 1):
        logger.info(
            f"{rank:>4d}  {row['Pair']:<12s}  {row['Score']:>5.2f}  "
            f"{row['Verdict']:<10s}  {row['EG_p']:>6.3f}  "
            f"{row['Roll_ADF%']:>8.1%}  {row['HL_days']:>7.1f}  "
            f"{row['H_ens']:>5.2f}  {'Yes' if row['KSS_rej'] else 'No':>4s}  "
            f"{row['n_days']:>6d}"
        )

    # Recommendation
    if results:
        best = results[0]
        if best.verdict in ("STRONG", "MODERATE"):
            logger.info("")
            logger.info(
                "RECOMMENDATION: %s (%s — score %.2f)",
                best.pair_name,
                best.verdict,
                best.overall_score,
            )
        else:
            logger.info("")
            logger.info("WARNING: No pair achieved STRONG or MODERATE verdict.")

    # --- Save results ---
    for result in results:
        pair_dir = os.path.join(args.output, result.pair_name)
        os.makedirs(pair_dir, exist_ok=True)
        result_path = os.path.join(pair_dir, "screening_result.json")
        with open(result_path, "w") as f:
            json.dump(_serialize_result(result), f, indent=2)

    # Summary table
    summary_path = os.path.join(args.output, "screening_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "ranked_pairs": [
                    {
                        "rank": i + 1,
                        "pair_name": r.pair_name,
                        "score": r.overall_score,
                        "verdict": r.verdict,
                        "eg_p": r.eg_p_value,
                        "rolling_adf_frac": r.rolling_adf_frac,
                        "half_life_days": r.half_life_days,
                        "H_ensemble": r.H_ensemble,
                        "kss_reject": bool(r.kss_reject),
                        "n_days": r.n_days,
                        "rejection_reasons": r.rejection_reasons,
                    }
                    for i, r in enumerate(results)
                ]
            },
            f,
            indent=2,
        )

    logger.info("")
    logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    main()
