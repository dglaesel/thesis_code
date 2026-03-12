"""Runner: Apply CIR bias correction + ACI to existing calibration/backtest results.

Usage:
    python -m scripts.pretraining.run_cir_fixes \
        --calibrations results/crypto/sol_eth/calibrations.json \
        --backtest results/crypto/sol_eth/backtest_v2_cir.json \
        --output results/crypto/sol_eth/cir_fixes/ \
        --n-bootstrap 500 \
        --asset-class crypto

    python -m scripts.pretraining.run_cir_fixes \
        --calibrations results/petroleum/calibrations.json \
        --backtest results/petroleum/backtest_v2.json \
        --output results/petroleum/cir_fixes/ \
        --asset-class petroleum
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from .adaptive_conformal import ACIConfig, AdaptiveConformalInference
from .cir_bias_correction import CIRBiasCorrector, CIRParams
from .config import CIRBiasCorrectionResult

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _correct_single_cal(
    args: Tuple[int, Dict[str, Any], int, int, float, int],
) -> Tuple[int, Dict[str, Any], bool, float, float, float]:
    """Worker function: correct a single calibration point.

    Args:
        args: (index, cal_dict, n_bootstrap, seed, dt, n_obs)

    Returns:
        (index, corrected_cal, success, bias_alpha, bias_theta, bias_xi)
    """
    i, cal, n_bootstrap, seed, dt, n_obs = args

    alpha = cal.get("alpha_cir")
    theta = cal.get("theta_cir")
    xi = cal.get("xi_cir")

    # Fallback: reverse-map from 3/2 params (crypto_calibrate.py output)
    if alpha is None and cal.get("alpha_32") is not None:
        alpha = cal["alpha_32"]
        theta = cal.get("theta_equiv")
        if theta is not None and theta > 1e-12:
            xi = cal.get("xi_32", 0) * np.sqrt(theta)
        else:
            xi = cal.get("xi_32")

    if alpha is None or theta is None or xi is None:
        return (i, cal, False, 0.0, 0.0, 0.0)

    try:
        corrector = CIRBiasCorrector(n_bootstrap=n_bootstrap, seed=seed)
        mle = CIRParams(alpha=alpha, theta=theta, xi=xi)
        V0 = cal.get("V0_cir", theta)
        V_sim = corrector.simulate_exact(mle, V0, n_obs, dt, seed + i)
        result = corrector.correct(V_sim, dt, mle)

        cal_corrected = dict(cal)
        cal_corrected["alpha_cir_corrected"] = result.corrected.alpha
        cal_corrected["theta_cir_corrected"] = result.corrected.theta
        cal_corrected["xi_cir_corrected"] = result.corrected.xi
        cal_corrected["feller_ratio_original"] = result.feller_ratio_original
        cal_corrected["feller_ratio_corrected"] = result.feller_ratio_corrected

        return (i, cal_corrected, True, result.bias.alpha, result.bias.theta, result.bias.xi)
    except Exception:
        return (i, cal, False, 0.0, 0.0, 0.0)


def _apply_bias_correction(
    calibrations: List[Dict[str, Any]],
    n_bootstrap: int,
    seed: int,
    dt: float,
    n_obs: int = 252,
    n_workers: int = 1,
) -> Dict[str, Any]:
    """Apply bootstrap bias correction to all calibrations with CIR params.

    Args:
        calibrations: List of calibration dicts from calibrations.json.
        n_bootstrap: Number of bootstrap reps.
        seed: Random seed.
        dt: Sampling interval (1/252 for daily RV).
        n_obs: Number of observations in CIR estimation window (default 252).
        n_workers: Number of parallel workers (default 1 = serial).

    Returns:
        Dict with corrected calibrations and aggregate bias summary.
    """
    work_items = [
        (i, cal, n_bootstrap, seed, dt, n_obs) for i, cal in enumerate(calibrations)
    ]

    n_total = len(calibrations)
    logger.info("  Correcting %d calibrations with %d worker(s)...", n_total, n_workers)

    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            results = pool.map(_correct_single_cal, work_items)
    else:
        results = [_correct_single_cal(item) for item in work_items]

    # Sort by original index to preserve order
    results.sort(key=lambda x: x[0])

    corrected_cals: List[Dict[str, Any]] = []
    bias_alphas: List[float] = []
    bias_thetas: List[float] = []
    bias_xis: List[float] = []
    n_processed = 0
    n_skipped = 0

    for idx, cal_out, success, ba, bt, bx in results:
        corrected_cals.append(cal_out)
        if success:
            n_processed += 1
            bias_alphas.append(ba)
            bias_thetas.append(bt)
            bias_xis.append(bx)
        else:
            n_skipped += 1

    # Aggregate bias summary
    summary = {
        "n_processed": n_processed,
        "n_skipped": n_skipped,
        "n_total": n_total,
    }
    if bias_alphas:
        summary["mean_bias_alpha"] = float(np.mean(bias_alphas))
        summary["mean_bias_theta"] = float(np.mean(bias_thetas))
        summary["mean_bias_xi"] = float(np.mean(bias_xis))
        summary["std_bias_alpha"] = float(np.std(bias_alphas))
        summary["std_bias_theta"] = float(np.std(bias_thetas))
        summary["std_bias_xi"] = float(np.std(bias_xis))
        # Percentage change
        orig_xis = [
            c.get("xi_cir") or (c.get("xi_32", 0) * np.sqrt(c.get("theta_equiv", 1)))
            for c in calibrations
            if c.get("xi_cir") is not None or c.get("xi_32") is not None
        ]
        if orig_xis:
            summary["pct_change_xi"] = float(
                np.mean(bias_xis) / np.mean(orig_xis) * 100
            )

    return {"corrected_calibrations": corrected_cals, "bias_summary": summary}


def _apply_aci(
    backtest_path: str,
    horizons: List[str],
    gamma_candidates: List[float],
) -> Dict[str, Any]:
    """Apply ACI to backtest results for multiple horizons.

    Args:
        backtest_path: Path to backtest_v2.json.
        horizons: List of horizon keys (e.g. ["horizon_1d", "horizon_5d"]).
        gamma_candidates: Learning rate candidates for gamma selection.

    Returns:
        Dict with ACI results per horizon.
    """
    results: Dict[str, Any] = {}

    with open(backtest_path, "r") as f:
        backtest = json.load(f)

    for horizon in horizons:
        if horizon not in backtest:
            logger.warning("Horizon '%s' not in backtest, skipping", horizon)
            continue

        windows = backtest[horizon].get("windows", [])
        coverages = np.array(
            [w["coverage_90"] for w in windows if "coverage_90" in w],
            dtype=np.float64,
        )

        if len(coverages) < 10:
            logger.warning("Only %d windows for %s, skipping ACI", len(coverages), horizon)
            continue

        # Select gamma
        best_gamma, test_result = AdaptiveConformalInference.select_gamma(
            coverages, candidates=gamma_candidates
        )

        # Full ACI
        cfg = ACIConfig(gamma=best_gamma)
        aci = AdaptiveConformalInference(cfg)
        full_result = aci.fit(coverages)

        results[horizon] = {
            "n_windows": len(coverages),
            "original_mean_coverage": float(np.mean(coverages)),
            "adapted_coverage": full_result.adapted_coverage,
            "gamma_selected": best_gamma,
            "coverage_improvement": full_result.adapted_coverage - full_result.original_coverage,
            "adapted_alphas_summary": {
                "mean": float(np.mean(full_result.adapted_alphas)),
                "std": float(np.std(full_result.adapted_alphas)),
                "min": float(np.min(full_result.adapted_alphas)),
                "max": float(np.max(full_result.adapted_alphas)),
            },
        }

        logger.info(
            "  %s: coverage %.3f -> %.3f (gamma=%.4f)",
            horizon,
            float(np.mean(coverages)),
            full_result.adapted_coverage,
            best_gamma,
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="CIR bias correction + ACI")
    parser.add_argument("--calibrations", required=True, help="Path to calibrations.json")
    parser.add_argument("--backtest", required=True, help="Path to backtest_v2.json")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--asset-class",
        choices=["petroleum", "crypto", "equities"],
        default="petroleum",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        default=["horizon_1d", "horizon_5d", "horizon_10d"],
    )
    parser.add_argument(
        "--n-obs",
        type=int,
        default=252,
        help="Number of observations in CIR estimation window (default 252 = lookback_cir)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel workers (0 = all CPUs, 1 = serial)",
    )
    args = parser.parse_args()

    if args.workers <= 0:
        args.workers = mp.cpu_count()

    os.makedirs(args.output, exist_ok=True)

    # Sampling interval: CIR is always fitted on daily RV via calibrate_cir_log_ou
    # which uses dt=1/252 regardless of the underlying bar frequency.
    dt_map = {
        "petroleum": 1.0 / 252,  # daily RV (NOT hourly spread)
        "crypto": 1.0 / 365,  # daily RV
        "equities": 1.0 / 252,  # daily RV
    }
    dt = dt_map[args.asset_class]

    # --- Step 1: Bias correction ---
    logger.info("=" * 60)
    logger.info("STEP 1: CIR Bootstrap Bias Correction")
    logger.info("=" * 60)

    with open(args.calibrations, "r") as f:
        cal_data = json.load(f)

    if isinstance(cal_data, list):
        cals = cal_data
    elif isinstance(cal_data, dict):
        cals = cal_data.get("calibrations", [cal_data])
    else:
        cals = [cal_data]

    correction_result = _apply_bias_correction(
        cals, args.n_bootstrap, args.seed, dt,
        n_obs=args.n_obs, n_workers=args.workers,
    )

    # Save corrected calibrations (wrap in same format as original)
    corr_path = os.path.join(args.output, "corrected_calibrations.json")
    corrected_cals = correction_result["corrected_calibrations"]
    if isinstance(cal_data, dict) and "calibrations" in cal_data:
        corr_output = {**cal_data, "calibrations": corrected_cals}
    else:
        corr_output = corrected_cals
    with open(corr_path, "w") as f:
        json.dump(corr_output, f, indent=2)
    logger.info("Saved corrected calibrations to %s", corr_path)

    # Save bias summary
    bias_path = os.path.join(args.output, "bias_summary.json")
    with open(bias_path, "w") as f:
        json.dump(correction_result["bias_summary"], f, indent=2)

    summary = correction_result["bias_summary"]
    logger.info("Bias summary:")
    logger.info("  Processed: %d / %d", summary["n_processed"], summary["n_total"])
    if "mean_bias_xi" in summary:
        logger.info("  Mean bias xi: %.6f (%.1f%%)", summary["mean_bias_xi"], summary.get("pct_change_xi", 0))
        logger.info("  Mean bias alpha: %.6f", summary["mean_bias_alpha"])
        logger.info("  Mean bias theta: %.6f", summary["mean_bias_theta"])

    # --- Step 2: ACI ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("STEP 2: Adaptive Conformal Inference")
    logger.info("=" * 60)

    if os.path.exists(args.backtest):
        aci_results = _apply_aci(
            args.backtest,
            args.horizons,
            [0.001, 0.005, 0.01, 0.02, 0.05],
        )

        aci_path = os.path.join(args.output, "aci_results.json")
        with open(aci_path, "w") as f:
            json.dump(aci_results, f, indent=2)
        logger.info("Saved ACI results to %s", aci_path)
    else:
        logger.warning("Backtest file not found: %s", args.backtest)

    logger.info("")
    logger.info("Done. All results saved to %s", args.output)


if __name__ == "__main__":
    main()
