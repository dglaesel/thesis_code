#!/usr/bin/env python3
"""Asset-agnostic walk-forward evaluation CLI.

Replaces historical_bank_evaluate.py with parameterized AssetConfig.

Usage:
    # Petroleum (default):
    python scripts/run_evaluate.py \
        --asset-class petroleum \
        --data-dir data/historical \
        --results-dir results/historical \
        --config config/historical_bank.yaml \
        --overlay all

    # Equities:
    python scripts/run_evaluate.py \
        --asset-class equities --pair-name V_MA \
        --data-dir data/historical \
        --results-dir results/historical \
        --config config/historical_bank_equities.yaml \
        --overlay all
"""

from __future__ import annotations

import argparse
import os
import sys

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from src.risk_overlay import OVERLAYS
from scripts.training.config import AssetConfig, EvalConfig
from scripts.training.evaluator import BankEvaluator


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Walk-forward bank evaluation (asset-agnostic).")
    p.add_argument("--asset-class", type=str, default="petroleum",
                    choices=["petroleum", "equities", "crypto"])
    p.add_argument("--pair-name", type=str, default=None,
                    help="Pair name (default: petroleum for petroleum, V_MA for equities)")
    p.add_argument("--data-dir", default="data/historical")
    p.add_argument("--results-dir", default="results/historical")
    p.add_argument("--config", default="config/historical_bank.yaml")
    p.add_argument("--runs-root", default="results/phase2/runs")
    p.add_argument("--features-root", default="results/phase2/features")
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--arch", type=str, default="adnn", choices=["alin", "adnn"])
    p.add_argument("--windows", type=str, default=None,
                    help="Override windows (comma-separated). Default: asset-specific.")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--overlay", type=str, default="all",
                    choices=list(OVERLAYS.keys()) + ["all"])
    p.add_argument("--oos-start", type=str, default=None,
                    help="Override OOS start date. Default: asset-specific.")
    p.add_argument("--run-id-prefix", type=str, default="hist_bank_gp")
    p.add_argument("--feature-id-prefix", type=str, default=None,
                    help="Prefix for feature dirs (default: same as run-id-prefix)")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--q-max", type=float, default=None)
    return p.parse_args()


def main():
    args = _parse_args()

    # Build AssetConfig
    if args.asset_class == "petroleum":
        asset = AssetConfig.petroleum(pair_name=args.pair_name or "petroleum")
    elif args.asset_class == "equities":
        asset = AssetConfig.equities(pair_name=args.pair_name or "V_MA")
    elif args.asset_class == "crypto":
        asset = AssetConfig.crypto(pair_name=args.pair_name or "SOL_ETH")
    else:
        raise ValueError(f"Unknown asset class: {args.asset_class}")

    # Windows: CLI override or asset default
    if args.windows:
        windows = tuple(sorted(int(w) for w in args.windows.split(",")))
    else:
        windows = asset.windows_bars

    # OOS start: CLI override or asset default
    oos_start = args.oos_start or asset.oos_start

    # Overlay names
    overlay_names = tuple(OVERLAYS.keys()) if args.overlay == "all" else (args.overlay,)

    eval_config = EvalConfig(
        asset=asset,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_path=args.config,
        runs_root=args.runs_root,
        features_root=args.features_root,
        N=args.N,
        arch=args.arch,
        hidden=args.hidden,
        windows=windows,
        seeds=tuple(sorted(int(s) for s in args.seeds.split(","))),
        overlay_names=overlay_names,
        oos_start=oos_start,
        run_id_prefix=args.run_id_prefix,
        feature_id_prefix=args.feature_id_prefix,
        output_dir=args.output_dir,
        q_max=args.q_max,
    )

    print(f"[run_evaluate] asset={asset.asset_class}/{asset.pair_name}, "
          f"windows={list(windows)}, oos_start={oos_start}")

    evaluator = BankEvaluator(eval_config)
    results = evaluator.run()

    print(f"\n[run_evaluate] Done. {len(results)} overlay(s) evaluated.")


if __name__ == "__main__":
    main()
