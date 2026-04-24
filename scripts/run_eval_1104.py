#!/usr/bin/env python3
"""Asset-agnostic walk-forward evaluation runner (April 2026 reset).

Runs BOTH the episodic evaluator and the carry-forward evaluator on the
same policy bank, then writes a unified output tree.

Differences from `run_evaluate.py` / `run_evaluate_carryforward.py`:
  - K and T are read from the training YAML (not hardcoded to 500)
  - Single invocation does both modes back-to-back
  - Episodic mode applies training alpha at every episode end (exactly
    matches training conditions)
  - Carry-forward mode applies training alpha ONLY at the final episode end
  - Strategies include no_trade, ou_linear, zscore, buy_hold, signature.
    LSTM is wired in via LSTMPolicyBank but disabled until a petroleum
    LSTM bank exists (pass --enable-lstm to switch on).
  - Output goes to a single top-level directory with both modes' JSONs
    and a combined summary.json

Usage (petroleum Q-MAX on HPC):
    python scripts/run_eval_1104.py \\
        --asset-class petroleum \\
        --config config/historical_bank_qmax.yaml \\
        --runs-root results/phase2/runs_qmax \\
        --run-id-prefix petro_qm_gp \\
        --output-dir historicalstudy_petro/results/qmax_1104

Usage (Visa/Mastercard equities later):
    python scripts/run_eval_1104.py \\
        --asset-class equities --pair-name V_MA \\
        --config config/historical_bank_equities_qmax.yaml \\
        --runs-root results/equities/V_MA/runs_qmax \\
        --run-id-prefix eq_vma_qm_gp \\
        --output-dir historicalstudy_equities/results/vma_qmax_1104
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.training.config import AssetConfig, EvalConfig
from scripts.training.evaluator_v2 import (
    DynamicsConfig,
    SignaturePolicyBank,
    LSTMPolicyBank,
    NoTradeStrategy,
    OULinearStrategy,
    ZScoreStrategy,
    BuyHoldStrategy,
    SignaturePolicyStrategy,
    LSTMPolicyStrategy,
    EpisodicEvaluator,
    CarryForwardEvaluator,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Walk-forward evaluation v2 (episodic + carry-forward, "
                    "K from config, asset-agnostic).",
    )
    p.add_argument("--asset-class", type=str, default="petroleum",
                    choices=["petroleum", "equities", "crypto"])
    p.add_argument("--pair-name", type=str, default=None,
                    help="Pair name (petroleum/V_MA/SOL_ETH). Defaults to the "
                         "asset-class's canonical pair.")
    p.add_argument("--data-dir", type=str, default="data/historical")
    p.add_argument("--results-dir", type=str, default="results/historical")
    p.add_argument("--config", type=str, required=True,
                    help="Training YAML with K, T, alpha, phi, eta, c, v_bar, q_max.")
    p.add_argument("--runs-root", type=str, required=True,
                    help="Directory containing per-grid-point policy dirs.")
    p.add_argument("--features-root", type=str, default="results/phase2/features")
    p.add_argument("--N", type=int, default=4)
    p.add_argument("--arch", type=str, default="adnn", choices=["alin", "adnn"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--run-id-prefix", type=str, required=True,
                    help="Policy bank run_id prefix (e.g. petro_qm_gp, "
                         "eq_vma_qm_gp).")
    p.add_argument("--feature-id-prefix", type=str, default=None,
                    help="Feature dir prefix (defaults to --run-id-prefix).")
    p.add_argument("--oos-start", type=str, default=None,
                    help="Override OOS start date (default from AssetConfig).")
    p.add_argument("--output-dir", type=str, required=True,
                    help="Top-level output directory (new JSON files written here).")
    p.add_argument("--enable-lstm", action="store_true",
                    help="Include LSTM as a strategy. Requires a trained LSTM "
                         "policy bank (one LSTM per grid point).")
    p.add_argument("--lstm-runs-root", type=str, default=None,
                    help="Runs root for LSTM policies. Defaults to --runs-root.")
    p.add_argument("--modes", type=str, default="episodic,carryforward",
                    help="Comma-separated modes to run: episodic,carryforward,both.")
    # Carry-forward overlays (opt-in, leave unset for baseline eval)
    p.add_argument("--inventory-decay", type=float, default=0.0,
                    help="Inventory decay lambda at episode boundary "
                         "(0 = off). E.g. 0.05, 0.10, 0.20.")
    p.add_argument("--momentum-window", type=int, default=0,
                    help="Rolling episode window for momentum filter "
                         "(0 = off). E.g. 20.")
    p.add_argument("--momentum-threshold", type=float, default=0.0,
                    help="Rolling Sharpe threshold below which v_bar is scaled "
                         "down (default 0.0).")
    p.add_argument("--vol-target", type=float, default=0.0,
                    help="Target episode-return volatility for vol-targeting "
                         "overlay (0 = off). E.g. 5000.")
    p.add_argument("--vol-lookback", type=int, default=0,
                    help="Lookback window for realized vol (episodes). "
                         "0 = use momentum_window or default 5.")
    p.add_argument("--var-budget", type=float, default=0.0,
                    help="Historical 95%% VaR budget in dollars (0 = off). "
                         "Scales v_bar down when recent 5th-pctile loss exceeds budget.")
    p.add_argument("--var-lookback", type=int, default=0,
                    help="Lookback window for historical VaR (episodes). "
                         "0 = auto (max of momentum_window, 10).")
    p.add_argument("--output-tag", type=str, default=None,
                    help="Tag appended to output filenames, e.g. "
                         "'decay_0.10' → carryforward_overlay_none_decay_0.10.json")
    p.add_argument("--overlay", type=str, default="none",
                    help="Overlay name: none, rho_gate, streamlined, segmented_sig")
    p.add_argument("--overlay-kwargs", nargs="*", default=[],
                    help="Key-value pairs for overlay constructor, e.g. "
                         "threshold 0.75 require_d_positive true")
    return p.parse_args()


def _build_asset_config(args: argparse.Namespace) -> AssetConfig:
    if args.asset_class == "petroleum":
        return AssetConfig.petroleum(pair_name=args.pair_name or "petroleum")
    if args.asset_class == "equities":
        return AssetConfig.equities(pair_name=args.pair_name or "V_MA")
    if args.asset_class == "crypto":
        return AssetConfig.crypto(pair_name=args.pair_name or "SOL_ETH")
    raise ValueError(f"Unknown asset_class: {args.asset_class}")


def _build_eval_config(args: argparse.Namespace, asset: AssetConfig) -> EvalConfig:
    oos_start = args.oos_start or asset.oos_start
    return EvalConfig(
        asset=asset,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        config_path=args.config,
        runs_root=args.runs_root,
        features_root=args.features_root,
        N=args.N,
        arch=args.arch,
        hidden=args.hidden,
        windows=asset.windows_bars,
        seeds=tuple(sorted(int(s) for s in args.seeds.split(","))),
        overlay_names=("none",),
        overlay_name=args.overlay,
        overlay_kwargs=tuple(args.overlay_kwargs),
        oos_start=oos_start,
        run_id_prefix=args.run_id_prefix,
        feature_id_prefix=args.feature_id_prefix,
        output_dir=args.output_dir,
        lstm_runs_root=args.lstm_runs_root,
    )


def _build_strategies(
    sig_bank: SignaturePolicyBank,
    args: argparse.Namespace,
    asset: AssetConfig,
) -> list:
    strategies = [
        NoTradeStrategy(),
        OULinearStrategy(),
        ZScoreStrategy(),
        BuyHoldStrategy(),
        SignaturePolicyStrategy(
            bank=sig_bank,
            grid_points=[],          # filled in by the evaluator
            grid_matrix_std=None,    # filled in by the evaluator
            grid_means=None,
            grid_stds=None,
            N=args.N,
            dim_n=0,                 # filled in by the evaluator
            windows=list(asset.windows_bars),
        ),
    ]
    if args.enable_lstm:
        lstm_bank = LSTMPolicyBank()
        strategies.append(LSTMPolicyStrategy(
            bank=lstm_bank,
            grid_points=[],
            grid_matrix_std=None,
            grid_means=None,
            grid_stds=None,
        ))
    return strategies


def _write_output(output_dir: str, mode: str, result: dict,
                   tag: str | None = None) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{mode}_overlay_none{'_' + tag if tag else ''}.json"
    fpath = out_dir / fname
    with open(fpath, "w") as f:
        json.dump(result, f, indent=2, default=str)
    return str(fpath)


def _write_combined_summary(output_dir: str, episodic: dict | None,
                             carryforward: dict | None) -> str:
    out_dir = Path(output_dir)
    summary = {
        "episodic": (episodic or {}).get("aggregate"),
        "carryforward": (carryforward or {}).get("aggregate"),
        "modes_run": [
            m for m, r in [("episodic", episodic), ("carryforward", carryforward)] if r is not None
        ],
        "n_episodes": (episodic or carryforward or {}).get("n_episodes"),
        "K": (episodic or carryforward or {}).get("K"),
        "T": (episodic or carryforward or {}).get("T"),
        "alpha_training": (episodic or carryforward or {}).get("alpha_training"),
        "phi": (episodic or carryforward or {}).get("phi"),
        "oos_start": (episodic or carryforward or {}).get("oos_start"),
        "spread_context": (episodic or carryforward or {}).get("spread_context"),
        "strategies": (episodic or carryforward or {}).get("strategies"),
    }
    fpath = out_dir / "summary.json"
    with open(fpath, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return str(fpath)


def _print_headline(mode: str, result: dict) -> None:
    print()
    print("=" * 70)
    print(f" {mode.upper()} SUMMARY")
    print("=" * 70)
    per_strat = (result.get("aggregate") or {}).get("per_strategy", {})
    if mode == "episodic":
        print(f"  {'strategy':<14s}  {'mean W':>12s}  {'median W':>12s}  "
              f"{'win%':>6s}  {'mean J':>12s}  {'LoSharpe(W)':>12s}")
        for name, s in per_strat.items():
            ws = s.get("W_stats", {})
            js = s.get("J_stats", {})
            wr = s.get("win_rate_vs_zero", {})
            ls = s.get("lo_sharpe_W")
            print(f"  {name:<14s}  {ws.get('mean',0):>+12.6f}  "
                  f"{ws.get('median',0):>+12.6f}  "
                  f"{wr.get('win_rate',0)*100:>5.1f}%  "
                  f"{js.get('mean',0):>+12.6f}  "
                  f"{(ls if ls is not None else 0):>+12.4f}")
    else:
        print(f"  {'strategy':<14s}  {'W_final':>12s}  {'Q_final':>10s}  "
              f"{'J_final':>12s}  {'% prof ep':>10s}  {'maxDD':>10s}")
        for name, s in per_strat.items():
            fp = s.get("fraction_profitable", 0.0) * 100
            mdd = s.get("max_drawdown", {}).get("max_dd", 0.0)
            print(f"  {name:<14s}  {s.get('W_final',0):>+12.6f}  "
                  f"{s.get('Q_final',0):>+10.4f}  "
                  f"{s.get('J_final',0):>+12.6f}  "
                  f"{fp:>9.1f}%  {mdd:>10.4f}")
    # pairwise vs signature
    pairwise = (result.get("aggregate") or {}).get("pairwise", {})
    if pairwise:
        print()
        print(f"  pairwise (policy vs baseline) — n, mean_diff, "
              f"%wins, Wilcoxon p:")
        for k, v in pairwise.items():
            wpv = v.get("wilcoxon", {}).get("pvalue")
            wpv_s = f"{wpv:.4g}" if wpv is not None else "n/a"
            print(f"    {k:<32s}  n={v['n_pairs']:3d}  "
                  f"mean={v['mean_diff']:+.6f}  "
                  f"wins={v['n_policy_wins']}/{v['n_pairs']}  "
                  f"wilcoxon p={wpv_s}")


def main() -> int:
    args = _parse_args()
    asset = _build_asset_config(args)
    eval_cfg = _build_eval_config(args, asset)

    # Load dynamics from the training YAML
    dynamics = DynamicsConfig.from_yaml(args.config)
    print(f"[run_eval_1104] dynamics loaded from {args.config}:")
    print(f"  T={dynamics.T}  K={dynamics.K}  alpha={dynamics.alpha}  "
          f"phi={dynamics.phi}  c={dynamics.c}  v_bar={dynamics.v_bar}  "
          f"q_max={dynamics.q_max}")

    # Signature bank (loaded lazily by the evaluator)
    sig_bank = SignaturePolicyBank(arch=args.arch)
    strategies = _build_strategies(sig_bank, args, asset)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if "both" in modes:
        modes = ["episodic", "carryforward"]

    episodic_result = None
    carryforward_result = None

    if "episodic" in modes:
        print("\n" + "=" * 70)
        print(" RUNNING EPISODIC EVALUATOR")
        print("=" * 70)
        ev = EpisodicEvaluator(eval_cfg, dynamics, strategies, signature_bank=sig_bank)
        episodic_result = ev.run()
        out_path = _write_output(args.output_dir, "episodic", episodic_result)
        print(f"\n  Saved: {out_path}")
        _print_headline("episodic", episodic_result)

    if "carryforward" in modes:
        print("\n" + "=" * 70)
        print(" RUNNING CARRY-FORWARD EVALUATOR")
        print("=" * 70)
        cf_extras = {}
        if args.inventory_decay > 0:
            cf_extras["inventory_decay_lambda"] = args.inventory_decay
            print(f"  [overlay] inventory decay λ={args.inventory_decay}")
        if args.momentum_window > 0:
            cf_extras["momentum_window"] = args.momentum_window
            cf_extras["momentum_threshold"] = args.momentum_threshold
            print(f"  [overlay] momentum filter N={args.momentum_window} "
                  f"threshold={args.momentum_threshold}")
        if args.vol_target > 0:
            cf_extras["vol_target"] = args.vol_target
            cf_extras["vol_lookback"] = args.vol_lookback
            print(f"  [overlay] vol target={args.vol_target}, "
                  f"lookback={args.vol_lookback or 'auto'}")
        if args.var_budget > 0:
            cf_extras["var_budget"] = args.var_budget
            cf_extras["var_lookback"] = args.var_lookback
            print(f"  [overlay] hist VaR budget=${args.var_budget:,.0f}, "
                  f"lookback={args.var_lookback or 'auto'}")
        # Fresh CarryForward instance (separate carry state from episodic)
        cf_ev = CarryForwardEvaluator(
            eval_cfg, dynamics, strategies, signature_bank=sig_bank,
            **cf_extras,
        )
        carryforward_result = cf_ev.run()
        out_path = _write_output(args.output_dir, "carryforward",
                                  carryforward_result, tag=args.output_tag)
        print(f"\n  Saved: {out_path}")
        _print_headline("carryforward", carryforward_result)

    summary_path = _write_combined_summary(args.output_dir, episodic_result, carryforward_result)
    print(f"\n[run_eval_1104] combined summary: {summary_path}")
    print(f"[run_eval_1104] DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
