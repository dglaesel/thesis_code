"""Asset-agnostic walk-forward evaluators.

BankEvaluator: K=500 episodes with daily recalibration within each episode.
CarryForwardEvaluator: Q/W persist across episode boundaries, terminal
penalty only at the very end.

All hardcoded petroleum references (close_HO, hour_bin, America/Chicago,
CONTRACT_SIZE=42000) are replaced by AssetConfig fields.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.phase2_core import LOGSIG_DIMS
from src.risk_overlay import get_overlay, OVERLAYS

from scripts.training.bank_loader import load_all_bank_policies
from scripts.training.config import AssetConfig, EvalConfig, EvalResult
from scripts.training.features import assemble_features, compute_real_features
from scripts.training.grid_matching import (
    build_grid_matrix,
    find_closest_grid_point,
    find_most_recent_cal,
    standardise_matrix,
)
from scripts.training.metrics import deflated_sharpe, lo_corrected_sharpe


# Training used T=1.0, K=500.  Evaluation windows use the same (T, K)
K_EVAL = 500
T_EVAL = 1.0


class BankEvaluator:
    """Walk-forward evaluation of a pre-trained policy bank."""

    def __init__(self, config: EvalConfig) -> None:
        self.config = config
        self.asset = config.asset

    def run(self) -> dict[str, EvalResult]:
        """Run evaluation for all overlay variants."""
        df, spread_full, calibrations = self._load_data()
        grid_data, bank = self._load_bank()
        dollar_per_unit = self._compute_dollar_per_unit(df)

        spread_context = self._build_spread_context(df, dollar_per_unit)

        results = {}
        for ov_name in self.config.overlay_names:
            print(f"\n{'='*60}")
            print(f"[eval] overlay={ov_name}, K={K_EVAL}, N={self.config.N}")
            print(f"{'='*60}")

            result_dict = self._evaluate_overlay(
                df, spread_full, calibrations, grid_data, bank, ov_name,
            )
            result_dict["spread_context"] = spread_context

            # Save
            out_dir = self.config.output_dir or os.path.join(
                self.config.results_dir, self.asset.pair_name)
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            out_path = os.path.join(out_dir, f"bank_eval_results_overlay_{ov_name}.json")
            with open(out_path, "w") as f:
                json.dump(result_dict, f, indent=2, default=str)
            print(f"  Saved {out_path}")

            results[ov_name] = EvalResult(
                overlay_name=ov_name,
                results_by_window=result_dict.get("results", []),
                aggregate=result_dict.get("aggregate", {}),
                spread_context=spread_context,
                grid_usage=result_dict.get("grid_usage", {}),
                output_path=out_path,
            )
        return results

    # ------------------------------------------------------------------
    # Data loading (asset-agnostic via self.asset)
    # ------------------------------------------------------------------

    def _load_data(self) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
        """Load bar data and calibrations, construct spread."""
        cfg = self.config
        asset = self.asset

        bar_path = os.path.join(cfg.data_dir, asset.bar_file)
        print(f"[eval] Loading bar data: {bar_path}")
        df = pd.read_csv(bar_path)
        df[asset.time_col] = pd.to_datetime(df[asset.time_col], utc=True)
        df["local_time"] = df[asset.time_col].dt.tz_convert(asset.tz)
        df["date"] = df["local_time"].dt.date
        df["date_str"] = df["date"].astype(str)

        # Load calibrations
        cal_path = os.path.join(cfg.results_dir, asset.cal_subdir, "calibrations.json")
        with open(cal_path) as f:
            cal_data = json.load(f)
        calibrations = cal_data if isinstance(cal_data, list) else cal_data.get("calibrations", cal_data)
        print(f"  calibrations: {len(calibrations)} total")

        # Construct spread using rolling hedge ratio
        lp_a = np.log(df[asset.close_a_col].values.astype(np.float64))
        lp_b = np.log(df[asset.close_b_col].values.astype(np.float64))

        cal_hedge_by_date = {}
        cal_alpha_by_date = {}
        for c in calibrations:
            cal_hedge_by_date[c["date"]] = c.get("hedge_ratio", 1.0)
            cal_alpha_by_date[c["date"]] = c.get("alpha_kalman", 0.0)
        cal_dates_sorted = sorted(cal_hedge_by_date.keys())

        date_strs = df["date_str"].values
        hedge_ratios = np.empty(len(df), dtype=np.float64)
        alpha_values = np.empty(len(df), dtype=np.float64)
        current_hr = cal_hedge_by_date.get(cal_dates_sorted[0], 1.0)
        current_al = cal_alpha_by_date.get(cal_dates_sorted[0], 0.0)
        cal_idx = 0
        for i in range(len(df)):
            d = date_strs[i]
            while cal_idx < len(cal_dates_sorted) - 1 and cal_dates_sorted[cal_idx + 1] <= d:
                cal_idx += 1
            if cal_dates_sorted[cal_idx] <= d:
                current_hr = cal_hedge_by_date[cal_dates_sorted[cal_idx]]
                current_al = cal_alpha_by_date[cal_dates_sorted[cal_idx]]
            hedge_ratios[i] = current_hr
            alpha_values[i] = current_al

        df["spread"] = lp_a - alpha_values - hedge_ratios * lp_b
        df["hedge_ratio_used"] = hedge_ratios

        spread_full = df["spread"].values.astype(np.float64)
        return df, spread_full, calibrations

    def _compute_dollar_per_unit(self, df: pd.DataFrame) -> float:
        """Compute dollar per spread unit (asset-dependent)."""
        asset = self.asset
        oos_mask = df["date_str"] >= self.config.oos_start

        if asset.dollar_per_unit_override is not None:
            return asset.dollar_per_unit_override

        if asset.asset_class == "petroleum":
            # Futures: mean_price_A * contract_size
            price_a_oos_mean = float(df.loc[oos_mask, asset.close_a_col].mean())
            return price_a_oos_mean * asset.contract_size
        elif asset.asset_class == "equities":
            # Self-financing: derive from qmax_result.json if available,
            # otherwise use price * lot_size as approximate
            qmax_path = os.path.join(self.config.results_dir, asset.pair_name, "qmax_result.json")
            if os.path.exists(qmax_path):
                with open(qmax_path) as f:
                    qmax_data = json.load(f)
                sigma_daily = qmax_data["sigma_daily"]
                k_sigma = qmax_data["k_sigma"]
                q_max = qmax_data["q_max"]
                # dollar_per_unit = risk_budget / (q_max * k_sigma * sigma_daily)
                # We store max_loss_per_dollar = q_max * sigma_daily * k_sigma
                # so dollar_per_unit = 1.0 (dollar-neutral spread)
                # Actually for equities, dollar_per_unit = mean spread price
                return qmax_data.get("max_loss_per_dollar", 1.0) / (q_max * k_sigma * sigma_daily) if q_max > 0 else 1.0
            else:
                # Fallback: use mean price of asset A
                price_a_oos_mean = float(df.loc[oos_mask, asset.close_a_col].mean())
                return price_a_oos_mean * asset.contract_size
        else:
            # Crypto/other: use contract_size directly
            price_a_oos_mean = float(df.loc[oos_mask, asset.close_a_col].mean())
            return price_a_oos_mean * asset.contract_size

    def _build_spread_context(self, df: pd.DataFrame, dollar_per_unit: float) -> dict:
        asset = self.asset
        oos_mask = df["date_str"] >= self.config.oos_start
        hr_oos = df.loc[oos_mask, "hedge_ratio_used"].values
        spread_vals = df["spread"].values
        oos_dZ_std = float(np.diff(spread_vals[oos_mask.values]).std())
        return {
            "asset_class": asset.asset_class,
            "pair_name": asset.pair_name,
            "hedge_ratio_method": "rolling_kalman",
            "hedge_ratio_oos_mean": round(float(hr_oos.mean()), 6),
            "hedge_ratio_oos_std": round(float(hr_oos.std()), 6),
            "contract_size": asset.contract_size,
            "hourly_dZ_std_oos": round(oos_dZ_std, 6),
            "dollar_per_spread_unit": round(dollar_per_unit, 0),
        }

    def _load_bank(self) -> tuple[dict, dict[int, dict]]:
        cfg = self.config
        asset = self.asset
        ms_windows = sorted(cfg.windows)
        seeds = sorted(cfg.seeds)

        grid_path = os.path.join(cfg.results_dir, asset.cal_subdir, "param_grid.json")
        with open(grid_path) as f:
            grid_data = json.load(f)
        print(f"  grid: {grid_data['n_grid_points']} points")

        features_root = cfg.features_root
        print(f"[eval] Loading bank policies from {cfg.runs_root}...")
        bank = load_all_bank_policies(
            cfg.runs_root, features_root, grid_data["grid_points"], seeds,
            N=cfg.N, arch=cfg.arch, hidden=cfg.hidden, windows=ms_windows,
            run_id_prefix=cfg.run_id_prefix,
            feature_id_prefix=cfg.feature_id_prefix or cfg.run_id_prefix,
        )
        n_with_stats = sum(1 for v in bank.values() if v["norm_stats"] is not None)
        print(f"  {len(bank)}/{grid_data['n_grid_points']} policies loaded, "
              f"{n_with_stats} with norm_stats")
        if not bank:
            print("ERROR: No trained bank policies found.")
            sys.exit(1)
        return grid_data, bank

    # ------------------------------------------------------------------
    # Walk-forward evaluation
    # ------------------------------------------------------------------

    def _evaluate_overlay(
        self, df, spread_full, calibrations, grid_data, bank, overlay_name,
    ) -> dict:
        """Run walk-forward evaluation for a single overlay."""
        cfg = self.config
        dim_n = LOGSIG_DIMS[cfg.N]
        ms_windows = sorted(cfg.windows)

        cal_by_date = {c["date"]: c for c in calibrations}
        grid_points = grid_data["grid_points"]
        grid_matrix = build_grid_matrix(grid_points)
        grid_matrix_std, grid_means, grid_stds = standardise_matrix(grid_matrix)

        overlay = get_overlay(overlay_name)

        dates_full = df["date_str"].values
        oos_mask = dates_full >= cfg.oos_start
        if not oos_mask.any():
            return {"error": f"No bars found on or after {cfg.oos_start}"}
        oos_start_bar = int(np.argmax(oos_mask))
        oos_n_bars = len(spread_full) - oos_start_bar
        n_windows = oos_n_bars // K_EVAL

        print(f"  OOS bars: {oos_n_bars}, episodes: {n_windows}")

        all_dates_sorted = sorted(set(dates_full))
        config_dict = self._load_config_dict()
        results_by_window = []

        for w_idx in range(n_windows):
            bar_start = oos_start_bar + w_idx * K_EVAL
            bar_end = bar_start + K_EVAL + 1
            z_test = spread_full[bar_start:bar_end]
            if len(z_test) < K_EVAL + 1:
                break

            z_np = z_test.reshape(1, -1)
            dates_window = dates_full[bar_start:bar_end]
            first_date = dates_window[0]
            last_date = dates_window[-1]

            # Baselines
            nt_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict, "no_trade",
            )
            ou_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict, "ou_linear",
            )
            zs_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict, "zscore",
            )

            window_result = {
                "window": w_idx,
                "date_start": first_date,
                "date_end": last_date,
                "bar_start": int(bar_start),
                "K": K_EVAL,
                "J_no_trade": float(nt_res["J"]),
                "J_ou_linear": float(ou_res["J"]),
                "J_zscore": float(zs_res["J"]),
                "W_no_trade": float(nt_res["W_T"]),
                "W_ou_linear": float(ou_res["W_T"]),
                "W_zscore": float(zs_res["W_T"]),
                "Q_T_ou_linear": float(ou_res["Q_T"]),
                "Q_T_zscore": float(zs_res["Q_T"]),
            }

            # Signature policy
            try:
                z_test_torch = torch.from_numpy(z_np)
                prefix_raw, window_feats_raw = compute_real_features(
                    z_test_torch, T_EVAL, K_EVAL, cfg.N, ms_windows,
                )

                j_sig, sig_aux = self._rollout_signature(
                    z_np, prefix_raw, window_feats_raw,
                    dates_window, bar_start, spread_full,
                    bank, cal_by_date, all_dates_sorted,
                    grid_matrix_std, grid_means, grid_stds, grid_points,
                    overlay, config_dict, dim_n,
                )
                window_result["J_signature"] = float(j_sig)
                window_result["W_signature"] = float(sig_aux["W_T"])
                window_result["Q_T_signature"] = float(sig_aux["Q_T"])
                window_result["n_recalibrations"] = sig_aux["n_recals"]
                window_result["day_log"] = sig_aux["day_log"]
            except Exception as e:
                print(f"  window {w_idx} ({first_date}): signature eval failed: {e}")
                window_result["J_signature"] = None

            results_by_window.append(window_result)
            if w_idx % 10 == 0 or w_idx == n_windows - 1:
                j_s = window_result.get("J_signature")
                j_s_str = f"{j_s:.6f}" if j_s is not None else "N/A"
                print(f"  window {w_idx}/{n_windows} ({first_date}-{last_date}): "
                      f"J_sig={j_s_str} J_ou={ou_res['J']:.6f}")

        # Aggregate
        result = {
            "oos_start": cfg.oos_start,
            "K_eval": K_EVAL, "T_eval": T_EVAL, "N": cfg.N,
            "windows": ms_windows, "overlay": overlay_name,
            "n_bank_policies": len(bank),
            "results": results_by_window,
        }
        if results_by_window:
            result["aggregate"] = self._compute_aggregate(results_by_window)
        return result

    def _rollout_signature(
        self, z_np, prefix_raw, window_feats_raw,
        dates_window, bar_start_global, spread_full,
        bank, cal_by_date, all_dates_sorted,
        grid_matrix_std, grid_means, grid_stds, grid_points,
        overlay, config, dim_n,
        Q_init=0.0, W_init=0.0, running_q2_init=0.0,
        q_max=None,
    ) -> tuple[float, dict]:
        """Signature rollout with daily recalibration."""
        K = z_np.shape[1] - 1
        dt = T_EVAL / K_EVAL
        alpha = float(config["alpha"])
        phi = float(config["phi"])
        eta = float(config.get("eta", 0.0))
        c = float(config.get("c", 0.00015))
        v_bar_base = float(config["v_bar"])

        Q, W, running_q2 = Q_init, W_init, running_q2_init
        current_date = None
        policy = None
        features = None
        effective_v_bar = v_bar_base
        gp_idx = -1
        n_recals = 0
        day_log = []
        day_v_sum = day_v_abs_sum = day_pnl = day_cost = day_v_max = 0.0
        day_v_count = 0

        if q_max is None:
            q_max = self.config.q_max

        for k in range(K):
            bar_date = dates_window[k]

            if bar_date != current_date:
                if current_date is not None and day_log:
                    self._flush_day_log(day_log, Q, W, day_pnl, day_cost,
                                        day_v_sum, day_v_abs_sum, day_v_max, day_v_count)
                current_date = bar_date
                day_v_sum = day_v_abs_sum = day_pnl = day_cost = day_v_max = 0.0
                day_v_count = 0

                cal = find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)
                if cal is not None:
                    new_gp_idx, match_dist, match_oob = find_closest_grid_point(
                        cal, grid_matrix_std, grid_means, grid_stds,
                    )
                    global_bar = bar_start_global + k
                    decision = overlay.evaluate(spread_full, global_bar)
                    effective_v_bar = 0.0 if not decision.trade else v_bar_base * decision.sizing

                    if new_gp_idx in bank:
                        entry = bank[new_gp_idx]
                        policy = entry["policy"]
                        gp_idx = new_gp_idx
                        if entry["norm_stats"] is not None:
                            features = assemble_features(
                                prefix_raw, window_feats_raw, entry["norm_stats"], dim_n,
                            )
                        else:
                            features = None

                    n_recals += 1
                    day_log.append({
                        "date": bar_date, "step": k, "gp": gp_idx,
                        "trade": decision.trade, "sizing": decision.sizing,
                        "Z_start": round(float(z_np[0, k]), 6),
                        "Q_start": round(Q, 6),
                        "match_dist": round(match_dist, 4),
                        "match_oob": match_oob,
                    })

            # Policy action
            if policy is not None and features is not None and effective_v_bar > 0:
                feat_k = features[:, k, :]
                with torch.no_grad():
                    raw_v = policy(feat_k)
                v_k = float(torch.clamp(raw_v, -effective_v_bar, effective_v_bar).item())
            else:
                v_k = 0.0

            # Q-max clamp
            if q_max is not None and v_k != 0.0:
                v_lo = max((-q_max - Q) / dt, -effective_v_bar)
                v_hi = min((q_max - Q) / dt, effective_v_bar)
                v_k = max(v_lo, min(v_hi, v_k))

            dZ = z_np[0, k + 1] - z_np[0, k]
            pnl_bar = Q * dZ
            cost_bar = eta * v_k * v_k * dt + c * abs(v_k) * dt
            running_q2 += Q * Q * dt
            W += pnl_bar - cost_bar
            Q += v_k * dt

            day_v_sum += v_k
            day_v_abs_sum += abs(v_k)
            day_v_count += 1
            day_pnl += pnl_bar
            day_cost += cost_bar
            day_v_max = max(day_v_max, abs(v_k))

        if day_log:
            self._flush_day_log(day_log, Q, W, day_pnl, day_cost,
                                day_v_sum, day_v_abs_sum, day_v_max, day_v_count)

        J = W - alpha * (Q * Q) - phi * running_q2
        aux = {
            "Q_T": Q, "W_T": W, "running_q2": running_q2,
            "penalty_terminal": alpha * (Q * Q),
            "penalty_running": phi * running_q2,
            "n_recals": n_recals, "day_log": day_log,
        }
        return J, aux

    def _rollout_baseline(
        self, z_np, dates_window, bar_start_global, spread_full,
        cal_by_date, all_dates_sorted, overlay, config, rule_name,
        Q_init=0.0, W_init=0.0, running_q2_init=0.0,
        mu_init=0.0, z_mean_init=0.0, z_std_init=1e-3,
        q_max=None,
    ) -> dict:
        """Baseline rollout with daily recalibration."""
        K = z_np.shape[1] - 1
        dt = T_EVAL / K_EVAL
        alpha = float(config["alpha"])
        phi = float(config["phi"])
        eta = float(config.get("eta", 0.0))
        c = float(config.get("c", 0.00015))
        v_bar_base = float(config["v_bar"])

        Q, W, running_q2 = Q_init, W_init, running_q2_init
        mu_est = mu_init
        z_mean, z_std = z_mean_init, z_std_init

        current_date = None
        effective_v_bar = v_bar_base

        if q_max is None:
            q_max = self.config.q_max

        for k in range(K):
            bar_date = dates_window[k]

            if bar_date != current_date:
                current_date = bar_date
                cal = find_most_recent_cal(cal_by_date, bar_date, all_dates_sorted)
                if cal is not None:
                    mu_est = cal.get("mu", 0.0)

                global_bar = bar_start_global + k
                decision = overlay.evaluate(spread_full, global_bar)
                effective_v_bar = 0.0 if not decision.trade else v_bar_base * decision.sizing

                past_spread = spread_full[:global_bar]
                if len(past_spread) > 10:
                    z_mean = float(past_spread.mean())
                    z_std = max(float(past_spread.std()), 1e-8)

            z_k = z_np[0, k]
            if rule_name == "no_trade" or effective_v_bar == 0.0:
                v_k = 0.0
            elif rule_name == "ou_linear":
                v_k = -1.0 * (z_k - mu_est) - 0.5 * Q
                v_k = max(-effective_v_bar, min(effective_v_bar, v_k))
            elif rule_name == "zscore":
                score = (z_k - z_mean) / z_std
                if abs(score) >= 1.5:
                    target = -np.sign(score)
                elif abs(score) <= 0.5:
                    target = 0.0
                else:
                    target = Q
                v_k = (target - Q) / dt
                v_k = max(-effective_v_bar, min(effective_v_bar, v_k))
            else:
                v_k = 0.0

            if q_max is not None and v_k != 0.0:
                v_lo = max((-q_max - Q) / dt, -effective_v_bar)
                v_hi = min((q_max - Q) / dt, effective_v_bar)
                v_k = max(v_lo, min(v_hi, v_k))

            dZ = z_np[0, k + 1] - z_np[0, k]
            running_q2 += Q * Q * dt
            W += Q * dZ - eta * v_k * v_k * dt - c * abs(v_k) * dt
            Q += v_k * dt

        J = W - alpha * (Q * Q) - phi * running_q2
        return {
            "J": J, "W_T": W, "Q_T": Q, "running_q2": running_q2,
            "penalty_terminal": alpha * (Q * Q),
            "penalty_running": phi * running_q2,
            "mu_est": mu_est, "z_mean": z_mean, "z_std": z_std,
        }

    def _load_config_dict(self) -> dict:
        """Load the YAML config dict."""
        with open(self.config.config_path) as f:
            return yaml.safe_load(f)

    @staticmethod
    def _flush_day_log(day_log, Q, W, day_pnl, day_cost,
                       day_v_sum, day_v_abs_sum, day_v_max, day_v_count):
        day_log[-1]["Q_end"] = round(Q, 6)
        day_log[-1]["W_end"] = round(W, 6)
        day_log[-1]["day_pnl"] = round(day_pnl, 6)
        day_log[-1]["day_cost"] = round(day_cost, 6)
        day_log[-1]["day_v_mean"] = round(day_v_sum / max(day_v_count, 1), 6)
        day_log[-1]["day_v_abs_mean"] = round(day_v_abs_sum / max(day_v_count, 1), 6)
        day_log[-1]["day_v_max"] = round(day_v_max, 6)
        day_log[-1]["day_n_bars"] = day_v_count

    @staticmethod
    def _compute_aggregate(results_by_window: list[dict]) -> dict:
        """Compute aggregate metrics over all windows."""
        wins = results_by_window
        j_ou = [w["J_ou_linear"] for w in wins]
        j_zs = [w["J_zscore"] for w in wins]
        j_nt = [w["J_no_trade"] for w in wins]
        j_sig = [w["J_signature"] for w in wins if w.get("J_signature") is not None]
        w_ou = [w["W_ou_linear"] for w in wins]
        w_zs = [w["W_zscore"] for w in wins]
        w_sig = [w["W_signature"] for w in wins if w.get("W_signature") is not None]

        agg = {
            "n_windows_evaluated": len(wins),
            "J_no_trade_mean": round(float(np.mean(j_nt)), 6),
            "J_ou_linear_mean": round(float(np.mean(j_ou)), 6),
            "J_zscore_mean": round(float(np.mean(j_zs)), 6),
            "W_ou_linear_mean": round(float(np.mean(w_ou)), 6),
            "W_zscore_mean": round(float(np.mean(w_zs)), 6),
            "lo_sharpe_ou": round(lo_corrected_sharpe(np.array(j_ou)), 4),
            "lo_sharpe_zscore": round(lo_corrected_sharpe(np.array(j_zs)), 4),
            "lo_sharpe_W_ou": round(lo_corrected_sharpe(np.array(w_ou)), 4),
            "lo_sharpe_W_zscore": round(lo_corrected_sharpe(np.array(w_zs)), 4),
        }
        if j_sig:
            agg["J_signature_mean"] = round(float(np.mean(j_sig)), 6)
            agg["W_signature_mean"] = round(float(np.mean(w_sig)), 6)
            agg["lo_sharpe_signature"] = round(lo_corrected_sharpe(np.array(j_sig)), 4)
            agg["lo_sharpe_W_signature"] = round(lo_corrected_sharpe(np.array(w_sig)), 4)
            agg["deflated_sharpe_signature"] = round(
                deflated_sharpe(lo_corrected_sharpe(np.array(j_sig)), len(j_sig)), 4)
        return agg


class CarryForwardEvaluator(BankEvaluator):
    """Q/W persist across episodes, terminal penalty only at end."""

    def _evaluate_overlay(
        self, df, spread_full, calibrations, grid_data, bank, overlay_name,
    ) -> dict:
        cfg = self.config
        dim_n = LOGSIG_DIMS[cfg.N]
        ms_windows = sorted(cfg.windows)

        cal_by_date = {c["date"]: c for c in calibrations}
        grid_points = grid_data["grid_points"]
        grid_matrix = build_grid_matrix(grid_points)
        grid_matrix_std, grid_means, grid_stds = standardise_matrix(grid_matrix)
        overlay = get_overlay(overlay_name)

        config_dict = self._load_config_dict()
        alpha = float(config_dict["alpha"])
        phi = float(config_dict["phi"])

        dates_full = df["date_str"].values
        oos_mask = dates_full >= cfg.oos_start
        oos_start_bar = int(np.argmax(oos_mask))
        oos_n_bars = len(spread_full) - oos_start_bar
        n_windows = oos_n_bars // K_EVAL
        all_dates_sorted = sorted(set(dates_full))

        print(f"  OOS bars: {oos_n_bars}, episodes: {n_windows}")

        q_max = cfg.q_max

        # Carry-forward state
        sig_Q, sig_W, sig_rq2 = 0.0, 0.0, 0.0
        ou_Q, ou_W, ou_rq2, ou_mu = 0.0, 0.0, 0.0, 0.0
        zs_Q, zs_W, zs_rq2, zs_zmean, zs_zstd = 0.0, 0.0, 0.0, 0.0, 1e-3
        nt_Q, nt_W, nt_rq2 = 0.0, 0.0, 0.0

        results_by_window = []
        gp_usage_count = {}

        # Optional liquidation bank for final episode
        liquidation_bank = None
        if cfg.liquidation_runs_root:
            liquidation_bank = load_all_bank_policies(
                cfg.liquidation_runs_root, cfg.features_root,
                grid_points, sorted(cfg.seeds),
                N=cfg.N, arch=cfg.arch, hidden=cfg.hidden, windows=ms_windows,
                run_id_prefix=cfg.liquidation_run_id_prefix,
            )

        for w_idx in range(n_windows):
            bar_start = oos_start_bar + w_idx * K_EVAL
            bar_end = bar_start + K_EVAL + 1
            z_test = spread_full[bar_start:bar_end]
            if len(z_test) < K_EVAL + 1:
                break

            z_np = z_test.reshape(1, -1)
            dates_window = dates_full[bar_start:bar_end]
            first_date = dates_window[0]
            last_date = dates_window[-1]
            is_last = (w_idx == n_windows - 1)

            # Baselines carry forward
            nt_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict,
                "no_trade", nt_Q, nt_W, nt_rq2, q_max=q_max,
            )
            nt_Q, nt_W, nt_rq2 = nt_res["Q_T"], nt_res["W_T"], nt_res["running_q2"]

            ou_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict,
                "ou_linear", ou_Q, ou_W, ou_rq2, mu_init=ou_mu, q_max=q_max,
            )
            ou_Q, ou_W, ou_rq2 = ou_res["Q_T"], ou_res["W_T"], ou_res["running_q2"]
            ou_mu = ou_res["mu_est"]

            zs_res = self._rollout_baseline(
                z_np, dates_window, bar_start, spread_full,
                cal_by_date, all_dates_sorted, overlay, config_dict,
                "zscore", zs_Q, zs_W, zs_rq2,
                z_mean_init=zs_zmean, z_std_init=zs_zstd, q_max=q_max,
            )
            zs_Q, zs_W, zs_rq2 = zs_res["Q_T"], zs_res["W_T"], zs_res["running_q2"]
            zs_zmean, zs_zstd = zs_res["z_mean"], zs_res["z_std"]

            window_result = {
                "window": w_idx,
                "date_start": first_date, "date_end": last_date,
                "bar_start": int(bar_start), "K": K_EVAL,
                "cumW_no_trade": round(nt_W, 6),
                "cumW_ou_linear": round(ou_W, 6),
                "cumW_zscore": round(zs_W, 6),
            }

            # Signature policy with carry-forward
            active_bank = bank
            if is_last and liquidation_bank is not None:
                active_bank = liquidation_bank
                print(f"  [FINAL EPISODE] Switching to liquidation bank")

            try:
                z_test_torch = torch.from_numpy(z_np)
                prefix_raw, window_feats_raw = compute_real_features(
                    z_test_torch, T_EVAL, K_EVAL, cfg.N, ms_windows,
                )

                W_before_sig = sig_W
                _, sig_aux = self._rollout_signature(
                    z_np, prefix_raw, window_feats_raw,
                    dates_window, bar_start, spread_full,
                    active_bank, cal_by_date, all_dates_sorted,
                    grid_matrix_std, grid_means, grid_stds, grid_points,
                    overlay, config_dict, dim_n,
                    Q_init=sig_Q, W_init=sig_W, running_q2_init=sig_rq2,
                    q_max=q_max,
                )
                sig_Q = sig_aux["Q_T"]
                sig_W = sig_aux["W_T"]
                sig_rq2 = sig_aux["running_q2"]

                window_result["cumW_signature"] = round(sig_W, 6)
                window_result["cumQ_signature"] = round(sig_Q, 6)
                window_result["ep_W_signature"] = round(sig_W - W_before_sig, 6)
                window_result["n_recalibrations"] = sig_aux["n_recals"]
                window_result["day_log"] = sig_aux["day_log"]

                for d in sig_aux["day_log"]:
                    gp = d["gp"]
                    gp_usage_count[gp] = gp_usage_count.get(gp, 0) + 1

            except Exception as e:
                print(f"  window {w_idx} ({first_date}): signature eval failed: {e}")
                window_result["cumW_signature"] = None

            results_by_window.append(window_result)
            if w_idx % 10 == 0 or is_last:
                cw_sig = window_result.get("cumW_signature", "N/A")
                cw_str = f"{cw_sig:.6f}" if isinstance(cw_sig, float) else "N/A"
                print(f"  window {w_idx}/{n_windows} ({first_date}-{last_date}): "
                      f"cumW_sig={cw_str} Q_sig={sig_Q:.4f}")

        # Terminal penalty only at end
        dollar_per_unit = self._compute_dollar_per_unit(df)
        final_penalty_sig = alpha * sig_Q * sig_Q
        J_final_sig = sig_W - final_penalty_sig - phi * sig_rq2
        J_final_ou = ou_W - alpha * ou_Q * ou_Q - phi * ou_rq2
        J_final_zs = zs_W - alpha * zs_Q * zs_Q - phi * zs_rq2

        ep_W_sigs = [w["ep_W_signature"] for w in results_by_window
                     if w.get("ep_W_signature") is not None]

        aggregate = {
            "n_windows": n_windows, "mode": "carry_forward",
            "W_total_signature": round(sig_W, 6),
            "Q_final_signature": round(sig_Q, 6),
            "J_final_signature": round(J_final_sig, 6),
            "dollar_pnl_signature": round(sig_W * dollar_per_unit, 0),
            "W_total_ou": round(ou_W, 6),
            "J_final_ou": round(J_final_ou, 6),
            "W_total_zscore": round(zs_W, 6),
            "J_final_zscore": round(J_final_zs, 6),
            "W_total_notrade": round(nt_W, 6),
            "dollar_per_spread_unit": round(dollar_per_unit, 0),
        }
        if ep_W_sigs:
            aggregate["lo_sharpe_W_signature"] = round(
                lo_corrected_sharpe(np.array(ep_W_sigs)), 4)

        return {
            "oos_start": cfg.oos_start,
            "K_eval": K_EVAL, "T_eval": T_EVAL, "N": cfg.N,
            "windows": sorted(cfg.windows), "overlay": overlay_name,
            "mode": "carry_forward", "q_max": cfg.q_max,
            "n_bank_policies": len(bank),
            "results": results_by_window,
            "aggregate": aggregate,
            "grid_usage": {
                "unique_gp_count": len(gp_usage_count),
                "gp_histogram": {str(k): v for k, v in sorted(gp_usage_count.items())},
            },
        }
