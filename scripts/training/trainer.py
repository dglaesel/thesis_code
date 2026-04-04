"""PolicyTrainer — unified training class for signature policies.

Replaces phase2_train.py + historical_bank_train_qmax.py with a single
OOP class.  Key improvements:
  - q_max support is integrated (not a separate script)
  - Random Q0 sampling: Q0 ~ Uniform[-q_max, q_max] per trajectory
  - Asset-agnostic via TrainConfig
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.phase2_core import (
    LOGSIG_DIMS,
    LOGSIG_DIMS_3D,
    Phase2Params,
    build_phase2_params,
    build_tier2_params,
    dtype_from_name,
    format_float_tag,
    make_feature_dir,
    rollout_baseline_rule,
    rollout_objective,
)
from src.phase2_core import rollout_recurrent
from src.policy import DNNPolicy, LinearPolicy, LSTMPolicy
from src.repro_manifest import append_manifest_line, get_code_version_id, get_python_version, utc_now_iso

from scripts.training.baselines import (
    baseline_buyhold,
    baseline_no_trade,
    tune_ou_linear_baseline,
    tune_zscore_baseline,
    zscore_rollout,
)
from scripts.training.config import TrainConfig, TrainResult
from scripts.training.data_loader import load_data_views
from scripts.training.features import extract_multiscale_features
from scripts.training.metrics import compute_risk_block
from scripts.training.rollout import rollout_qmax, rollout_qmax_recurrent


class PolicyTrainer:
    """Train a signature policy on precomputed features.

    Handles both unconstrained (rollout_objective) and Q-max constrained
    (rollout_qmax) training in a single class.
    """

    def __init__(self, config: TrainConfig, project_root: str) -> None:
        self.config = config
        self.project_root = project_root
        self.device = self._resolve_device(config.device)

    def train(self) -> TrainResult:
        """Execute the full training pipeline."""
        cfg = self.config
        params = self._build_params()
        data = self._load_data(params)
        train_sub_idx, val_idx = self._split_train_val(data)

        window_feats_list = data.get("pool_window_feats", [])
        norm_stats = data.get("norm_stats", None)

        # Policy dimensions
        logsig_dims = LOGSIG_DIMS_3D if cfg.oracle else LOGSIG_DIMS
        dim_n = logsig_dims[cfg.N]
        n_groups = 1 + len(cfg.windows)
        policy_input_dim = n_groups * dim_n

        if cfg.windows:
            print(f"[trainer] multi-scale: windows={list(cfg.windows)}, n_groups={n_groups}, "
                  f"policy_input_dim={policy_input_dim}, hidden={cfg.hidden}")

        # Setup output directory
        run_dir = self._make_run_dir()
        Path(run_dir).mkdir(parents=True, exist_ok=True)

        # Training loop with warm restarts
        curve_rows, best_val_j, best_state, global_epoch = self._training_loop(
            params, data, train_sub_idx, val_idx,
            window_feats_list, norm_stats, dim_n, policy_input_dim,
        )

        # Save training curve
        curve_path = os.path.join(run_dir, "training_curve.csv")
        with open(curve_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_J", "val_J"])
            w.writerows(curve_rows)

        # Restore best model
        policy = self._build_policy(cfg.arch, policy_input_dim, cfg.hidden)
        if best_state is not None:
            policy.load_state_dict(best_state)

        # Final evaluation
        result = self._final_evaluation(
            policy, params, data, train_sub_idx, val_idx,
            window_feats_list, norm_stats, dim_n,
            run_dir, best_val_j, global_epoch,
        )

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_params(self) -> Phase2Params:
        """Build Phase2Params from config, applying CLI overrides."""
        cfg = self.config
        yaml_dict = self._load_yaml_for_params()
        if cfg.tier == "T2":
            params = build_tier2_params(yaml_dict, cfg.level, cfg.H)
        else:
            params = build_phase2_params(yaml_dict, cfg.level, cfg.H)

        import dataclasses
        overrides = {}
        if cfg.eta != params.eta:
            overrides["eta"] = cfg.eta
        if cfg.c != params.c:
            overrides["c"] = cfg.c
        if cfg.v_bar != params.v_bar:
            overrides["v_bar"] = cfg.v_bar
        if cfg.alpha != params.alpha:
            overrides["alpha"] = cfg.alpha
        if cfg.phi != params.phi:
            overrides["phi"] = cfg.phi
        if overrides:
            params = dataclasses.replace(params, **overrides)
            print(f"[trainer] parameter overrides: {overrides}")
        return params

    def _load_yaml_for_params(self) -> dict:
        """Load YAML config dict needed by build_*_params."""
        # Reconstruct a minimal config dict that build_tier2_params expects
        cfg = self.config
        return {
            "T": cfg.T,
            "K": cfg.K,
            "alpha": cfg.alpha,
            "phi": cfg.phi,
            "eta": cfg.eta,
            "c": cfg.c,
            "v_bar": cfg.v_bar,
            "Q_0": cfg.Q0,
            "mu": cfg.mu,
            "phase2": {
                "spread_params": {"mu": cfg.mu},
            },
            # tier2 defaults — these get overridden per grid point by the
            # config YAML.  For the OOP path we keep defaults.
            "tier2": {
                "kappa0": 5.0,
                "delta_kappa": 0.0,
                "gamma": 50.0,
                "alpha_cir": 3.0,
                "theta": 0.04,
                "xi": 0.30,
                "V0": 0.04,
                "seed_cir_offset": 10000,
            },
        }

    def _load_data(self, params: Phase2Params) -> dict:
        cfg = self.config
        feature_dir = make_feature_dir(
            cfg.features_root, level=cfg.level, H=cfg.H, seed=cfg.seed,
            integrator=cfg.integrator, run_id=cfg.feature_run_id,
        )
        if cfg.tier == "T2":
            parts = feature_dir.split(os.sep)
            for i, p in enumerate(parts):
                if p == cfg.feature_run_id:
                    parts.insert(i + 1, "tier_T2")
                    break
            feature_dir = os.sep.join(parts)
        if cfg.oracle:
            feature_dir = feature_dir + "_oracle"
        if not os.path.isdir(feature_dir):
            raise FileNotFoundError(
                f"Feature directory not found: {feature_dir}. Run phase2_precompute first."
            )

        expected_feat_dim = LOGSIG_DIMS_3D[cfg.m_max] if cfg.oracle else None
        preload = cfg.preload and cfg.split_mode == "index"
        data = load_data_views(
            feature_dir=feature_dir,
            split_mode=cfg.split_mode,
            m_max=cfg.m_max,
            feature_dtype=dtype_from_name(cfg.feature_dtype),
            K=params.K,
            windows=list(cfg.windows) or None,
            expected_feature_dim=expected_feat_dim,
            preload=preload,
        )
        self._feature_dir = feature_dir
        return data

    def _split_train_val(self, data: dict) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        val_frac = cfg.val_frac_of_train
        if data["mode"] == "index":
            all_train = data["train_idx"]
        else:
            all_train = np.arange(int(data["train_feats"].shape[0]))
        val_rng = np.random.default_rng(cfg.seed + 999)
        perm = val_rng.permutation(len(all_train))
        n_val = max(1, int(round(val_frac * len(all_train))))
        if data["mode"] == "index":
            val_idx = np.sort(all_train[perm[:n_val]])
            train_sub_idx = np.sort(all_train[perm[n_val:]])
        else:
            val_idx = np.sort(perm[:n_val])
            train_sub_idx = np.sort(perm[n_val:])
        n_test = len(data["test_idx"]) if data["mode"] == "index" else int(data["test_feats"].shape[0])
        print(f"[trainer] train/val/test sizes: {len(train_sub_idx)}/{len(val_idx)}/{n_test}")
        return train_sub_idx, val_idx

    def _make_run_dir(self) -> str:
        cfg = self.config
        tier_prefix = "tier_T2" if cfg.tier == "T2" else ""
        oracle_suffix = "_oracle" if cfg.oracle else ""
        run_dir = os.path.join(
            cfg.runs_root, cfg.run_id, tier_prefix,
            f"level_{cfg.level}", f"H_{format_float_tag(cfg.H)}",
            f"seed_{cfg.seed}", f"integrator_{cfg.integrator}",
            f"N_{cfg.N}", f"arch_{cfg.arch}{oracle_suffix}",
        )
        run_dir = os.path.normpath(run_dir)
        if os.path.isdir(run_dir) and not cfg.force:
            existing = [x for x in os.listdir(run_dir) if not x.startswith(".")]
            if existing:
                raise FileExistsError(f"Run directory already contains files: {run_dir}. Use --force.")
        return run_dir

    def _build_policy(self, arch: str, dim_in: int, hidden: int = 64) -> torch.nn.Module:
        if arch == "alin":
            return LinearPolicy(dim_in).to(dtype=torch.float64, device=self.device)
        if arch == "adnn":
            return DNNPolicy(dim_in, hidden=hidden).to(dtype=torch.float64, device=self.device)
        if arch == "alstm":
            return LSTMPolicy(input_dim=2, hidden_dim=hidden).to(dtype=torch.float64, device=self.device)
        raise ValueError(f"Unknown arch '{arch}'")

    def _sample_q0(self, M: int) -> torch.Tensor | None:
        """Sample initial inventory for each trajectory."""
        cfg = self.config
        if cfg.q_max and cfg.random_q0:
            return torch.empty(M, dtype=torch.float64, device=self.device).uniform_(
                -cfg.q_max, cfg.q_max
            )
        return None

    def _rollout_fn(self, Z, features, policy, params, *, save_paths=False, Q0=None):
        """Dispatch to the correct rollout based on policy type and Q-max."""
        cfg = self.config
        is_rec = getattr(policy, "is_recurrent", False)
        if is_rec:
            if cfg.q_max:
                return rollout_qmax_recurrent(
                    Z=Z, policy=policy, params=params,
                    q_max=cfg.q_max, Q0=Q0, save_paths=save_paths,
                )
            return rollout_recurrent(Z=Z, policy=policy, params=params,
                                     save_paths=save_paths, Q0=Q0)
        if cfg.q_max:
            return rollout_qmax(
                Z=Z, features=features, policy=policy, params=params,
                q_max=cfg.q_max, Q0=Q0, save_paths=save_paths,
            )
        return rollout_objective(Z=Z, features=features, policy=policy,
                                 params=params, save_paths=save_paths)

    def _eval_on_indices(
        self, *, policy, feats_mm, z_mm, indices, dim_n, params,
        window_feats_list, norm_stats,
    ) -> dict[str, float]:
        cfg = self.config
        is_rec = getattr(policy, "is_recurrent", False)
        total = 0
        sum_j = sum_w = sum_q2 = sum_turn = 0.0
        wfl = window_feats_list or []

        policy.eval()
        with torch.no_grad():
            for start in range(0, len(indices), cfg.eval_batch_size):
                sl = indices[start: start + cfg.eval_batch_size]
                z_t = torch.tensor(np.ascontiguousarray(z_mm[sl, :]),
                                   dtype=torch.float64, device=self.device)
                if is_rec:
                    feat = None
                else:
                    feat = extract_multiscale_features(
                        feats_mm, wfl, sl, dim_n, norm_stats,
                        dtype=torch.float64, device=self.device,
                    )
                j_path, aux = self._rollout_fn(z_t, feat, policy, params)
                b = len(sl)
                total += b
                sum_j += float(j_path.sum().item())
                sum_w += float(aux["W_T"].sum().item())
                sum_q2 += float((aux["Q_T"] * aux["Q_T"]).sum().item())
                sum_turn += float(aux["turnover"].sum().item())

        if total == 0:
            raise ValueError("Evaluation received empty index set.")
        return {
            "J": sum_j / total,
            "E_WT": sum_w / total,
            "E_QT2": sum_q2 / total,
            "turnover": sum_turn / total,
        }

    def _eval_pathwise(
        self, *, policy, feats_mm, z_mm, indices, dim_n, params,
        window_feats_list, norm_stats,
    ) -> dict[str, np.ndarray]:
        cfg = self.config
        is_rec = getattr(policy, "is_recurrent", False)
        K_plus_1 = params.K + 1
        total = len(indices)
        W_path_all = np.empty((total, K_plus_1), dtype=np.float64)
        Q_path_all = np.empty((total, K_plus_1), dtype=np.float64)
        W_T_all = np.empty(total, dtype=np.float64)
        turnover_all = np.empty(total, dtype=np.float64)
        wfl = window_feats_list or []

        policy.eval()
        cursor = 0
        with torch.no_grad():
            for start in range(0, total, cfg.eval_batch_size):
                sl = indices[start: start + cfg.eval_batch_size]
                z_t = torch.tensor(np.ascontiguousarray(z_mm[sl, :]),
                                   dtype=torch.float64, device=self.device)
                if is_rec:
                    feat = None
                else:
                    feat = extract_multiscale_features(
                        feats_mm, wfl, sl, dim_n, norm_stats,
                        dtype=torch.float64, device=self.device,
                    )
                _, aux = self._rollout_fn(z_t, feat, policy, params, save_paths=True)
                b = len(sl)
                W_path_all[cursor:cursor + b] = aux["W_path"].cpu().numpy()
                Q_path_all[cursor:cursor + b] = aux["Q_path"].cpu().numpy()
                W_T_all[cursor:cursor + b] = aux["W_T"].cpu().numpy()
                turnover_all[cursor:cursor + b] = aux["turnover"].cpu().numpy()
                cursor += b

        return {
            "W_T": W_T_all, "W_path": W_path_all,
            "Q_path": Q_path_all, "turnover": turnover_all,
        }

    def _training_loop(
        self, params, data, train_sub_idx, val_idx,
        window_feats_list, norm_stats, dim_n, policy_input_dim,
    ) -> tuple[list, float, dict | None, int]:
        cfg = self.config
        t_start = time.time()
        curve_rows = []
        best_val_j = -float("inf")
        best_state = None
        global_epoch = 0

        # Validation evaluator
        def val_j_now(policy_):
            if data["mode"] == "index":
                vm = self._eval_on_indices(
                    policy=policy_, feats_mm=data["pool_feats"], z_mm=data["pool_z"],
                    indices=val_idx, dim_n=dim_n, params=params,
                    window_feats_list=window_feats_list, norm_stats=norm_stats,
                )
            else:
                vm = self._eval_on_indices(
                    policy=policy_, feats_mm=data["train_feats"], z_mm=data["train_z"],
                    indices=val_idx, dim_n=dim_n, params=params,
                    window_feats_list=window_feats_list, norm_stats=norm_stats,
                )
            return float(vm["J"])

        for restart in range(cfg.warm_restarts):
            restart_seed = cfg.seed + restart * 1000
            rng = np.random.default_rng(restart_seed)
            torch.manual_seed(restart_seed)

            policy = self._build_policy(cfg.arch, policy_input_dim, cfg.hidden)
            optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max",
                factor=cfg.lr_factor, patience=cfg.lr_patience,
                cooldown=cfg.lr_cooldown, min_lr=cfg.lr_min,
            )

            is_final = (restart == cfg.warm_restarts - 1)
            run_epochs = cfg.num_epochs if is_final else cfg.epochs_per_audition

            if cfg.warm_restarts > 1:
                tag = "FINAL" if is_final else "audition"
                print(f"[trainer] restart {restart+1}/{cfg.warm_restarts} ({tag} — {run_epochs} epochs)")

            for ep in range(1, run_epochs + 1):
                global_epoch += 1

                if is_final and ep == 1 and best_state is not None:
                    policy.load_state_dict(best_state)
                    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode="max",
                        factor=cfg.lr_factor, patience=cfg.lr_patience,
                        cooldown=cfg.lr_cooldown, min_lr=cfg.lr_min,
                    )
                    print(f"[trainer] loaded best restart init (val_J={best_val_j:.6f})")

                # Training step
                batch_idx = rng.choice(train_sub_idx, size=min(cfg.batch_size, len(train_sub_idx)), replace=False)
                is_rec = getattr(policy, "is_recurrent", False)
                if data["mode"] == "index":
                    feat_src, z_src = data["pool_feats"], data["pool_z"]
                    wfl = window_feats_list
                else:
                    feat_src, z_src = data["train_feats"], data["train_z"]
                    wfl = []
                z_t = torch.tensor(np.ascontiguousarray(z_src[batch_idx, :]),
                                   dtype=torch.float64, device=self.device)
                if is_rec:
                    feat = None
                else:
                    feat = extract_multiscale_features(
                        feat_src, wfl, batch_idx, dim_n, norm_stats,
                        dtype=torch.float64, device=self.device,
                    )

                # Random Q0 for Q-max training
                Q0 = self._sample_q0(len(batch_idx))

                policy.train()
                optimizer.zero_grad(set_to_none=True)
                j_path, _ = self._rollout_fn(z_t, feat, policy, params, Q0=Q0)
                loss = -j_path.mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Encountered non-finite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
                optimizer.step()

                train_j = float(j_path.mean().item())
                val_j = float("nan")
                if ep == 1 or ep % cfg.eval_every == 0 or ep == run_epochs:
                    val_j = val_j_now(policy)
                    scheduler.step(val_j)
                    if val_j > best_val_j:
                        best_val_j = val_j
                        best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

                curve_rows.append((global_epoch, train_j, val_j))
                if ep == 1 or ep % cfg.eval_every == 0 or ep == run_epochs:
                    print(f"[trainer] epoch={global_epoch} (r{restart+1} e{ep}/{run_epochs}) "
                          f"train_J={train_j:.6f} val_J={val_j:.6f}")

        return curve_rows, best_val_j, best_state, global_epoch

    def _final_evaluation(
        self, policy, params, data, train_sub_idx, val_idx,
        window_feats_list, norm_stats, dim_n,
        run_dir, best_val_j, global_epoch,
    ) -> TrainResult:
        cfg = self.config
        t_start = time.time()

        # Metrics on train/val/test
        if data["mode"] == "index":
            feats_mm, z_mm = data["pool_feats"], data["pool_z"]
            test_idx = data["test_idx"]
        else:
            feats_mm, z_mm = data["train_feats"], data["train_z"]
            test_idx = np.arange(int(data["test_feats"].shape[0]))

        common = dict(feats_mm=feats_mm, z_mm=z_mm, dim_n=dim_n, params=params,
                      window_feats_list=window_feats_list, norm_stats=norm_stats)

        train_metrics = self._eval_on_indices(policy=policy, indices=train_sub_idx, **common)
        val_metrics = self._eval_on_indices(policy=policy, indices=val_idx, **common)

        if data["mode"] == "index":
            test_metrics = self._eval_on_indices(policy=policy, indices=data["test_idx"], **common)
            z_train = np.asarray(data["pool_z"][train_sub_idx, :], dtype=np.float64)
            z_test = np.asarray(data["pool_z"][data["test_idx"], :], dtype=np.float64)
        else:
            # For independent split, use test arrays directly
            is_rec = getattr(policy, "is_recurrent", False)
            test_total = 0
            sum_j = sum_w = sum_q2 = sum_turn = 0.0
            test_feats, test_z = data["test_feats"], data["test_z"]
            policy.eval()
            with torch.no_grad():
                for start in range(0, int(test_feats.shape[0]), cfg.eval_batch_size):
                    sl = slice(start, min(start + cfg.eval_batch_size, int(test_feats.shape[0])))
                    z_t = torch.tensor(np.ascontiguousarray(test_z[sl, :]),
                                       dtype=torch.float64, device=self.device)
                    if is_rec:
                        feat = None
                        b = z_t.shape[0]
                    else:
                        feat = extract_multiscale_features(
                            test_feats, [], sl, dim_n, norm_stats,
                            dtype=torch.float64, device=self.device,
                        )
                        b = int(feat.shape[0])
                    j_path, aux = self._rollout_fn(z_t, feat, policy, params)
                    test_total += b
                    sum_j += float(j_path.sum().item())
                    sum_w += float(aux["W_T"].sum().item())
                    sum_q2 += float((aux["Q_T"] * aux["Q_T"]).sum().item())
                    sum_turn += float(aux["turnover"].sum().item())
            test_metrics = {
                "J": sum_j / test_total, "E_WT": sum_w / test_total,
                "E_QT2": sum_q2 / test_total, "turnover": sum_turn / test_total,
            }
            z_train = np.asarray(data["train_z"][train_sub_idx, :], dtype=np.float64)
            z_test = np.asarray(data["test_z"], dtype=np.float64)

        # Baselines
        base_cfg = self._get_baseline_config()
        q_target = float(base_cfg["q_target"])
        baseline = {
            "NoTrade_test": baseline_no_trade(z_test, params),
            "BuyHold_test": baseline_buyhold(z_test, params, q_target=q_target),
            "OU_linear": tune_ou_linear_baseline(
                z_train, z_test, params,
                cz_grid=[float(x) for x in base_cfg["ou_cz_grid"]],
                cq_grid=[float(x) for x in base_cfg["ou_cq_grid"]],
            ),
            "ZScore": tune_zscore_baseline(
                z_train, z_test, params,
                entry_grid=[float(x) for x in base_cfg["zscore_entry_grid"]],
                exit_grid=[float(x) for x in base_cfg["zscore_exit_grid"]],
                q_target=q_target,
            ),
        }

        # Save policy
        model_path = os.path.join(run_dir, "policy.pt")
        torch.save(policy.state_dict(), model_path)

        # Pathwise evaluation
        print("[trainer] pathwise evaluation on test set...")
        if data["mode"] == "index":
            pw_policy = self._eval_pathwise(
                policy=policy, feats_mm=data["pool_feats"], z_mm=data["pool_z"],
                indices=data["test_idx"], dim_n=dim_n, params=params,
                window_feats_list=window_feats_list, norm_stats=norm_stats,
            )
        else:
            pw_policy = self._eval_pathwise(
                policy=policy, feats_mm=data["test_feats"], z_mm=data["test_z"],
                indices=np.arange(int(data["test_feats"].shape[0])),
                dim_n=dim_n, params=params,
                window_feats_list=window_feats_list, norm_stats=norm_stats,
            )

        # Q-max violation check
        qmax_violations = 0
        max_q_observed = 0.0
        if cfg.q_max:
            Q_abs = np.abs(pw_policy["Q_path"])
            qmax_violations = int(np.sum(Q_abs > cfg.q_max + 1e-6))
            max_q_observed = float(Q_abs.max())
            if qmax_violations > 0:
                print(f"[trainer] WARNING: {qmax_violations} Q-max violations!")
            else:
                print(f"[trainer] Q-max constraint satisfied, max |Q|={max_q_observed:.4f}")

        # Baseline pathwise
        cz_best = baseline["OU_linear"]["cz"]
        cq_best = baseline["OU_linear"]["cq"]
        def _ou_rule(_k, z_k, q):
            return -cz_best * (z_k - params.mu) - cq_best * q
        _, pw_ou_aux = rollout_baseline_rule(
            Z=z_test, params=params, control_rule=_ou_rule, save_paths=True)
        _, pw_zs_aux = zscore_rollout(
            z_test, params,
            z_mean=baseline["ZScore"]["z_mean"], z_std=baseline["ZScore"]["z_std"],
            entry=baseline["ZScore"]["entry"], exit_=baseline["ZScore"]["exit"],
            q_target=q_target, save_paths=True)

        risk_metrics = {
            "policy": compute_risk_block(pw_policy["W_T"], pw_policy["W_path"], params.T),
            "OU_linear": compute_risk_block(pw_ou_aux["W_T"], pw_ou_aux["W_path"], params.T),
            "ZScore": compute_risk_block(pw_zs_aux["W_T"], pw_zs_aux["W_path"], params.T),
        }

        # Save pathwise
        pathwise_dir = os.path.join(run_dir, "pathwise")
        Path(pathwise_dir).mkdir(exist_ok=True)
        np.save(os.path.join(pathwise_dir, "policy_W_path.npy"), pw_policy["W_path"])
        np.save(os.path.join(pathwise_dir, "policy_Q_path.npy"), pw_policy["Q_path"])
        np.save(os.path.join(pathwise_dir, "ou_linear_W_path.npy"), pw_ou_aux["W_path"])
        np.save(os.path.join(pathwise_dir, "zscore_W_path.npy"), pw_zs_aux["W_path"])

        elapsed = time.time() - t_start
        print(f"[trainer] risk metrics — policy sharpe={risk_metrics['policy']['sharpe']:.4f} "
              f"mdd={risk_metrics['policy']['mean_mdd']:.4f}")

        # Save summary JSON
        summary = {
            "variant": "qmax" if cfg.q_max else "standard",
            "q_max": cfg.q_max,
            "random_q0": cfg.random_q0,
            "level": cfg.level, "tier": cfg.tier,
            "H": cfg.H, "seed": cfg.seed, "N": cfg.N, "arch": cfg.arch,
            "split_mode": cfg.split_mode, "integrator": cfg.integrator,
            "device": str(self.device),
            "feature_dir": getattr(self, "_feature_dir", ""),
            "run_dir": run_dir,
            "n_restarts": cfg.warm_restarts,
            "total_epochs": global_epoch,
            "n_train": len(train_sub_idx), "n_val": len(val_idx),
            "hidden": cfg.hidden, "windows": list(cfg.windows),
            "n_feature_groups": 1 + len(cfg.windows),
            "policy_input_dim": (LOGSIG_DIMS_3D if cfg.oracle else LOGSIG_DIMS)[cfg.N] * (1 + len(cfg.windows)),
            "feature_run_id": cfg.feature_run_id,
            "best_val_J": best_val_j,
            "qmax_violations": qmax_violations,
            "max_q_observed": max_q_observed,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "baselines": baseline,
            "risk_metrics": risk_metrics,
            "elapsed_seconds": elapsed,
        }
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Fan chart
        try:
            import importlib.util
            fan_spec = importlib.util.spec_from_file_location(
                "plot_wealth_fan", os.path.join(self.project_root, "scripts", "plot_wealth_fan.py"))
            if fan_spec is not None:
                fan_mod = importlib.util.module_from_spec(fan_spec)
                fan_spec.loader.exec_module(fan_mod)
                fan_mod.plot_fan(run_dir, os.path.join(run_dir, "wealth_fan.png"), dpi=120)
        except Exception:
            pass

        # Manifest
        d_path = 3 if cfg.oracle else 2
        tier_tag = f"_{cfg.tier.lower()}" if cfg.tier != "T1" else ""
        oracle_tag = "_oracle" if cfg.oracle else ""
        qmax_tag = "_qmax" if cfg.q_max else ""
        append_manifest_line(
            manifest_path=cfg.manifest_path,
            created_at_utc=utc_now_iso(),
            phase=f"phase2_train{qmax_tag}_{cfg.arch}_N{cfg.N}_{cfg.integrator}{tier_tag}{oracle_tag}",
            world=cfg.level, H=cfg.H, seed=cfg.seed,
            split_mode=cfg.split_mode, d=d_path, m_max=cfg.m_max,
            iisignature_method=cfg.iisignature_method,
            M=int(data.get("pool_feats", data.get("train_feats")).shape[0]),
            K=cfg.K, dtype=cfg.feature_dtype,
            python_version=get_python_version(),
            code_version_id=get_code_version_id(cwd=self.project_root),
            config_path="(OOP)",
        )

        print(f"[trainer] done. val_J={val_metrics['J']:.6f} test_J={test_metrics['J']:.6f}, "
              f"total_epochs={global_epoch}, elapsed={elapsed:.1f}s")
        print(f"[trainer] outputs: {run_dir}")

        return TrainResult(
            run_dir=run_dir,
            best_val_J=best_val_j,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            baselines=baseline,
            risk_metrics=risk_metrics,
            total_epochs=global_epoch,
            elapsed_seconds=elapsed,
            qmax_violations=qmax_violations,
            max_q_observed=max_q_observed,
        )

    def _get_baseline_config(self) -> dict:
        """Return baseline tuning grid config."""
        return {
            "q_target": 1.0,
            "ou_cz_grid": [0.5, 1.0, 2.0, 3.0, 5.0],
            "ou_cq_grid": [0.0, 0.5, 1.0, 2.0],
            "zscore_entry_grid": [1.0, 1.5, 2.0],
            "zscore_exit_grid": [0.0, 0.25, 0.5],
        }

    @staticmethod
    def _resolve_device(device_arg: str) -> torch.device:
        if device_arg == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device_arg)
