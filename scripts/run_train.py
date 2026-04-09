#!/usr/bin/env python3
"""Unified training CLI — replaces phase2_train.py + historical_bank_train_qmax.py.

Supports both unconstrained and Q-max constrained training via a single
script.  When --q-max is set (or present in config YAML), uses rollout_qmax
with hard position clamp and optional random Q0 sampling.

Usage:
    # Standard training (same as phase2_train.py):
    python scripts/run_train.py \
        --config config/historical_bank.yaml \
        --level L1 --H 0.5 --seed 0 --N 4 --arch adnn \
        --run-id my_run --windows 3,7,35

    # Q-max training (same as historical_bank_train_qmax.py):
    python scripts/run_train.py \
        --config config/historical_bank_qmax.yaml \
        --level L1 --H 0.5 --seed 0 --N 4 --arch adnn \
        --run-id my_qmax_run --windows 3,7,35

    # Equities:
    python scripts/run_train.py \
        --config config/historical_bank_equities_qmax.yaml \
        --level L1 --H 0.5 --seed 0 --N 4 --arch adnn \
        --run-id equities_run --windows 12,26,130
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _project_root)

from scripts.training.config import TrainConfig
from scripts.training.trainer import PolicyTrainer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a signature policy (unified CLI).")
    p.add_argument("--config", type=str, default="config/historical_bank_qmax.yaml")
    p.add_argument("--level", type=str, default="L1", choices=["L1", "L2", "L3"])
    p.add_argument("--H", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--N", type=int, default=4, choices=[1, 2, 3, 4])
    p.add_argument("--arch", type=str, default="adnn", choices=["alin", "adnn", "alstm", "A_lin", "A_dnn", "A_lstm"])
    p.add_argument("--integrator", type=str, default=None, choices=["euler", "milstein", "exact"])
    p.add_argument("--split-mode", type=str, default=None, choices=["index", "independent"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=None)
    p.add_argument("--run-id", type=str, required=True)
    p.add_argument("--feature-run-id", type=str, default=None)
    p.add_argument("--tier", type=str, default="T2", choices=["T1", "T2"])
    p.add_argument("--windows", type=str, default=None,
                    help="Comma-separated window sizes (e.g. '3,7,35')")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--K", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--preload", action="store_true")
    p.add_argument("--q-max", type=float, default=None,
                    help="Override q_max from config.")
    p.add_argument("--eta", type=float, default=None)
    p.add_argument("--c", type=float, default=None, dest="prop_cost")
    p.add_argument("--hjb-benchmark", action="store_true")
    p.add_argument("--oracle", action="store_true")
    return p.parse_args()


def main():
    args = _parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    # CLI overrides for q_max
    if args.q_max is not None:
        config_dict["q_max"] = args.q_max

    train_config = TrainConfig.from_yaml_and_args(config_dict, args)

    print(f"[run_train] config={args.config}")
    print(f"[run_train] level={train_config.level} H={train_config.H} "
          f"seed={train_config.seed} N={train_config.N} arch={train_config.arch}")
    if train_config.q_max:
        print(f"[run_train] Q-max={train_config.q_max}, random_q0={train_config.random_q0}")

    trainer = PolicyTrainer(train_config, _project_root)
    result = trainer.train()

    print(f"\n[run_train] Finished. best_val_J={result.best_val_J:.6f}")


if __name__ == "__main__":
    main()
