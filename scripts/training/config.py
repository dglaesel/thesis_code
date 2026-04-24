"""Configuration and result dataclasses for training and evaluation.

AssetConfig is extended from the pattern in historical_backtest_v2.py
to include evaluation-specific fields (contract_size, oos_start, etc.).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# AssetConfig — asset-specific data layout + evaluation parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AssetConfig:
    """Configuration for one asset class / pair.

    Encodes data layout, trading parameters, and column names so that
    training, evaluation, and precompute scripts are fully generic.
    """

    asset_class: str                      # "petroleum", "equities", "crypto"
    pair_name: str
    tz: str                               # IANA timezone
    bars_per_day: int                     # number of intraday bars in one trading day
    annualization: int                    # trading days per year
    close_a_col: str                      # column name for asset A close
    close_b_col: str                      # column name for asset B close
    time_col: str                         # primary time column in bar file
    bar_file: str                         # relative to data_dir
    cal_subdir: str                       # relative to results_dir
    contract_size: float                  # 42000 petroleum, 100 equities
    trading_cost: float                   # proportional cost c
    oos_start: str = "2021-01-01"         # OOS period start date
    dollar_per_unit_override: Optional[float] = None  # if set, skip price-based derivation
    windows_bars: tuple[int, ...] = (5, 20, 50)  # signature windows in bars

    # --- Factory classmethods ---

    @classmethod
    def petroleum(cls, pair_name: str = "petroleum") -> AssetConfig:
        return cls(
            asset_class="petroleum",
            pair_name=pair_name,
            tz="America/Chicago",
            bars_per_day=7,
            annualization=252,
            close_a_col="close_HO",
            close_b_col="close_RB",
            time_col="hour_bin",
            bar_file=os.path.join(pair_name, "hourly.csv"),
            cal_subdir=pair_name,
            contract_size=42_000.0,
            trading_cost=0.00015,
            oos_start="2021-01-01",
            windows_bars=(3, 7, 35),
        )

    @classmethod
    def equities(cls, pair_name: str = "V_MA") -> AssetConfig:
        return cls(
            asset_class="equities",
            pair_name=pair_name,
            tz="America/New_York",
            bars_per_day=26,            # 15-min bars, ~26/day
            annualization=252,
            close_a_col="close_a",
            close_b_col="close_b",
            time_col="timestamp",
            bar_file=os.path.join(pair_name, "15min", "aligned.csv"),
            cal_subdir=os.path.join(pair_name, "15min"),
            contract_size=100.0,        # equity lots
            trading_cost=0.001,
            oos_start="2021-01-01",
            windows_bars=(12, 26, 130),
        )

    @classmethod
    def crypto(cls, pair_name: str = "SOL_ETH") -> AssetConfig:
        return cls(
            asset_class="crypto",
            pair_name=pair_name,
            tz="UTC",
            bars_per_day=288,           # 5-min bars
            annualization=365,
            close_a_col="close_a",
            close_b_col="close_b",
            time_col="timestamp",
            bar_file=os.path.join(pair_name, "bars_5m.csv"),
            cal_subdir=pair_name,
            contract_size=1.0,
            trading_cost=0.001,
            oos_start="2024-01-01",
            windows_bars=(12, 48, 288),
        )


# ---------------------------------------------------------------------------
# TrainConfig — all training parameters (YAML + CLI merged)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainConfig:
    """Frozen dataclass merging YAML config and CLI args for training."""

    # Dynamics
    T: float
    K: int
    alpha: float
    phi: float
    eta: float
    c: float
    v_bar: float
    Q0: float
    mu: float

    # Policy
    N: int
    arch: str                    # "alin", "adnn", or "alstm"
    hidden: int
    windows: tuple[int, ...]

    # Training
    M: int
    num_epochs: int
    batch_size: int
    eval_every: int
    eval_batch_size: int
    learning_rate: float
    grad_clip: float
    lr_factor: float
    lr_patience: int
    lr_cooldown: int
    lr_min: float
    warm_restarts: int
    epochs_per_audition: int
    val_frac_of_train: float

    # Q-max (optional)
    q_max: Optional[float] = None
    random_q0: bool = False     # if True, Q0 ~ Uniform[-q_max, q_max]

    # Paths / identifiers
    level: str = "L1"
    tier: str = "T2"
    H: float = 0.5
    seed: int = 0
    integrator: str = "exact"
    m_max: int = 4
    feature_dtype: str = "float32"
    split_mode: str = "index"
    run_id: str = ""
    feature_run_id: str = ""
    features_root: str = "results/phase2/features"
    runs_root: str = "results/phase2/runs"
    manifest_path: str = "results/run_manifest.txt"
    iisignature_method: str = "logsigjoin"

    # Device
    device: str = "cpu"
    force: bool = False
    preload: bool = False

    # HJB benchmark
    hjb_benchmark: bool = False
    oracle: bool = False

    @classmethod
    def from_yaml_and_args(cls, config: dict, args) -> TrainConfig:
        """Build TrainConfig from YAML dict + argparse namespace."""
        p2 = config.get("phase2", {})

        # Determine arch
        arch_raw = getattr(args, "arch", "adnn")
        arch = _canonical_arch(arch_raw)

        # Windows
        windows_str = getattr(args, "windows", None)
        if windows_str:
            windows = tuple(sorted(int(w) for w in windows_str.split(",")))
        else:
            windows = tuple(sorted(int(w) for w in p2.get("windows_bars", [5, 20, 50])))

        # Q-max
        q_max = config.get("q_max", getattr(args, "q_max", None))
        if q_max is not None:
            q_max = float(q_max)

        # Tier
        tier = (getattr(args, "tier", None) or "T2").upper()

        # Integrator
        integrator = getattr(args, "integrator", None)
        level = getattr(args, "level", "L1")
        if integrator is None:
            if level == "L1":
                integrator = str(p2.get("integrator_L1", "exact"))
            else:
                integrator = str(p2.get("integrator_L2L3", "milstein"))

        # Feature run ID
        run_id = getattr(args, "run_id", "")
        feature_run_id = getattr(args, "feature_run_id", None) or run_id

        # K override
        K = int(getattr(args, "K", None) or config.get("K", 500))

        return cls(
            T=float(config.get("T", 1.0)),
            K=K,
            alpha=float(config.get("alpha", 1.0)),
            phi=float(config.get("phi", 0.02)),
            eta=float(getattr(args, "eta", None) or config.get("eta", 0.0)),
            c=float(getattr(args, "prop_cost", None) or config.get("c", 0.002)),
            v_bar=float(config.get("v_bar", 5.0)),
            Q0=float(config.get("Q_0", 0.0)),
            mu=float(p2.get("spread_params", {}).get("mu", config.get("mu", 0.0))),
            N=int(getattr(args, "N", 4)),
            arch=arch,
            hidden=int(getattr(args, "hidden", 64)),
            windows=windows,
            M=int(p2.get("M", 131072)),
            num_epochs=int(getattr(args, "num_epochs", None) or p2.get("num_epochs", 1500)),
            batch_size=int(getattr(args, "batch_size", None) or p2.get("batch_size", 4096)),
            eval_every=int(getattr(args, "eval_every", None) or p2.get("eval_every", 20)),
            eval_batch_size=int(getattr(args, "eval_batch_size", None) or p2.get("eval_batch_size", 4096)),
            learning_rate=float(p2.get("learning_rate", 1e-3)),
            grad_clip=float(p2.get("grad_clip", 1.0)),
            lr_factor=float(p2.get("lr_factor", 0.5)),
            lr_patience=int(p2.get("lr_patience", 15)),
            lr_cooldown=int(p2.get("lr_cooldown", 5)),
            lr_min=float(p2.get("lr_min", 1e-5)),
            warm_restarts=int(p2.get("warm_restarts", 3)) if arch in ("adnn", "alstm") else 1,
            epochs_per_audition=int(p2.get("epochs_per_audition", 30)),
            val_frac_of_train=float(p2.get("val_frac_of_train", 0.2)),
            q_max=q_max,
            random_q0=bool(config.get("random_q0", q_max is not None)),
            level=level,
            tier=tier,
            H=float(getattr(args, "H", 0.5)),
            seed=int(getattr(args, "seed", 0)),
            integrator=integrator,
            m_max=int(p2.get("m_max", 4)),
            feature_dtype=str(p2.get("feature_dtype", "float32")),
            split_mode=getattr(args, "split_mode", None) or str(p2.get("split_mode", "index")),
            run_id=run_id,
            feature_run_id=feature_run_id,
            features_root=str(p2.get("features_root", "results/phase2/features")),
            runs_root=str(p2.get("runs_root", "results/phase2/runs")),
            manifest_path=str(p2.get("manifest_path", "results/run_manifest.txt")),
            iisignature_method=str(p2.get("iisignature_method", "logsigjoin")),
            device=str(getattr(args, "device", config.get("device", "cpu"))),
            force=bool(getattr(args, "force", False)),
            preload=bool(getattr(args, "preload", False)),
            hjb_benchmark=bool(getattr(args, "hjb_benchmark", False)),
            oracle=bool(getattr(args, "oracle", False)),
        )


# ---------------------------------------------------------------------------
# EvalConfig — evaluation parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalConfig:
    """Configuration for walk-forward bank evaluation."""

    asset: AssetConfig
    data_dir: str
    results_dir: str
    config_path: str
    runs_root: str
    features_root: str
    N: int = 4
    arch: str = "adnn"
    hidden: int = 64
    windows: tuple[int, ...] = (5, 20, 50)
    seeds: tuple[int, ...] = (0, 1, 2)
    overlay_names: tuple[str, ...] = ("none",)
    overlay_name: str = "none"             # per-run overlay (used by evaluator_v2)
    overlay_kwargs: tuple = ()             # key-value pairs for overlay, e.g. ("threshold", 0.75)
    oos_start: str = "2021-01-01"
    run_id_prefix: str = "hist_bank_gp"
    feature_id_prefix: Optional[str] = None  # defaults to run_id_prefix
    output_dir: Optional[str] = None
    q_max: Optional[float] = None
    # LSTM benchmark
    lstm_runs_root: Optional[str] = None   # if set, LSTM bank loads from here
    # Carry-forward specific
    liquidation_runs_root: Optional[str] = None
    liquidation_run_id_prefix: str = "hist_bank_gp"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    """Output of PolicyTrainer.train()."""

    run_dir: str
    best_val_J: float
    train_metrics: dict
    val_metrics: dict
    test_metrics: dict
    baselines: dict
    risk_metrics: dict
    total_epochs: int
    elapsed_seconds: float
    qmax_violations: int = 0
    max_q_observed: float = 0.0


@dataclass
class EvalResult:
    """Output of BankEvaluator / CarryForwardEvaluator for one overlay."""

    overlay_name: str
    results_by_window: list
    aggregate: dict
    spread_context: dict
    grid_usage: dict
    output_path: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canonical_arch(arch: str) -> str:
    a = arch.strip()
    if a in {"alin", "A_lin"}:
        return "alin"
    if a in {"adnn", "A_dnn"}:
        return "adnn"
    if a in {"alstm", "A_lstm"}:
        return "alstm"
    raise ValueError(f"Unknown arch '{arch}'")
