"""Master configuration dataclasses for all pretraining fixes."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class CIRParams:
    """Parameters for the CIR stochastic volatility process.

    dV = alpha * (theta - V) * dt + xi * sqrt(V) * dW
    """

    alpha: float  # mean-reversion speed
    theta: float  # long-run variance level
    xi: float  # vol-of-vol

    @property
    def feller_ratio(self) -> float:
        """2 * alpha * theta / xi**2.  Must be > 1 for Feller condition."""
        if self.xi == 0:
            return float("inf")
        return 2.0 * self.alpha * self.theta / (self.xi ** 2)

    @property
    def feller_satisfied(self) -> bool:
        return self.feller_ratio > 1.0


@dataclass
class CIRBiasCorrectionResult:
    """Result of Tang & Chen bootstrap bias correction."""

    original: CIRParams
    corrected: CIRParams
    bias: CIRParams  # estimated bias (original - true ≈ bias)
    bootstrap_std: CIRParams  # bootstrap standard errors
    feller_ratio_original: float
    feller_ratio_corrected: float
    n_bootstrap: int


@dataclass
class ACIConfig:
    """Configuration for Adaptive Conformal Inference."""

    alpha_target: float = 0.10  # target miscoverage rate (1 - 0.90)
    gamma: float = 0.01  # learning rate
    gamma_candidates: Optional[List[float]] = None  # for grid search

    def __post_init__(self) -> None:
        if self.gamma_candidates is None:
            self.gamma_candidates = [0.001, 0.005, 0.01, 0.02, 0.05]


@dataclass
class ACIResult:
    """Result of Adaptive Conformal Inference."""

    adapted_alphas: List[float]  # per-window adapted significance levels
    adapted_coverage: float  # achieved coverage under ACI
    original_coverage: float  # original mean coverage
    gamma_used: float
    coverage_trajectory: List[float]  # running average coverage over time


@dataclass
class NoiseRobustHurstResult:
    """Result of noise-robust Hurst estimation."""

    H_pre_averaged: float  # pre-averaging estimator
    H_pre_averaged_se: float  # standard error
    noise_variance: float  # estimated microstructure noise variance
    signal_to_noise: float  # SNR at highest frequency
    scale_dependent_H: Dict[int, float]  # {scale: H_estimate}


@dataclass
class MFDFAResult:
    """Result of Multifractal Detrended Fluctuation Analysis."""

    q_values: List[float]  # q values used
    h_q: List[float]  # generalized Hurst exponent h(q)
    h_2: float  # h(2) = standard Hurst exponent
    delta_h: float  # spectrum width = h(q_min) - h(q_max)
    is_multifractal: bool  # True if delta_h > threshold
    tau_q: List[float]  # multifractal scaling exponent tau(q) = q*h(q) - 1
    fluctuation_functions: Dict[
        str, Tuple[List[float], List[float]]
    ]  # {q_str: (log_s, log_F_q)}


@dataclass
class PairConfig:
    """Configuration for a candidate crypto pair."""

    symbol_a: str  # e.g., "ARBUSDT"
    symbol_b: str  # e.g., "OPUSDT"
    pair_name: str  # e.g., "ARB_OP"
    interval: str = "5m"


CANDIDATE_PAIRS = [
    PairConfig("ARBUSDT", "OPUSDT", "ARB_OP"),
    PairConfig("AAVEUSDT", "UNIUSDT", "AAVE_UNI"),
    PairConfig("BTCUSDT", "ETHUSDT", "BTC_ETH"),
    PairConfig("ETHUSDT", "BNBUSDT", "ETH_BNB"),
]


@dataclass
class ScreeningConfig:
    """Configuration for pair screening pipeline."""

    rolling_window_days: int = 252  # for rolling ADF
    rolling_step_days: int = 5  # step between rolling windows
    adf_significance: float = 0.05  # rejection threshold
    kss_lags: int = 12  # lags for KSS test
    eg_max_lags: Optional[int] = None  # Engle-Granger max lags (None = auto)
    johansen_det_order: int = 0  # 0 = no trend
    h_estimators: List[str] = field(
        default_factory=lambda: [
            "whittle",
            "log_qv",
            "dfa",
            "rs",
            "variogram",
            "gph",
        ]
    )
    frequencies: List[str] = field(
        default_factory=lambda: ["5min", "15min", "30min", "1h", "4h", "daily"]
    )
    min_history_days: int = 365


@dataclass
class PairScreeningResult:
    """Full screening result for a single pair."""

    pair_name: str
    n_bars_5m: int
    n_days: int
    date_range: Tuple[str, str]
    data_sufficient: bool

    # Hedge ratio
    hedge_ratio_ols: float
    hedge_ratio_kalman_mean: float
    hedge_ratio_kalman_std: float

    # Cointegration tests (full sample)
    eg_t_stat: float
    eg_p_value: float
    eg_reject: bool
    johansen_n_coint: int
    johansen_trace_stats: List[float]
    kss_stat: float
    kss_reject: bool
    po_stat: float  # Phillips-Ouliaris
    po_reject: bool

    # Rolling stationarity
    rolling_adf_frac: float  # fraction rejecting at 5%
    rolling_adf_frac_10pct: float

    # Spread properties
    half_life_days: float
    spread_adf_stat: float
    spread_adf_p: float
    spread_kpss_stat: float

    # Hurst parameter
    H_estimates: Dict[str, float]
    H_ensemble: float

    # Fractional integration
    d_gph: float  # GPH estimate
    H_gph: float  # = d + 0.5

    # Multi-frequency results
    freq_results: Dict[str, Dict]

    # Terasvirta nonlinearity
    terasvirta_type: str  # "LINEAR", "ESTAR", or "LSTAR"
    terasvirta_p: float

    # Verdict
    overall_score: float
    verdict: str  # "STRONG", "MODERATE", "WEAK", "REJECT"
    rejection_reasons: List[str]


@dataclass
class PretrainingConfig:
    """Master config for all pretraining fixes."""

    # Paths
    base_dir: Path = Path(".")
    output_dir: Path = Path("results/pretraining")

    # Problem 1: CIR bias correction
    n_bootstrap: int = 500
    bootstrap_seed: int = 42
    aci_gamma: float = 0.01
    aci_gamma_candidates: List[float] = field(
        default_factory=lambda: [0.001, 0.005, 0.01, 0.02, 0.05]
    )

    # Problem 2: Roughness diagnostics
    mfdfa_q_range: Tuple[float, float] = (-5.0, 5.0)
    mfdfa_n_q: int = 41
    mfdfa_poly_order: int = 2
    noise_block_sizes: List[int] = field(
        default_factory=lambda: [5, 10, 20, 50, 100, 200]
    )
    multifractal_threshold: float = 0.10  # delta_h threshold

    # Problem 3: Crypto screening
    candidate_pairs: List[Dict[str, str]] = field(
        default_factory=lambda: [
            {"symbol_a": "ARBUSDT", "symbol_b": "OPUSDT", "pair_name": "ARB_OP"},
            {
                "symbol_a": "AAVEUSDT",
                "symbol_b": "UNIUSDT",
                "pair_name": "AAVE_UNI",
            },
            {"symbol_a": "BTCUSDT", "symbol_b": "ETHUSDT", "pair_name": "BTC_ETH"},
            {"symbol_a": "ETHUSDT", "symbol_b": "BNBUSDT", "pair_name": "ETH_BNB"},
        ]
    )
    screening_rolling_window_days: int = 252
    screening_min_history_days: int = 365
    screening_frequencies: List[str] = field(
        default_factory=lambda: ["5min", "15min", "1h", "4h", "daily"]
    )


# ---------------------------------------------------------------------------
# Q-Max derivation (asset-agnostic position limit from IS data)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QMaxConfig:
    """Configuration for data-driven Q-max position limit derivation.

    The Q-max limit ensures that the 99% daily VaR at max position
    stays within a risk budget.  The budget is calibrated from a
    reference asset (petroleum, where Q_max=3.0 is known) and then
    applied consistently to any asset.

    Formula:
        max_loss_per_dollar = Q_max_ref * sigma_daily_ref * k_sigma
        q_max_asset = max_loss_per_dollar / (sigma_daily_asset * k_sigma)
    """

    is_cutoff: str                          # IS end date, e.g. "2018-01-01"
    bar_file: str                           # path to bar CSV
    cal_path: str                           # path to calibrations.json
    close_a_col: str                        # asset A close column
    close_b_col: str                        # asset B close column
    time_col: str                           # timestamp column
    tz: str = "America/Chicago"             # timezone for date derivation
    confidence: float = 0.99                # VaR confidence level
    reference_q_max: float = 3.0            # petroleum's known Q_max
    reference_sigma_daily: Optional[float] = None  # if None, compute from bar_file
    output_dir: str = "results"             # where to save qmax_result.json


@dataclass
class QMaxResult:
    """Result of Q-max derivation."""

    q_max: float                # final Q_max (rounded down to nearest 0.5)
    q_max_raw: float            # exact value before rounding
    sigma_daily: float          # IS daily spread volatility
    max_loss_per_dollar: float  # implied risk tolerance (calibrated from reference)
    k_sigma: float              # VaR quantile used
    n_days_is: int              # number of IS trading days
    reference_q_max: float      # the reference Q_max used for calibration
    reference_sigma_daily: float  # the reference sigma_daily used
