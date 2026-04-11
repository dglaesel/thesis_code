"""Statistical aggregation for episodic and carry-forward evaluation.

These helpers turn per-episode rollout rows into summary metrics:
  - per-strategy distribution stats (mean, median, std, min, max)
  - win rates and paired comparisons against each baseline
  - Wilcoxon signed-rank p-values (paired, non-parametric)
  - bootstrap 95% CI on mean per-episode delta
  - Lo-corrected Sharpe on per-episode returns
  - cumulative trajectory stats for carry-forward (max drawdown, Calmar, etc.)

The summary dicts are JSON-serialisable (all numpy scalars cast to python
floats/ints) so they can be dumped straight to disk.
"""

from __future__ import annotations

import numpy as np

from scripts.training.metrics import lo_corrected_sharpe


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _as_float_list(x) -> list[float]:
    return [float(v) for v in x]


def _dist_stats(x: np.ndarray) -> dict:
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "q05": float(np.quantile(x, 0.05)),
        "q25": float(np.quantile(x, 0.25)),
        "q75": float(np.quantile(x, 0.75)),
        "q95": float(np.quantile(x, 0.95)),
    }


def _wilcoxon_signed_rank(diffs: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test on the diff vector.

    Returns a dict with statistic, pvalue (two-sided), and the direction.
    Uses scipy.stats.wilcoxon if available; falls back to a manual
    exact-test computation otherwise.
    """
    if len(diffs) < 5:
        return {"statistic": None, "pvalue": None, "n": int(len(diffs)),
                "reason": "too few samples (need >= 5)"}
    try:
        from scipy.stats import wilcoxon
        result = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        return {
            "statistic": float(result.statistic),
            "pvalue": float(result.pvalue),
            "n": int(len(diffs)),
        }
    except Exception as e:
        return {"statistic": None, "pvalue": None, "n": int(len(diffs)),
                "reason": f"scipy unavailable: {e}"}


def _bootstrap_mean_ci(
    x: np.ndarray, n_bootstrap: int = 10000, alpha: float = 0.05, seed: int = 0
) -> dict:
    """Percentile bootstrap confidence interval on the mean."""
    if len(x) < 2:
        return {"mean": float(np.mean(x)) if len(x) else 0.0, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = x[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return {"mean": float(np.mean(x)), "lo": lo, "hi": hi, "n_bootstrap": n_bootstrap}


def _binomial_test(k_wins: int, n: int) -> dict:
    """Two-sided binomial test against p=0.5."""
    if n == 0:
        return {"k_wins": 0, "n": 0, "pvalue": None, "win_rate": 0.0}
    try:
        from scipy.stats import binomtest
        result = binomtest(k_wins, n, p=0.5, alternative="two-sided")
        return {
            "k_wins": int(k_wins), "n": int(n),
            "win_rate": float(k_wins / n),
            "pvalue": float(result.pvalue),
        }
    except Exception:
        # Manual fallback: normal approximation
        from math import erf, sqrt
        p_hat = k_wins / n
        se = sqrt(0.5 * 0.5 / n)
        z = (p_hat - 0.5) / se
        pval = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
        return {
            "k_wins": int(k_wins), "n": int(n),
            "win_rate": float(p_hat),
            "pvalue": float(pval), "method": "normal_approx",
        }


def _max_drawdown(cumulative: np.ndarray) -> dict:
    """Max drawdown of a cumulative trajectory."""
    if len(cumulative) == 0:
        return {"max_dd": 0.0, "max_dd_frac": 0.0}
    peak = np.maximum.accumulate(cumulative)
    dd = peak - cumulative
    max_dd = float(np.max(dd))
    # Fractional DD only meaningful if peak > 0
    peak_at_max = float(peak[int(np.argmax(dd))])
    frac = max_dd / peak_at_max if peak_at_max > 1e-9 else 0.0
    return {"max_dd": max_dd, "max_dd_frac": float(frac)}


# ---------------------------------------------------------------------------
# Episodic summary
# ---------------------------------------------------------------------------

def compute_episodic_summary(rows: list[dict], strategy_names: list[str]) -> dict:
    """Aggregate per-episode rows into summary statistics.

    For each strategy:
      - distribution stats on W_T, J
      - win rate (W_T > 0) and mean/median PnL

    For each pair (policy, baseline):
      - paired diff distribution, Wilcoxon p-value, bootstrap mean CI,
        binomial test for #episodes where policy > baseline
    """
    n = len(rows)
    summary: dict = {"results": rows, "aggregate": {}}
    if n == 0:
        return summary

    per_strategy = {}
    arrays_W = {}
    arrays_J = {}
    for name in strategy_names:
        W = np.array([r.get(f"{name}_W_T", np.nan) for r in rows], dtype=float)
        J = np.array([r.get(f"{name}_J", np.nan) for r in rows], dtype=float)
        W = W[~np.isnan(W)]
        J = J[~np.isnan(J)]
        arrays_W[name] = W
        arrays_J[name] = J

        per_strategy[name] = {
            "W_stats": _dist_stats(W),
            "J_stats": _dist_stats(J),
            "n_profitable": int(np.sum(W > 0)),
            "win_rate_vs_zero": _binomial_test(int(np.sum(W > 0)), len(W)),
            "lo_sharpe_W": float(lo_corrected_sharpe(W)) if len(W) >= 6 else None,
            "lo_sharpe_J": float(lo_corrected_sharpe(J)) if len(J) >= 6 else None,
            "mean_trades_per_episode": float(np.mean([r.get(f"{name}_trades", 0) for r in rows])),
        }

    summary["aggregate"]["per_strategy"] = per_strategy

    # Pairwise comparisons: policy vs each baseline
    pairwise = {}
    policy_candidates = [s for s in strategy_names if s not in ("no_trade", "ou_linear", "zscore", "buy_hold")]
    baseline_names = [s for s in strategy_names if s in ("no_trade", "ou_linear", "zscore", "buy_hold")]
    for p_name in policy_candidates:
        W_p = np.array([r.get(f"{p_name}_W_T", np.nan) for r in rows], dtype=float)
        for b_name in baseline_names:
            W_b = np.array([r.get(f"{b_name}_W_T", np.nan) for r in rows], dtype=float)
            mask = ~(np.isnan(W_p) | np.isnan(W_b))
            diffs = W_p[mask] - W_b[mask]
            k_wins = int(np.sum(diffs > 0))
            pairwise[f"{p_name}_vs_{b_name}"] = {
                "n_pairs": int(len(diffs)),
                "mean_diff": float(np.mean(diffs)) if len(diffs) else 0.0,
                "median_diff": float(np.median(diffs)) if len(diffs) else 0.0,
                "n_policy_wins": k_wins,
                "binomial_test": _binomial_test(k_wins, len(diffs)),
                "wilcoxon": _wilcoxon_signed_rank(diffs),
                "bootstrap_ci_mean_diff": _bootstrap_mean_ci(diffs),
            }
    summary["aggregate"]["pairwise"] = pairwise

    return summary


# ---------------------------------------------------------------------------
# Carry-forward summary
# ---------------------------------------------------------------------------

def compute_carryforward_summary(rows: list[dict], strategy_names: list[str]) -> dict:
    """Aggregate carry-forward rows.

    For each strategy:
      - final cumulative W_T, Q_T, J_final (alpha applied ONCE at the end)
      - per-episode W delta stats (useful even in carry-forward mode)
      - max drawdown on the cumulative W trajectory
      - Lo-corrected Sharpe on per-episode W deltas
      - number of episodes with positive W delta
    """
    n = len(rows)
    summary: dict = {"results": rows, "aggregate": {}}
    if n == 0:
        return summary

    per_strategy = {}
    per_ep_arrays: dict[str, np.ndarray] = {}

    for name in strategy_names:
        traj = np.array([r.get(f"{name}_W_cumulative", np.nan) for r in rows], dtype=float)
        ep_W = np.array([r.get(f"{name}_W_episode", np.nan) for r in rows], dtype=float)
        traj = traj[~np.isnan(traj)]
        ep_W = ep_W[~np.isnan(ep_W)]
        per_ep_arrays[name] = ep_W

        final_row = rows[-1]
        final_W = float(traj[-1]) if len(traj) else 0.0
        final_Q = float(final_row.get(f"{name}_Q_T", 0.0))
        final_J = float(final_row.get(f"{name}_J_final", 0.0))
        penalty_terminal_final = float(final_row.get(f"{name}_penalty_terminal_final", 0.0))
        penalty_running_total = float(final_row.get(f"{name}_penalty_running_total", 0.0))

        per_strategy[name] = {
            "W_final": final_W,
            "Q_final": final_Q,
            "J_final": final_J,
            "penalty_terminal_final": penalty_terminal_final,
            "penalty_running_total": penalty_running_total,
            "episode_W_delta_stats": _dist_stats(ep_W),
            "n_episodes_profitable": int(np.sum(ep_W > 0)),
            "fraction_profitable": float(np.mean(ep_W > 0)) if len(ep_W) else 0.0,
            "lo_sharpe_ep_W": float(lo_corrected_sharpe(ep_W)) if len(ep_W) >= 6 else None,
            "max_drawdown": _max_drawdown(traj),
            "total_trades": int(np.sum([r.get(f"{name}_trades", 0) for r in rows])),
        }

    summary["aggregate"]["per_strategy"] = per_strategy

    # Pairwise per-episode W delta comparisons (same as episodic but on ep_W)
    pairwise = {}
    policy_candidates = [s for s in strategy_names if s not in ("no_trade", "ou_linear", "zscore", "buy_hold")]
    baseline_names = [s for s in strategy_names if s in ("no_trade", "ou_linear", "zscore", "buy_hold")]
    for p_name in policy_candidates:
        ep_p = per_ep_arrays.get(p_name, np.array([]))
        for b_name in baseline_names:
            ep_b = per_ep_arrays.get(b_name, np.array([]))
            if len(ep_p) == 0 or len(ep_b) == 0:
                continue
            nmin = min(len(ep_p), len(ep_b))
            diffs = ep_p[:nmin] - ep_b[:nmin]
            k_wins = int(np.sum(diffs > 0))
            pairwise[f"{p_name}_vs_{b_name}"] = {
                "n_pairs": int(len(diffs)),
                "mean_diff": float(np.mean(diffs)),
                "median_diff": float(np.median(diffs)),
                "n_policy_wins": k_wins,
                "binomial_test": _binomial_test(k_wins, len(diffs)),
                "wilcoxon": _wilcoxon_signed_rank(diffs),
                "bootstrap_ci_mean_diff": _bootstrap_mean_ci(diffs),
            }
    summary["aggregate"]["pairwise"] = pairwise

    return summary
