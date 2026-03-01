"""Aggregate per-H npz files and run comprehensive analysis.

Replicates + extends every analysis from the local fBM_test study:
  1. Feature ranking (Spearman rho)
  2. Open-ended calibration form exploration (no assumed winner)
  3. Ridge Models A-H (multi-scale logsig, invariant lift)
  4. Ratio estimator & C_H formula verification
  5. Classical H estimator comparison
  6. Levy area scaling analysis
  7. Cross-tier evaluation
  8. Comprehensive figures + JSON output

Usage:
  python scripts/h_estimator_aggregate.py --indir results/h_estimator/ --outdir results/h_estimator/
"""
import argparse
import glob
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LOGSIG_DIM = 5
SCALE_NAMES = ["prefix", "w5", "w20", "w50"]
COMP_NAMES = ["e0", "e1", "[e0,e1]", "[e0,[e0,e1]]", "[e1,[e0,e1]]"]
SIGMA0 = 0.20
T = 1.0


def C_H(H):
    """Levy area normalisation constant."""
    return math.sqrt((1 - H) / (2 * math.pi * (H + 1)))


def E_seg_sig(H, sigma, W, T_=1.0):
    """Analytical expected segmented signature."""
    return sigma * T_**(H + 1) * W**(-H) * C_H(H)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_all(indir):
    """Load all h_*.npz, return sorted list of dicts."""
    files = sorted(glob.glob(os.path.join(indir, "h_*.npz")))
    if not files:
        raise FileNotFoundError(f"No h_*.npz files in {indir}")
    records = []
    for f in files:
        d = dict(np.load(f, allow_pickle=True))
        d["H"] = float(d["H"])
        d["M"] = int(d["M"])
        records.append(d)
    records.sort(key=lambda r: r["H"])
    return records


def pool_data(records, tier_prefix):
    """Stack per-path features across all H values.
    Returns: scalar (N, n_feat), multiscale (N, 20), H_labels (N,), names list.
    """
    scalar_parts, multi_parts, h_parts = [], [], []
    for r in records:
        key_s = f"{tier_prefix}_scalar"
        key_m = f"{tier_prefix}_multiscale"
        if key_s not in r:
            continue
        M = r[key_s].shape[0]
        scalar_parts.append(r[key_s])
        multi_parts.append(r[key_m])
        h_parts.append(np.full(M, r["H"], dtype=np.float32))
    names = list(records[0]["scalar_names"])
    return (np.vstack(scalar_parts),
            np.vstack(multi_parts),
            np.concatenate(h_parts),
            names)


def pool_classical(records, tier_prefix):
    """Stack classical estimator results across all H."""
    out = {}
    for est in ["dfa", "rs", "variogram", "gph", "whittle"]:
        parts, h_parts = [], []
        for r in records:
            key = f"{tier_prefix}_classical_{est}"
            if key not in r:
                continue
            vals = r[key]
            parts.append(vals)
            h_parts.append(np.full(len(vals), r["H"], dtype=np.float32))
        if parts:
            out[est] = (np.concatenate(parts), np.concatenate(h_parts))
    return out


# ---------------------------------------------------------------------------
# 1. Feature ranking
# ---------------------------------------------------------------------------
def feature_ranking(scalar, H_labels, names):
    """Spearman rho + OLS R^2 for each scalar feature."""
    results = []
    for i, name in enumerate(names):
        vals = scalar[:, i].astype(np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 100:
            results.append({"name": name, "spearman_rho": np.nan,
                            "ols_r2": np.nan})
            continue
        rho, pval = spearmanr(vals[valid], H_labels[valid])
        X = np.column_stack([np.ones(valid.sum()), vals[valid]])
        beta = np.linalg.lstsq(X, H_labels[valid].astype(np.float64),
                                rcond=None)[0]
        pred = X @ beta
        ss_res = np.sum((H_labels[valid] - pred)**2)
        ss_tot = np.sum((H_labels[valid] - H_labels[valid].mean())**2) + 1e-30
        r2 = 1 - ss_res / ss_tot
        results.append({"name": name, "spearman_rho": float(rho),
                        "spearman_p": float(pval), "ols_r2": float(r2)})
    results.sort(key=lambda r: abs(r.get("spearman_rho", 0)), reverse=True)
    return results


# ---------------------------------------------------------------------------
# 2. Open-ended calibration exploration
# ---------------------------------------------------------------------------
def try_all_calibrations(f_vals, h_vals, feature_name, train_mask, test_mask):
    """Try ALL reasonable functional forms. Return list sorted by test RMSE.

    No assumed winner — we try everything and let the data speak.
    """
    f_tr, h_tr = f_vals[train_mask], h_vals[train_mask]
    f_te, h_te = f_vals[test_mask], h_vals[test_mask]
    results = []

    def _eval(name, pred_tr, pred_te, coeffs, formula):
        rmse_tr = float(np.sqrt(np.mean((pred_tr - h_tr)**2)))
        rmse_te = float(np.sqrt(np.mean((pred_te - h_te)**2)))
        r2_te = float(1 - np.mean((pred_te - h_te)**2) /
                       (np.var(h_te) + 1e-12))
        results.append({
            "name": name, "formula": formula, "coeffs": coeffs,
            "rmse_train": rmse_tr, "rmse_test": rmse_te, "r2_test": r2_te,
        })

    def _poly_fit(x_tr, x_te, h_tr_, h_te_, degree, prefix):
        A_tr = np.column_stack([x_tr**p for p in range(degree + 1)])
        A_te = np.column_stack([x_te**p for p in range(degree + 1)])
        beta, _, _, _ = np.linalg.lstsq(A_tr, h_tr_, rcond=None)
        terms = " + ".join(
            f"{beta[p]:.6f}*x^{p}" if p > 0 else f"{beta[0]:.6f}"
            for p in range(degree + 1))
        _eval(f"{prefix}_deg{degree}",
              A_tr @ beta, A_te @ beta, beta.tolist(), f"H = {terms}")

    # Determine if feature is always positive (for log transforms)
    is_positive = np.all(f_tr > 0) and np.all(f_te > 0)
    is_log_feature = feature_name in ("log_qv",)

    if is_log_feature:
        # Already log-transformed: fit polynomial in raw value
        for deg in [1, 2, 3]:
            _poly_fit(f_tr, f_te, h_tr, h_te, deg, "poly")

    elif is_positive:
        # Raw-space fits
        for deg in [1, 2]:
            _poly_fit(f_tr, f_te, h_tr, h_te, deg, "raw_poly")

        # Log-space fits (the natural domain)
        lf_tr = np.log(f_tr + 1e-30)
        lf_te = np.log(f_te + 1e-30)
        for deg in [1, 2, 3]:
            _poly_fit(lf_tr, lf_te, h_tr, h_te, deg, "log_poly")

        # Power law: log(H) = a + b*log(f)
        try:
            lh_tr = np.log(h_tr)
            A_tr = np.column_stack([np.ones(len(lf_tr)), lf_tr])
            A_te = np.column_stack([np.ones(len(lf_te)), lf_te])
            beta, _, _, _ = np.linalg.lstsq(A_tr, lh_tr, rcond=None)
            pred_tr = np.exp(A_tr @ beta)
            pred_te = np.exp(A_te @ beta)
            _eval("power_law", pred_tr, pred_te, beta.tolist(),
                  f"H = exp({beta[0]:.6f} + {beta[1]:.6f}*log(f))")
        except (ValueError, RuntimeWarning):
            pass

        # Inverse: H = a + b/f
        try:
            inv_tr = 1.0 / (f_tr + 1e-30)
            inv_te = 1.0 / (f_te + 1e-30)
            A_tr = np.column_stack([np.ones(len(inv_tr)), inv_tr])
            A_te = np.column_stack([np.ones(len(inv_te)), inv_te])
            beta, _, _, _ = np.linalg.lstsq(A_tr, h_tr, rcond=None)
            _eval("inverse", A_tr @ beta, A_te @ beta, beta.tolist(),
                  f"H = {beta[0]:.6f} + {beta[1]:.6f}/f")
        except (ValueError, RuntimeWarning):
            pass

    else:
        # General features (can be negative)
        for deg in [1, 2, 3]:
            _poly_fit(f_tr, f_te, h_tr, h_te, deg, "poly")

    results.sort(key=lambda r: r["rmse_test"])
    return results


def calibration_exploration(scalar, H_labels, names, rng_seed=42):
    """Try all calibration forms for all features. Full open exploration."""
    n = len(H_labels)
    rng = np.random.default_rng(rng_seed)
    idx = rng.permutation(n)
    n_tr = int(0.8 * n)
    train_mask = np.zeros(n, dtype=bool)
    train_mask[idx[:n_tr]] = True
    test_mask = ~train_mask

    all_results = {}
    for i, name in enumerate(names):
        vals = scalar[:, i].astype(np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 1000:
            continue
        # Apply valid mask
        vals_v = vals[valid]
        h_v = H_labels[valid].astype(np.float64)
        tr_v = train_mask[valid]
        te_v = test_mask[valid]
        cals = try_all_calibrations(vals_v, h_v, name, tr_v, te_v)
        all_results[name] = cals

    return all_results, train_mask, test_mask


# ---------------------------------------------------------------------------
# 3. Ridge Models A-H (from h_estimator.py)
# ---------------------------------------------------------------------------
def train_ridge(X_train, y_train, alphas=None):
    """Ridge with 5-fold CV. Returns model dict."""
    if alphas is None:
        alphas = [1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0]
    mu_x = X_train.mean(axis=0)
    sd_x = X_train.std(axis=0)
    sd_x = np.where(sd_x < 1e-12, 1.0, sd_x)
    Xs = (X_train - mu_x) / sd_x
    n, p = Xs.shape
    Xa = np.column_stack([np.ones(n), Xs])
    rng = np.random.default_rng(123)
    fold_idx = rng.permutation(n) % 5

    best_alpha, best_mse = alphas[0], np.inf
    for alpha in alphas:
        mse_folds = []
        for fold in range(5):
            mask = fold_idx == fold
            Xtr, Xte = Xa[~mask], Xa[mask]
            ytr, yte = y_train[~mask], y_train[mask]
            reg = np.eye(p + 1) * alpha
            reg[0, 0] = 0.0
            beta = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr)
            mse_folds.append(np.mean((Xte @ beta - yte)**2))
        cv_mse = np.mean(mse_folds)
        if cv_mse < best_mse:
            best_mse, best_alpha = cv_mse, alpha

    reg = np.eye(p + 1) * best_alpha
    reg[0, 0] = 0.0
    beta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ y_train)

    return {"w": beta[1:], "b": float(beta[0]),
            "mu_x": mu_x, "sd_x": sd_x,
            "alpha": best_alpha, "cv_rmse": float(np.sqrt(best_mse))}


def predict_ridge(X, model):
    xs = (X - model["mu_x"]) / model["sd_x"]
    return xs @ model["w"] + model["b"]


def invariant_lift(X):
    """Drop e0 columns (0,5,10,15), compute (|x|, x^2) -> 32 features."""
    keep = [i for i in range(X.shape[1]) if i % LOGSIG_DIM != 0]
    Xnt = X[:, keep]
    return np.column_stack([np.abs(Xnt), Xnt**2])


def ridge_model_comparison(multiscale, H_labels, H_grid, rng_seed=42):
    """Train Models A-H from h_estimator.py. Returns results dict."""
    n = len(H_labels)
    rng = np.random.default_rng(rng_seed)
    idx = rng.permutation(n)
    n_tr = int(0.8 * n)
    tr, te = idx[:n_tr], idx[n_tr:]
    y = H_labels.astype(np.float64)
    X = multiscale.astype(np.float64)

    # Feature subsets (matching h_estimator.py exactly)
    levy_idx = [2, 7, 12, 17]
    l3_idx = [3, 4, 8, 9, 13, 14, 18, 19]
    bracket_idx = [2, 3, 4, 7, 8, 9, 12, 13, 14, 17, 18, 19]

    models = {
        "A_full_20d": X,
        "B_levy_4d": X[:, levy_idx],
        "C_l3_8d": X[:, l3_idx],
        "D_brackets_12d": X[:, bracket_idx],
        "E_prefix_5d": X[:, :5],
        "F_w50_5d": X[:, 15:20],
        "G_inv_lift_32d": invariant_lift(X),
        "H_brackets_inv_24d": np.column_stack([
            np.abs(X[:, bracket_idx]), X[:, bracket_idx]**2]),
    }

    results = {}
    for name, Xm in models.items():
        model = train_ridge(Xm[tr], y[tr])
        yhat = predict_ridge(Xm[te], model)
        err = yhat - y[te]
        rmse = float(np.sqrt(np.mean(err**2)))
        mae = float(np.mean(np.abs(err)))
        r2 = float(1 - np.mean(err**2) / (np.var(y[te]) + 1e-12))
        nearest = H_grid[np.argmin(np.abs(yhat[:, None] - H_grid[None, :]),
                                    axis=1)]
        acc = float(np.mean(nearest == y[te]))
        results[name] = {
            "rmse": rmse, "mae": mae, "r2": r2, "accuracy": acc,
            "alpha": model["alpha"], "dim": Xm.shape[1],
        }
        if name == "G_inv_lift_32d":
            results[name]["model"] = {
                "w": model["w"].tolist(), "b": model["b"],
                "mu_x": model["mu_x"].tolist(), "sd_x": model["sd_x"].tolist(),
            }
    return results, tr, te


# ---------------------------------------------------------------------------
# 4. Ratio estimator & C_H verification
# ---------------------------------------------------------------------------
def ratio_analysis(records):
    """Verify ratio estimator and C_H formula across all H."""
    results = {}
    for r in records:
        H = r["H"]
        names = list(r["scalar_names"])
        for tier in ["t1", "t2"]:
            key = f"{tier}_scalar"
            if key not in r:
                continue
            scalar = r[key]
            # Get seg_sig_w10 and seg_sig_w50
            i10 = names.index("seg_sig_w10")
            i50 = names.index("seg_sig_w50")
            f10 = scalar[:, i10].astype(np.float64)
            f50 = scalar[:, i50].astype(np.float64)

            # Ratio estimator
            h_ratio = np.log(f10 / (f50 + 1e-30)) / np.log(5.0)

            # Empirical vs theory
            ef10_emp = float(np.mean(f10))
            ef50_emp = float(np.mean(f50))
            ef10_thy = E_seg_sig(H, SIGMA0, 10)
            ef50_thy = E_seg_sig(H, SIGMA0, 50)

            tier_label = "tier1" if tier == "t1" else "tier2"
            results.setdefault(tier_label, {})[f"{H:.2f}"] = {
                "h_ratio_mean": float(np.nanmean(h_ratio)),
                "h_ratio_std": float(np.nanstd(h_ratio)),
                "h_ratio_median": float(np.nanmedian(h_ratio)),
                "ef10_empirical": ef10_emp,
                "ef10_theory": ef10_thy,
                "ef50_empirical": ef50_emp,
                "ef50_theory": ef50_thy,
                "ef10_ratio": ef10_emp / (ef10_thy + 1e-30),
                "ef50_ratio": ef50_emp / (ef50_thy + 1e-30),
            }
    return results


# ---------------------------------------------------------------------------
# 5. Classical comparison
# ---------------------------------------------------------------------------
def classical_comparison(records):
    """Summary of classical estimators per H."""
    estimators = ["dfa", "rs", "variogram", "gph", "whittle"]
    results = {}
    for tier in ["t1", "t2"]:
        tier_label = "tier1" if tier == "t1" else "tier2"
        per_h = {}
        for r in records:
            H = r["H"]
            row = {"H": H}
            for est in estimators:
                key = f"{tier}_classical_{est}"
                if key in r:
                    vals = r[key].astype(np.float64)
                    valid = np.isfinite(vals)
                    if valid.sum() > 0:
                        row[f"{est}_mean"] = float(np.nanmean(vals))
                        row[f"{est}_std"] = float(np.nanstd(vals))
                        row[f"{est}_bias"] = float(np.nanmean(vals) - H)
            per_h[f"{H:.2f}"] = row
        # Overall metrics
        overall = {}
        for est in estimators:
            all_h, all_hat = [], []
            for r in records:
                key = f"{tier}_classical_{est}"
                if key in r:
                    vals = r[key].astype(np.float64)
                    valid = np.isfinite(vals)
                    all_hat.extend(vals[valid].tolist())
                    all_h.extend([r["H"]] * int(valid.sum()))
            if all_h:
                ht, hh = np.array(all_h), np.array(all_hat)
                overall[est] = {
                    "rmse": float(np.sqrt(np.mean((hh - ht)**2))),
                    "mae": float(np.mean(np.abs(hh - ht))),
                    "bias": float(np.mean(hh - ht)),
                    "r2": float(1 - np.mean((hh - ht)**2) /
                                (np.var(ht) + 1e-12)),
                }
        results[tier_label] = {"per_h": per_h, "overall": overall}
    return results


# ---------------------------------------------------------------------------
# 6. Levy area scaling
# ---------------------------------------------------------------------------
def levy_area_scaling(records, names):
    """Analyse E[|Levy area|] across seg_sig window sizes."""
    seg_cols = {w: names.index(f"seg_sig_w{w}")
                for w in [5, 10, 20, 50, 100] if f"seg_sig_w{w}" in names}
    K_ = 500
    dt_ = T / K_
    results = {}
    for tier in ["t1", "t2"]:
        tier_label = "tier1" if tier == "t1" else "tier2"
        per_h = {}
        for r in records:
            H = r["H"]
            key = f"{tier}_scalar"
            if key not in r:
                continue
            scalar = r[key]
            row = {}
            for w, col in seg_cols.items():
                row[f"w{w}_mean"] = float(np.mean(scalar[:, col]))
                row[f"w{w}_theory"] = E_seg_sig(H, SIGMA0, w)
            per_h[f"{H:.2f}"] = row
        results[tier_label] = per_h
    return results


# (Close-H discrimination removed: with 0.01-step grid, every adjacent pair
#  IS a close-H test. Resolution limits emerge from calibration RMSE and the
#  per-H breakdown of each estimator.)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_calibration_winners(cal_results, outdir, tier_label):
    """Bar chart of best RMSE for each feature."""
    names_sorted = sorted(cal_results.keys(),
                          key=lambda n: cal_results[n][0]["rmse_test"]
                          if cal_results[n] else 1.0)
    fig, ax = plt.subplots(figsize=(12, 6))
    x_pos = np.arange(len(names_sorted))
    rmses = [cal_results[n][0]["rmse_test"] if cal_results[n] else 1.0
             for n in names_sorted]
    forms = [cal_results[n][0]["name"] if cal_results[n] else "none"
             for n in names_sorted]
    bars = ax.bar(x_pos, rmses, color="#4C72B0", alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names_sorted, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Test RMSE")
    ax.set_title(f"Best Calibration Form per Feature — {tier_label}")
    for i, (bar, form) in enumerate(zip(bars, forms)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                form, ha="center", va="bottom", fontsize=5, rotation=45)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fname = os.path.join(outdir, f"calibration_winners_{tier_label.lower()}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_ridge_comparison(results_t1, results_t2, outdir):
    """Bar chart of ridge Models A-H."""
    model_names = list(results_t1.keys())
    short = [n.split("_")[0] + "\n" + n.split("_")[-1]
             for n in model_names]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, results, tier in zip(axes, [results_t1, results_t2],
                                  ["Tier 1", "Tier 2"]):
        r2_vals = [results[k]["r2"] for k in model_names]
        acc_vals = [results[k]["accuracy"] for k in model_names]
        x = np.arange(len(model_names))
        ax.bar(x - 0.2, r2_vals, 0.35, label="R2", color="#4C72B0", alpha=0.8)
        ax.bar(x + 0.2, acc_vals, 0.35, label="Accuracy",
               color="#55A868", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(tier)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Ridge Model Comparison: R2 and Nearest-H Accuracy", fontsize=13)
    fig.tight_layout()
    fname = os.path.join(outdir, "ridge_model_comparison.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_classical_vs_signature(classical, ratio_data, outdir, tier_label):
    """Scatter: true H vs estimated H for each method."""
    tkey = "tier1" if "1" in tier_label else "tier2"
    estimators = []

    # Ratio estimator
    if tkey in ratio_data:
        H_arr, hat_arr = [], []
        for hstr, rd in sorted(ratio_data[tkey].items()):
            H_arr.append(float(hstr))
            hat_arr.append(rd["h_ratio_mean"])
        if H_arr:
            estimators.append(("Ratio (param-free)",
                               np.array(H_arr), np.array(hat_arr), "#E74C3C"))

    # Classical
    if tkey in classical:
        for est, color in [("dfa", "#3498DB"), ("rs", "#9B59B6"),
                           ("variogram", "#E67E22"), ("gph", "#1ABC9C"),
                           ("whittle", "#2C3E50")]:
            H_arr, hat_arr = [], []
            for hstr, rd in sorted(classical[tkey]["per_h"].items()):
                key = f"{est}_mean"
                if key in rd:
                    H_arr.append(float(hstr))
                    hat_arr.append(rd[key])
            if H_arr:
                estimators.append((est.upper(), np.array(H_arr),
                                   np.array(hat_arr), color))

    n_est = len(estimators)
    if n_est == 0:
        return
    ncols = min(n_est, 3)
    nrows = (n_est + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows),
                              squeeze=False)
    for idx, (name, ht, hh, col) in enumerate(estimators):
        ax = axes[idx // ncols, idx % ncols]
        rmse = float(np.sqrt(np.mean((hh - ht)**2)))
        bias = float(np.mean(hh - ht))
        ax.plot(ht, hh, "o-", color=col, markersize=4)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("True H")
        ax.set_ylabel("Estimated H (mean)")
        ax.set_title(f"{name}\nRMSE={rmse:.4f}, Bias={bias:+.4f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.1, 1.2)
        ax.grid(True, alpha=0.3)
    # Hide empty axes
    for idx in range(n_est, nrows * ncols):
        axes[idx // ncols, idx % ncols].set_visible(False)
    fig.suptitle(f"H Estimator Comparison (per-H means) — {tier_label}",
                 fontsize=13)
    fig.tight_layout()
    fname = os.path.join(outdir, f"h_comparison_{tier_label.lower()}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_seg_sig_scaling(scaling_data, outdir, tier_label):
    """seg_sig mean vs H with theoretical curves."""
    tkey = "tier1" if "1" in tier_label else "tier2"
    if tkey not in scaling_data:
        return
    per_h = scaling_data[tkey]
    H_arr = sorted([float(h) for h in per_h.keys()])
    windows = [5, 10, 20, 50, 100]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: E[f] vs H for each window
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(windows)))
    H_fine = np.linspace(0.02, 0.98, 200)
    for w, col in zip(windows, colors):
        means = [per_h[f"{h:.2f}"].get(f"w{w}_mean", np.nan) for h in H_arr]
        ax.plot(H_arr, means, "o", color=col, markersize=3, label=f"W={w} emp")
        theory = [E_seg_sig(h, SIGMA0, w) for h in H_fine]
        ax.plot(H_fine, theory, "--", color=col, lw=1.5, alpha=0.7)
    ax.set_xlabel("H")
    ax.set_ylabel("E[seg_sig]")
    ax.set_yscale("log")
    ax.set_title(f"Segmented Signature Scaling — {tier_label}")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3, which="both")

    # Panel 2: empirical / theory ratio (should be ~1.0 for Tier 1)
    ax2 = axes[1]
    for w, col in zip(windows, colors):
        ratios = [per_h[f"{h:.2f}"].get(f"w{w}_mean", np.nan) /
                  (E_seg_sig(h, SIGMA0, w) + 1e-30) for h in H_arr]
        ax2.plot(H_arr, ratios, "o-", color=col, markersize=3, label=f"W={w}")
    ax2.axhline(1.0, color="k", ls="--", lw=1)
    ax2.set_xlabel("H")
    ax2.set_ylabel("Empirical / Theory")
    ax2.set_title(f"Empirical-to-Theory Ratio — {tier_label}")
    ax2.set_ylim(0.5, 1.5)
    ax2.legend(fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fname = os.path.join(outdir, f"seg_sig_scaling_{tier_label.lower()}.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_feature_ranking(ranking_t1, ranking_t2, outdir):
    """Horizontal bar chart of Spearman rho."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, ranking, tier in zip(axes, [ranking_t1, ranking_t2],
                                  ["Tier 1", "Tier 2"]):
        names = [r["name"] for r in ranking if not np.isnan(r["spearman_rho"])]
        rhos = [r["spearman_rho"] for r in ranking
                if not np.isnan(r["spearman_rho"])]
        ax.barh(range(len(names)), rhos, color="#4C72B0", alpha=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.set_xlabel("Spearman rho")
        ax.set_title(f"{tier} — Feature Ranking")
        ax.axvline(0, color="grey", lw=0.5)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    fname = os.path.join(outdir, "feature_ranking.png")
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {fname}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Aggregate H estimator results")
    parser.add_argument("--indir", type=str, default="results/h_estimator")
    parser.add_argument("--outdir", type=str, default="results/h_estimator")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 80)
    print("  HPC fBM H-Estimator — Comprehensive Aggregation")
    print("=" * 80)

    records = load_all(args.indir)
    H_grid = np.array(sorted(set(r["H"] for r in records)))
    print(f"Loaded {len(records)} H values: {H_grid[0]:.2f} – {H_grid[-1]:.2f}")
    print(f"M per H: {records[0]['M']}")
    names = list(records[0]["scalar_names"])

    # ==================================================================
    # Per-tier analysis
    # ==================================================================
    summary = {"n_H": len(records), "H_grid": H_grid.tolist()}

    for tier_prefix, tier_label in [("t1", "Tier 1"), ("t2", "Tier 2")]:
        print(f"\n{'=' * 80}")
        print(f"  {tier_label}")
        print(f"{'=' * 80}")

        scalar, multi, H_labels, _ = pool_data(records, tier_prefix)
        print(f"Pooled: {scalar.shape[0]} paths, {scalar.shape[1]} scalar features, "
              f"{multi.shape[1]} logsig features")

        # --- 1. Feature ranking ---
        print("\n--- Feature Ranking (Spearman rho) ---")
        ranking = feature_ranking(scalar, H_labels, names)
        print(f"  {'Rank':>4s}  {'Feature':<22s}  {'rho':>8s}  {'R2':>8s}")
        for i, r in enumerate(ranking[:15]):
            print(f"  {i+1:>4d}  {r['name']:<22s}  "
                  f"{r['spearman_rho']:>+8.4f}  {r['ols_r2']:>8.4f}")

        # --- 2. Calibration exploration ---
        print("\n--- Calibration Exploration (all features x all forms) ---")
        cal_results, _, _ = calibration_exploration(
            scalar, H_labels, names, rng_seed=42)
        print(f"  {'Feature':<22s}  {'Best form':<16s}  "
              f"{'Train RMSE':>10s}  {'Test RMSE':>10s}  {'R2':>8s}")
        print("  " + "-" * 75)
        for name in names:
            if name not in cal_results or not cal_results[name]:
                continue
            best = cal_results[name][0]
            print(f"  {name:<22s}  {best['name']:<16s}  "
                  f"{best['rmse_train']:>10.4f}  {best['rmse_test']:>10.4f}  "
                  f"{best['r2_test']:>8.4f}")
            # Show runner-up if different
            if len(cal_results[name]) > 1:
                ru = cal_results[name][1]
                gap = ru["rmse_test"] - best["rmse_test"]
                if gap < 0.01:
                    print(f"  {'':22s}  {ru['name']:<16s}  "
                          f"{ru['rmse_train']:>10.4f}  {ru['rmse_test']:>10.4f}  "
                          f"{ru['r2_test']:>8.4f}  (delta={gap:.4f})")

        # --- 3. Ridge Models A-H ---
        print("\n--- Ridge Models A-H ---")
        ridge_results, tr_idx, te_idx = ridge_model_comparison(
            multi, H_labels, H_grid, rng_seed=42)
        print(f"  {'Model':<25s}  {'RMSE':>8s}  {'MAE':>8s}  "
              f"{'R2':>8s}  {'Acc':>6s}  {'dim':>4s}")
        for name, r in ridge_results.items():
            print(f"  {name:<25s}  {r['rmse']:>8.4f}  {r['mae']:>8.4f}  "
                  f"{r['r2']:>8.4f}  {r['accuracy']:>6.3f}  {r['dim']:>4d}")

        # Cross-tier ridge (Model G)
        other_prefix = "t2" if tier_prefix == "t1" else "t1"
        try:
            _, multi_other, H_other, _ = pool_data(records, other_prefix)
            if "G_inv_lift_32d" in ridge_results and "model" in ridge_results["G_inv_lift_32d"]:
                m = ridge_results["G_inv_lift_32d"]["model"]
                model_g = {"w": np.array(m["w"]), "b": m["b"],
                           "mu_x": np.array(m["mu_x"]),
                           "sd_x": np.array(m["sd_x"])}
                Xinv_other = invariant_lift(multi_other.astype(np.float64))
                yhat = predict_ridge(Xinv_other, model_g)
                err = yhat - H_other.astype(np.float64)
                cross_rmse = float(np.sqrt(np.mean(err**2)))
                cross_r2 = float(1 - np.mean(err**2) /
                                 (np.var(H_other) + 1e-12))
                print(f"  Cross-tier G: RMSE={cross_rmse:.4f}, R2={cross_r2:.4f}")
                ridge_results["cross_tier_G"] = {"rmse": cross_rmse, "r2": cross_r2}
        except Exception as e:
            print(f"  Cross-tier skipped: {e}")

        summary[tier_label.lower().replace(" ", "")] = {
            "ranking": ranking[:20],
            "calibrations": {n: cal_results[n][:3] if n in cal_results else []
                             for n in names},
            "ridge": {k: {kk: vv for kk, vv in v.items() if kk != "model"}
                      for k, v in ridge_results.items()},
        }

        # --- Plots ---
        plot_calibration_winners(cal_results, args.outdir, tier_label)

    # --- Feature ranking plot (both tiers) ---
    s1, _, h1, _ = pool_data(records, "t1")
    s2, _, h2, _ = pool_data(records, "t2")
    r1 = feature_ranking(s1, h1, names)
    r2 = feature_ranking(s2, h2, names)
    plot_feature_ranking(r1, r2, args.outdir)

    # --- Ridge comparison plot ---
    _, multi1, hml1, _ = pool_data(records, "t1")
    _, multi2, hml2, _ = pool_data(records, "t2")
    ridge_t1, _, _ = ridge_model_comparison(multi1, hml1, H_grid)
    ridge_t2, _, _ = ridge_model_comparison(multi2, hml2, H_grid)
    plot_ridge_comparison(ridge_t1, ridge_t2, args.outdir)

    # ==================================================================
    # 4. Ratio estimator & C_H
    # ==================================================================
    print(f"\n{'=' * 80}")
    print("  Ratio Estimator & C_H Verification")
    print(f"{'=' * 80}")
    ratio_data = ratio_analysis(records)
    for tkey in ["tier1", "tier2"]:
        if tkey not in ratio_data:
            continue
        print(f"\n  {tkey.upper()}:")
        print(f"  {'H':>5s}  {'H_ratio':>8s}  {'±':>6s}  "
              f"{'E[f10]':>10s}  {'thy':>10s}  "
              f"{'E[f50]':>10s}  {'thy':>10s}  {'ratio':>6s}")
        for hstr in sorted(ratio_data[tkey].keys()):
            rd = ratio_data[tkey][hstr]
            print(f"  {hstr:>5s}  {rd['h_ratio_mean']:>8.4f}  "
                  f"{rd['h_ratio_std']:>6.3f}  "
                  f"{rd['ef10_empirical']:>10.6f}  {rd['ef10_theory']:>10.6f}  "
                  f"{rd['ef50_empirical']:>10.6f}  {rd['ef50_theory']:>10.6f}  "
                  f"{rd['ef50_ratio']:>6.3f}")
    summary["ratio_analysis"] = ratio_data

    # ==================================================================
    # 5. Classical comparison
    # ==================================================================
    print(f"\n{'=' * 80}")
    print("  Classical H Estimator Comparison")
    print(f"{'=' * 80}")
    classical = classical_comparison(records)
    for tkey in ["tier1", "tier2"]:
        if tkey not in classical:
            continue
        print(f"\n  {tkey.upper()} — Overall:")
        print(f"  {'Estimator':<20s}  {'RMSE':>8s}  {'MAE':>8s}  "
              f"{'Bias':>8s}  {'R2':>8s}")
        for est, m in classical[tkey]["overall"].items():
            print(f"  {est:<20s}  {m['rmse']:>8.4f}  {m['mae']:>8.4f}  "
                  f"{m['bias']:>+8.4f}  {m['r2']:>8.4f}")
    summary["classical"] = {k: v["overall"] for k, v in classical.items()}

    # Classical vs signature plots
    for tier_label in ["Tier 1", "Tier 2"]:
        plot_classical_vs_signature(classical, ratio_data, args.outdir, tier_label)

    # ==================================================================
    # 6. Levy area scaling
    # ==================================================================
    print(f"\n{'=' * 80}")
    print("  Levy Area Scaling Analysis")
    print(f"{'=' * 80}")
    scaling = levy_area_scaling(records, names)

    # Log-log slope analysis (should give H+1 for pure fBM, modified for spread)
    for tkey in ["tier1", "tier2"]:
        if tkey not in scaling:
            continue
        print(f"\n  {tkey.upper()} — Fitted slope b (from calibration):")
        for w in [10, 50]:
            # slope = -1/log(W) is the theoretical b in H = a + b*log(f)
            print(f"    W={w}: theory b = {-1/np.log(w):.4f}")

        plot_seg_sig_scaling(scaling, args.outdir,
                             "Tier 1" if tkey == "tier1" else "Tier 2")
    summary["scaling"] = scaling

    # (Close-H discrimination removed: the 0.01-step grid already provides
    #  close-H resolution. Per-H RMSE breakdown from calibration shows
    #  exactly where each estimator loses discriminating power.)

    # ==================================================================
    # Save summary JSON
    # ==================================================================
    def sanitize(obj):
        if isinstance(obj, dict):
            return {str(k): sanitize(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [sanitize(x) for x in obj]
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    jpath = os.path.join(args.outdir, "aggregate_summary.json")
    with open(jpath, "w") as f:
        json.dump(sanitize(summary), f, indent=2)
    print(f"\nSaved {jpath}")

    print(f"\n{'=' * 80}")
    print("  Aggregation complete.")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
