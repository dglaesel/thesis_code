"""Worker: simulate + compute ALL features for a single H value.

Generates M spread paths (Tier 1 + Tier 2), computes:
  - All 25 signature-based scalar features (matching local study exactly)
  - Multi-scale logsig features (20-dim, for ridge Models A-H)
  - Classical H estimators (DFA, R/S, Variogram, GPH) on subsample
Saves per-path feature arrays as compressed npz for downstream analysis.

Usage:
  python scripts/h_estimator_worker.py --H 0.50 --M 50000 --outdir results/h_estimator/
"""
import argparse
import math
import os
import time as _time

import iisignature
import numpy as np


# ---------------------------------------------------------------------------
# Parameters — Chapter 07 production values
#
# Justification (see chapter07.tex §7.5):
#   kappa0=5.0:  half-life ~35 trading days (Gatev et al. 2006)
#   sigma0=0.20: stationary s.d. ~0.063 at H=0.5 (typical normalised spread)
#   alpha_CIR=3.0: mid-range vol mean-reversion (Ait-Sahalia & Kimmel 2007)
#   theta=0.04:  sqrt(theta)=0.20=sigma0 (embeds Tier 1 at stationarity)
#   xi=0.30:     moderate vol-of-vol (Heston lit: 0.2–1.0)
#   delta_kappa=5.0: kappa_max=10.0, ratio 2:1 (Taylor-Peel-Sarno 2001)
#   gamma=50.0:  half-activation at ~1.5 s.d. from equilibrium
#
# Overridable via CLI: --kappa0, --alpha-cir, --delta-kappa, --gamma-k
# ---------------------------------------------------------------------------
K = 500
T = 1.0
dt = T / K

KAPPA0 = 5.0
SIGMA0 = 0.20
MU = 0.0

# CIR volatility
CIR_ALPHA = 3.0
CIR_THETA = 0.04       # = SIGMA0^2
CIR_XI = 0.30

# ESTAR mean-reversion
DELTA_KAPPA = 5.0
GAMMA_K = 50.0

# Feller check
assert 2 * CIR_ALPHA * CIR_THETA > CIR_XI**2

# Signature
N_SIG = 3
D = 2
LOGSIG_DIM = 5   # iisignature.logsiglength(2, 3)
WINDOWS_SEG = [5, 10, 20, 50, 100]   # extended from local [10, 50]
WINDOWS_LOGSIG = [5, 20, 50]         # same as local h_estimator.py

SCALAR_NAMES = [
    # From sig_features (9)
    "sig_l1_norm", "sig_l2_norm", "sig_l3_norm",
    "sig_log_ratio_32", "sig_log_ratio_21",
    "levy_area", "abs_levy_area", "covar_incr", "sig_22",
    # From logsig_features (5)
    "logsig_2", "abs_logsig_2", "logsig_3_0", "logsig_3_1", "logsig_l3_norm",
    # From path_features (6)
    "qv", "log_qv", "tv", "se_sig_tz", "se_trans_tv", "se_trans_qv",
    # Segmented signatures (5 windows)
    "seg_sig_w5", "seg_sig_w10", "seg_sig_w20", "seg_sig_w50", "seg_sig_w100",
]
N_SUB_CLASSICAL = 2000   # subsample for per-path classical estimators


# ---------------------------------------------------------------------------
# fBM simulation (Davies-Harte, numpy-only — same as local study)
# ---------------------------------------------------------------------------
def simulate_fbm_dh(H, T_, K_, M, seed=None):
    if seed is not None:
        np.random.seed(seed)
    dt_ = T_ / K_
    tH = 2.0 * H
    j = np.arange(K_)
    gamma = 0.5 * dt_**tH * (np.abs(j - 1)**tH - 2 * np.abs(j)**tH + (j + 1)**tH)
    gK = 0.5 * dt_**tH * ((K_ - 1)**tH - 2 * K_**tH + (K_ + 1)**tH)
    row = np.zeros(2 * K_)
    row[:K_] = gamma
    row[K_] = gK
    row[K_ + 1:] = gamma[1:][::-1]
    eig = np.fft.rfft(row).real
    eig = np.maximum(eig, 0.0)
    sqrt_eig = np.sqrt(eig)
    n = 2 * K_
    Z = np.empty((M, K_ + 1), dtype=np.complex128)
    Z[:, 0] = np.random.randn(M)
    Z[:, K_] = np.random.randn(M)
    Z[:, 1:K_] = (np.random.randn(M, K_ - 1)
                   + 1j * np.random.randn(M, K_ - 1)) / np.sqrt(2)
    Z *= (sqrt_eig * np.sqrt(n))[np.newaxis, :]
    inc = np.fft.irfft(Z, n=n, axis=1)[:, :K_]
    B = np.zeros((M, K_ + 1))
    B[:, 1:] = np.cumsum(inc, axis=1)
    return B


# ---------------------------------------------------------------------------
# Spread simulation (same functions as local study)
# ---------------------------------------------------------------------------
def simulate_tier1(BH, kappa0, sigma0, mu, dt_):
    M, K1 = BH.shape
    dB = np.diff(BH, axis=1)
    decay = math.exp(-kappa0 * dt_)
    S = np.zeros(M)
    Z = np.zeros((M, K1))
    Z[:, 0] = mu
    for k in range(K1 - 1):
        S = decay * S + dB[:, k]
        Z[:, k + 1] = mu + sigma0 * S
    return Z


def simulate_cir_exact(alpha, theta, xi, V0, dt_, K_, M, rng):
    from scipy.stats import ncx2
    V = np.zeros((M, K_ + 1))
    V[:, 0] = V0
    df = 4 * alpha * theta / xi**2
    ed = np.exp(-alpha * dt_)
    c = 2 * alpha / (xi**2 * (1 - ed))
    for k in range(K_):
        nc = np.maximum(2 * c * V[:, k] * ed, 0.0)
        V[:, k + 1] = ncx2.rvs(df, nc, random_state=rng) / (2 * c)
    return V


def simulate_tier2(BH, V, kappa0, dk, gk, mu, dt_):
    M, K1 = BH.shape
    dB = np.diff(BH, axis=1)
    Z = np.zeros((M, K1))
    Z[:, 0] = mu
    for k in range(K1 - 1):
        z = Z[:, k]
        kap = kappa0 + dk * (1 - np.exp(-gk * (z - mu)**2))
        vol = np.sqrt(np.maximum(V[:, k], 0.0))
        Z[:, k + 1] = z - kap * (z - mu) * dt_ + vol * dB[:, k]
    return Z


# ---------------------------------------------------------------------------
# Feature extraction — EXACT match of local study compute_features.py
# ---------------------------------------------------------------------------
def compute_all_scalar_features(Z, t_grid, s_prep):
    """Compute ALL 25 scalar features per path. Returns (M, 25) float32."""
    M, K1 = Z.shape
    K_ = K1 - 1
    T_ = float(t_grid[-1])
    dt_ = T_ / K_

    # Time-augment
    X = np.empty((M, K1, 2), dtype=np.float64)
    X[:, :, 0] = t_grid[np.newaxis, :]
    X[:, :, 1] = Z

    # Full-path signature and logsig
    sig = iisignature.sig(X, N_SIG)     # (M, 14)
    lsig = iisignature.logsig(X, s_prep)  # (M, 5)

    # --- sig_features (9) ---
    l1 = sig[:, 0:2]
    l2 = sig[:, 2:6]
    l3 = sig[:, 6:14]
    n1 = np.linalg.norm(l1, axis=1)
    n2 = np.linalg.norm(l2, axis=1)
    n3 = np.linalg.norm(l3, axis=1)
    eps = 1e-30
    s01 = sig[:, 3]
    s10 = sig[:, 4]
    s11 = sig[:, 5]

    # --- logsig_features (5) ---
    # (already have lsig)

    # --- path_features (6) ---
    dZ = np.diff(Z, axis=1)
    qv = np.sum(dZ**2, axis=1)
    tv = np.sum(np.abs(dZ), axis=1)

    # SE-SIG proxy
    t = t_grid[np.newaxis, :]
    slope = ((Z[:, -1] - Z[:, 0]) / T_)[:, np.newaxis]
    chord = Z[:, [0]] + slope * t
    abs_r = np.abs(Z - chord)
    se_sig = dt_ * (0.5 * abs_r[:, 0]
                    + np.sum(abs_r[:, 1:-1], axis=1)
                    + 0.5 * abs_r[:, -1])

    # Energy siblings
    trap = 0.5 * dt_ * (abs_r[:, 1:] + abs_r[:, :-1])
    A_pre = np.concatenate([np.zeros((M, 1)), np.cumsum(trap, axis=1)], axis=1)
    A_left = A_pre[:, :-1]
    se_tv = np.sum(A_left * np.abs(dZ), axis=1)
    se_qv = np.sum(A_left**2 * dZ**2, axis=1)

    # --- segmented signature (5 windows) ---
    seg = {}
    for W in WINDOWS_SEG:
        ws = K_ // W
        if ws < 2:
            seg[W] = np.zeros(M)
            continue
        acc = np.zeros(M)
        for w_idx in range(W):
            i0 = w_idx * ws
            i1 = min(i0 + ws, K_) + 1
            ss = iisignature.sig(X[:, i0:i1, :], 2)
            acc += np.abs(0.5 * (ss[:, 3] - ss[:, 4]))
        seg[W] = acc

    # --- Assemble in SCALAR_NAMES order ---
    features = np.column_stack([
        n1, n2, n3,
        np.log(n3 + eps) - np.log(n2 + eps),
        np.log(n2 + eps) - np.log(n1 + eps),
        0.5 * (s01 - s10),              # levy_area
        np.abs(0.5 * (s01 - s10)),       # abs_levy_area
        0.5 * (s01 + s10),              # covar_incr
        s11,                              # sig_22
        lsig[:, 2],                       # logsig_2
        np.abs(lsig[:, 2]),              # abs_logsig_2
        lsig[:, 3],                       # logsig_3_0
        lsig[:, 4],                       # logsig_3_1
        np.sqrt(lsig[:, 3]**2 + lsig[:, 4]**2),  # logsig_l3_norm
        qv,
        np.log(qv + eps),
        tv,
        se_sig,
        se_tv,
        se_qv,
        seg[5], seg[10], seg[20], seg[50], seg[100],
    ]).astype(np.float32)

    return features


def compute_multiscale_logsig(Z, t_grid, s_prep):
    """Multi-scale logsig at terminal time: [prefix | w5 | w20 | w50].
    Returns (M, 20) float32. Matches h_estimator.py exactly."""
    M, K1 = Z.shape
    K_ = K1 - 1
    X = np.empty((M, K1, 2), dtype=np.float64)
    X[:, :, 0] = t_grid[np.newaxis, :]
    X[:, :, 1] = Z
    parts = [iisignature.logsig(X, s_prep)]
    for w in WINDOWS_LOGSIG:
        start = max(0, K_ - w)
        parts.append(iisignature.logsig(X[:, start:K_ + 1, :], s_prep))
    return np.hstack(parts).astype(np.float32)


# ---------------------------------------------------------------------------
# Classical H estimators (operate on increments)
# ---------------------------------------------------------------------------
def dfa_estimate(x, scales=None):
    """Detrended Fluctuation Analysis → H estimate."""
    N = len(x)
    y = np.cumsum(x - np.mean(x))
    if scales is None:
        scales = np.unique(np.logspace(
            np.log10(10), np.log10(N // 4), num=20, dtype=int))
        scales = scales[scales >= 4]
    fluct = np.zeros(len(scales))
    for i, n in enumerate(scales):
        n_seg = N // n
        if n_seg < 1:
            fluct[i] = np.nan
            continue
        rms = []
        for seg in range(n_seg):
            chunk = y[seg * n:(seg + 1) * n]
            t_local = np.arange(n, dtype=np.float64)
            coeffs = np.polyfit(t_local, chunk, 1)
            trend = np.polyval(coeffs, t_local)
            rms.append(np.sqrt(np.mean((chunk - trend)**2)))
        fluct[i] = np.mean(rms)
    valid = ~np.isnan(fluct) & (fluct > 0)
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(scales[valid].astype(float)),
                          np.log(fluct[valid]), 1)
    return slope


def rs_estimate(x, scales=None):
    """Rescaled Range (R/S) analysis → H estimate."""
    N = len(x)
    if scales is None:
        scales = np.unique(np.logspace(
            np.log10(10), np.log10(N // 2), num=20, dtype=int))
        scales = scales[scales >= 4]
    rs_vals = np.zeros(len(scales))
    for i, n in enumerate(scales):
        n_seg = N // n
        if n_seg < 1:
            rs_vals[i] = np.nan
            continue
        rs_list = []
        for seg in range(n_seg):
            chunk = x[seg * n:(seg + 1) * n]
            m = np.mean(chunk)
            Y = np.cumsum(chunk - m)
            R = np.max(Y) - np.min(Y)
            S = np.std(chunk, ddof=1)
            if S > 1e-15:
                rs_list.append(R / S)
        rs_vals[i] = np.mean(rs_list) if rs_list else np.nan
    valid = ~np.isnan(rs_vals) & (rs_vals > 0)
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(scales[valid].astype(float)),
                          np.log(rs_vals[valid]), 1)
    return slope


def variogram_estimate(x, max_lag=None):
    """Variogram-based H estimator: E[|x_{t+lag}-x_t|^2] ~ lag^{2H}."""
    N = len(x)
    if max_lag is None:
        max_lag = min(N // 4, 100)
    lags = np.unique(np.logspace(0, np.log10(max_lag), num=20, dtype=int))
    lags = lags[lags >= 1]
    vario = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        diffs = x[lag:] - x[:-lag]
        vario[i] = np.mean(diffs**2)
    valid = vario > 0
    if valid.sum() < 3:
        return np.nan
    slope, _ = np.polyfit(np.log(lags[valid].astype(float)),
                          np.log(vario[valid]), 1)
    return slope / 2.0


def gph_estimate(x, bandwidth=None):
    """Geweke-Porter-Hudak log-periodogram regression → H = d + 0.5."""
    N = len(x)
    if bandwidth is None:
        bandwidth = int(N**0.5)
    freqs = 2 * np.pi * np.arange(1, bandwidth + 1) / N
    fft_vals = np.fft.rfft(x - np.mean(x))
    periodogram = (np.abs(fft_vals)**2 / N)[1:bandwidth + 1]
    valid = periodogram > 0
    if valid.sum() < 3:
        return np.nan
    log_I = np.log(periodogram[valid])
    log_freq = np.log(2 * np.sin(freqs[valid] / 2))
    A = np.column_stack([np.ones(valid.sum()), -2 * log_freq])
    beta, _, _, _ = np.linalg.lstsq(A, log_I, rcond=None)
    return beta[1] + 0.5


def whittle_estimate(x, bandwidth=None):
    """Exact local Whittle estimator → H = d + 0.5.

    Minimises the Whittle likelihood over the first *m* Fourier
    frequencies.  Uses the *spread increments* (like the other classical
    estimators) so the input ``x`` is ``dZ``, not the level.
    """
    from scipy.optimize import minimize_scalar

    N = len(x)
    if bandwidth is None:
        bandwidth = int(N ** 0.65)

    # Periodogram of the increment series
    x_dm = x - np.mean(x)
    fft_vals = np.fft.rfft(x_dm)
    periodogram = (np.abs(fft_vals) ** 2 / N)[1:]  # drop zero-freq

    m = min(bandwidth, len(periodogram))
    lam = 2 * np.pi * np.arange(1, m + 1) / N
    I_j = periodogram[:m]

    if np.any(I_j <= 0):
        I_j = np.maximum(I_j, 1e-30)

    def whittle_obj(d):
        weights = lam ** (2 * d)
        return np.log(np.mean(weights * I_j)) - 2 * d * np.mean(np.log(lam))

    result = minimize_scalar(whittle_obj, bounds=(-0.49, 0.49), method="bounded")
    H = result.x + 0.5
    return float(np.clip(H, 0.01, 0.99))


def classical_h_estimates(Z_sub):
    """Run all classical estimators on subsample. Returns dict of (n_sub,) arrays."""
    M_sub = Z_sub.shape[0]
    dZ = np.diff(Z_sub, axis=1)
    results = {}
    for name, func in [("dfa", dfa_estimate), ("rs", rs_estimate),
                        ("variogram", variogram_estimate), ("gph", gph_estimate),
                        ("whittle", whittle_estimate)]:
        vals = np.zeros(M_sub, dtype=np.float32)
        for m in range(M_sub):
            vals[m] = func(dZ[m])
        results[name] = vals
    return results


# ---------------------------------------------------------------------------
# Main worker
# ---------------------------------------------------------------------------
def run_single_h(H, M, outdir, seed_fbm=200, seed_cir=300):
    t0_total = _time.time()
    t_grid = np.linspace(0, T, K + 1)
    s_prep = iisignature.prepare(D, N_SIG, "O")

    print(f"[H={H:.2f}] M={M}, K={K}, T={T}")

    # --- fBM ---
    t0 = _time.time()
    BH = simulate_fbm_dh(H, T, K, M, seed=seed_fbm)
    print(f"  fBM: {_time.time() - t0:.1f}s")

    # --- CIR volatility (shared for Tier 2) ---
    t0 = _time.time()
    rng_cir = np.random.default_rng(seed_cir)
    V = simulate_cir_exact(CIR_ALPHA, CIR_THETA, CIR_XI, CIR_THETA,
                           dt, K, M, rng_cir)
    print(f"  CIR: {_time.time() - t0:.1f}s")

    # --- Tier 1 spread ---
    t0 = _time.time()
    Z1 = simulate_tier1(BH, KAPPA0, SIGMA0, MU, dt)
    print(f"  Tier 1 spread: {_time.time() - t0:.1f}s")

    # --- Tier 2 spread ---
    t0 = _time.time()
    Z2 = simulate_tier2(BH, V, KAPPA0, DELTA_KAPPA, GAMMA_K, MU, dt)
    print(f"  Tier 2 spread: {_time.time() - t0:.1f}s")

    # --- Scalar features (25 per path, all M paths) ---
    t0 = _time.time()
    t1_scalar = compute_all_scalar_features(Z1, t_grid, s_prep)
    print(f"  Tier 1 scalar features: {_time.time() - t0:.1f}s")

    t0 = _time.time()
    t2_scalar = compute_all_scalar_features(Z2, t_grid, s_prep)
    print(f"  Tier 2 scalar features: {_time.time() - t0:.1f}s")

    # --- Multi-scale logsig (20-dim, for ridge models) ---
    t0 = _time.time()
    t1_multi = compute_multiscale_logsig(Z1, t_grid, s_prep)
    t2_multi = compute_multiscale_logsig(Z2, t_grid, s_prep)
    print(f"  Multi-scale logsig: {_time.time() - t0:.1f}s")

    # --- Classical H estimators (subsample) ---
    n_sub = min(M, N_SUB_CLASSICAL)
    rng_sub = np.random.default_rng(42)
    idx_sub = rng_sub.choice(M, size=n_sub, replace=False)

    t0 = _time.time()
    t1_classical = classical_h_estimates(Z1[idx_sub])
    print(f"  Tier 1 classical: {_time.time() - t0:.1f}s")

    t0 = _time.time()
    t2_classical = classical_h_estimates(Z2[idx_sub])
    print(f"  Tier 2 classical: {_time.time() - t0:.1f}s")

    # --- Save npz ---
    os.makedirs(outdir, exist_ok=True)
    tag = f"{H:.2f}".replace(".", "p")
    fpath = os.path.join(outdir, f"h_{tag}.npz")

    save_dict = {
        "H": np.float32(H),
        "M": np.int32(M),
        "scalar_names": np.array(SCALAR_NAMES),
        # Tier 1
        "t1_scalar": t1_scalar,
        "t1_multiscale": t1_multi,
        "t1_classical_dfa": t1_classical["dfa"],
        "t1_classical_rs": t1_classical["rs"],
        "t1_classical_variogram": t1_classical["variogram"],
        "t1_classical_gph": t1_classical["gph"],
        "t1_classical_whittle": t1_classical["whittle"],
        # Tier 2
        "t2_scalar": t2_scalar,
        "t2_multiscale": t2_multi,
        "t2_classical_dfa": t2_classical["dfa"],
        "t2_classical_rs": t2_classical["rs"],
        "t2_classical_variogram": t2_classical["variogram"],
        "t2_classical_gph": t2_classical["gph"],
        "t2_classical_whittle": t2_classical["whittle"],
        # Subsample indices (for traceability)
        "classical_idx": idx_sub.astype(np.int32),
    }
    np.savez_compressed(fpath, **save_dict)

    elapsed = _time.time() - t0_total
    fsize = os.path.getsize(fpath) / 1e6
    print(f"  Saved: {fpath} ({fsize:.1f} MB)")
    print(f"  Total: {elapsed:.1f}s")
    return fpath


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simulate + features for a single H value")
    parser.add_argument("--H", type=float, required=True)
    parser.add_argument("--M", type=int, default=50000)
    parser.add_argument("--outdir", type=str, default="results/h_estimator")
    parser.add_argument("--seed-fbm", type=int, default=200,
                        help="Base seed for fBM (actual seed = base + H_index)")
    parser.add_argument("--seed-cir", type=int, default=300)
    # Parameter overrides (for running with local-study or alternative params)
    parser.add_argument("--alpha-cir", type=float, default=None,
                        help="Override CIR_ALPHA (default: 3.0)")
    parser.add_argument("--delta-kappa", type=float, default=None,
                        help="Override DELTA_KAPPA (default: 5.0)")
    parser.add_argument("--gamma-k", type=float, default=None,
                        help="Override GAMMA_K (default: 50.0)")
    parser.add_argument("--kappa0", type=float, default=None,
                        help="Override KAPPA0 (default: 5.0)")
    args = parser.parse_args()

    # Apply overrides to module-level parameters
    if args.alpha_cir is not None:
        CIR_ALPHA = args.alpha_cir
    if args.delta_kappa is not None:
        DELTA_KAPPA = args.delta_kappa
    if args.gamma_k is not None:
        GAMMA_K = args.gamma_k
    if args.kappa0 is not None:
        KAPPA0 = args.kappa0
    assert 2 * CIR_ALPHA * CIR_THETA > CIR_XI**2, (
        f"Feller violated: 2*{CIR_ALPHA}*{CIR_THETA}={2*CIR_ALPHA*CIR_THETA:.3f}"
        f" <= {CIR_XI}^2={CIR_XI**2:.3f}")

    # Compute H-dependent seed: base + index in grid
    # This ensures different H values get different fBM realisations
    h_index = round((args.H - 0.02) / 0.01)
    seed_fbm = args.seed_fbm + h_index

    run_single_h(args.H, args.M, args.outdir,
                 seed_fbm=seed_fbm, seed_cir=args.seed_cir)
