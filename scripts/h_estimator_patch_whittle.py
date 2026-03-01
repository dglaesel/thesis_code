"""Patch existing h_estimator npz files with Whittle estimates.

Regenerates spread paths using the same deterministic seeds as the
original worker, then computes only the exact local Whittle estimator
on the same subsample. Adds t1_classical_whittle and t2_classical_whittle
to each npz file.

This avoids re-running the full worker (which also computes 25 scalar
features, multi-scale logsig, and 4 other classical estimators).

Usage (local or HPC interactive):
  python scripts/h_estimator_patch_whittle.py --datadir results/h_estimator
"""
import argparse
import glob
import math
import os
import time as _time

import numpy as np
from scipy.optimize import minimize_scalar

# --- Same parameters as h_estimator_worker.py ---
K = 500
T = 1.0
dt = T / K

KAPPA0 = 5.0
SIGMA0 = 0.20
MU = 0.0

CIR_ALPHA = 3.0
CIR_THETA = 0.04
CIR_XI = 0.30

DELTA_KAPPA = 5.0
GAMMA_K = 50.0

SEED_FBM_BASE = 200
SEED_CIR = 300


# --- Simulation (copied from worker to avoid iisignature import) ---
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


# --- Whittle estimator ---
def whittle_estimate(x, bandwidth=None):
    """Exact local Whittle estimator on increment series → H."""
    N = len(x)
    if bandwidth is None:
        bandwidth = int(N ** 0.65)
    x_dm = x - np.mean(x)
    fft_vals = np.fft.rfft(x_dm)
    periodogram = (np.abs(fft_vals) ** 2 / N)[1:]
    m = min(bandwidth, len(periodogram))
    lam = 2 * np.pi * np.arange(1, m + 1) / N
    I_j = periodogram[:m]
    if np.any(I_j <= 0):
        I_j = np.maximum(I_j, 1e-30)

    def whittle_obj(d):
        weights = lam ** (2 * d)
        return np.log(np.mean(weights * I_j)) - 2 * d * np.mean(np.log(lam))

    result = minimize_scalar(whittle_obj, bounds=(-0.49, 0.49), method="bounded")
    return float(np.clip(result.x + 0.5, 0.01, 0.99))


def patch_single(npz_path):
    """Add Whittle estimates to one npz file."""
    data = dict(np.load(npz_path, allow_pickle=False))

    # Skip if already patched
    if "t1_classical_whittle" in data:
        print(f"  [skip] {os.path.basename(npz_path)} — already has Whittle")
        return

    H = float(data["H"])
    M = int(data["M"])
    idx_sub = data["classical_idx"]

    # Reconstruct seeds (same logic as worker CLI)
    h_index = round((H - 0.02) / 0.01)
    seed_fbm = SEED_FBM_BASE + h_index

    # Regenerate paths
    BH = simulate_fbm_dh(H, T, K, M, seed=seed_fbm)
    rng_cir = np.random.default_rng(SEED_CIR)
    V = simulate_cir_exact(CIR_ALPHA, CIR_THETA, CIR_XI, CIR_THETA,
                           dt, K, M, rng_cir)
    Z1 = simulate_tier1(BH, KAPPA0, SIGMA0, MU, dt)
    Z2 = simulate_tier2(BH, V, KAPPA0, DELTA_KAPPA, GAMMA_K, MU, dt)

    # Compute Whittle on same subsample
    Z1_sub = Z1[idx_sub]
    Z2_sub = Z2[idx_sub]
    M_sub = len(idx_sub)

    t1_whittle = np.zeros(M_sub, dtype=np.float32)
    t2_whittle = np.zeros(M_sub, dtype=np.float32)

    dZ1 = np.diff(Z1_sub, axis=1)
    dZ2 = np.diff(Z2_sub, axis=1)
    for m in range(M_sub):
        t1_whittle[m] = whittle_estimate(dZ1[m])
        t2_whittle[m] = whittle_estimate(dZ2[m])

    # Patch npz
    data["t1_classical_whittle"] = t1_whittle
    data["t2_classical_whittle"] = t2_whittle
    np.savez_compressed(npz_path, **data)
    print(f"  [patched] {os.path.basename(npz_path)}: "
          f"H={H:.2f}, T1 mean={np.mean(t1_whittle):.3f}, "
          f"T2 mean={np.mean(t2_whittle):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Patch h_estimator npz files with Whittle estimates")
    parser.add_argument("--datadir", type=str, default="results/h_estimator",
                        help="Directory containing h_*.npz files")
    args = parser.parse_args()

    npz_files = sorted(glob.glob(os.path.join(args.datadir, "h_*.npz")))
    if not npz_files:
        print(f"No npz files found in {args.datadir}")
        return

    print(f"Patching {len(npz_files)} files in {args.datadir}")
    t0 = _time.time()

    for f in npz_files:
        patch_single(f)

    elapsed = _time.time() - t0
    print(f"\nDone. {len(npz_files)} files patched in {elapsed:.0f}s "
          f"({elapsed / len(npz_files):.1f}s per file)")


if __name__ == "__main__":
    main()
