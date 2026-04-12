#!/bin/bash
# QA check on all COMPLETED results. Verifies:
# - summary.json is valid JSON with expected fields
# - v_bar is correct (not 5.0 for T2 sig, matches v_bar_from_H for LSTM)
# - test_J is finite and reasonable
# - training epochs match expected
# - No NaN in test metrics
# Usage: bash scripts/slurm/qa_completed_results.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

echo "============================================================"
echo " QA: COMPLETED RESULTS — $(date)"
echo "============================================================"

python3 << 'PYEOF'
import json, os, glob, math, numpy as np

def v_bar_from_H(H, kappa0=5.0, sigma_min=0.2, eta=0.001, phi=0.02, quantile_z=2.576):
    b_ss = -math.sqrt(eta * phi)
    c_U_ss = kappa0 / (b_ss / eta - kappa0)
    z_coeff = c_U_ss / (2.0 * eta)
    q_coeff = b_ss / eta
    var_z = sigma_min ** 2 / (2.0 * kappa0)
    cov_zq = z_coeff * var_z / (kappa0 - q_coeff)
    var_q = z_coeff * cov_zq / (-q_coeff)
    var_v = z_coeff**2 * var_z + q_coeff**2 * var_q + 2*z_coeff*q_coeff*cov_zq
    sigma_v = math.sqrt(var_v)
    scaling = math.sqrt(math.gamma(2*H + 1) * kappa0**(1 - 2*H))
    scaling = max(1.0, scaling)
    return quantile_z * sigma_v * scaling

def check_summary(path, label, expected_vbar=None, expected_epochs=None, check_vbar_from_h=False):
    """Check one summary.json. Returns (ok, issues_list)."""
    issues = []
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception as e:
        return False, [f"JSON parse error: {e}"]

    # test_J — could be top-level or in test_metrics
    test_j = d.get("test_J") or (d.get("test_metrics", {}) or {}).get("J")
    if test_j is None:
        issues.append("missing test_J")
    elif not np.isfinite(test_j):
        issues.append(f"test_J is {test_j} (not finite)")

    # v_bar check
    vb = d.get("v_bar")
    if vb is not None:
        if expected_vbar is not None and abs(vb - expected_vbar) > 0.1:
            issues.append(f"v_bar={vb} expected {expected_vbar}")
        if check_vbar_from_h:
            H = d.get("H")
            if H is not None:
                expected = v_bar_from_H(H)
                if abs(vb - expected) > 0.5:
                    issues.append(f"v_bar={vb:.2f} but v_bar_from_H({H})={expected:.2f}")

    # epochs check
    if expected_epochs is not None:
        ep = d.get("total_epochs") or d.get("num_epochs")
        if ep is not None and ep != expected_epochs:
            # warm restarts add audition epochs, allow some slack
            if ep < expected_epochs * 0.9:
                issues.append(f"epochs={ep} expected ~{expected_epochs}")

    # hidden check for LSTM
    hidden = d.get("hidden")
    if "alstm" in path and hidden is not None and hidden != 64:
        issues.append(f"hidden={hidden} expected 64")

    return len(issues) == 0, issues

def scan(label, pattern, expected_count, **kwargs):
    files = sorted(glob.glob(pattern, recursive=True))
    print(f"\n--- {label} ---")
    print(f"  Found: {len(files)}/{expected_count}")
    n_ok = 0
    n_bad = 0
    first_issues = []
    for f in files:
        ok, issues = check_summary(f, label, **kwargs)
        if ok:
            n_ok += 1
        else:
            n_bad += 1
            if len(first_issues) < 3:
                first_issues.append((f, issues))
    print(f"  QA pass: {n_ok}   QA fail: {n_bad}")
    for f, iss in first_issues:
        short = f.split("tier_T2/")[-1] if "tier_T2/" in f else f.split("level_L1/")[-1]
        print(f"    ISSUE: {short}: {'; '.join(iss)}")
    return n_ok, n_bad

print()

# T2 sig alin
scan("T2 sig alin",
     "results/phase2/runs/20260301_141024/tier_T2/level_L1/*/seed_*/integrator_exact/N_*/arch_alin/summary.json",
     100, check_vbar_from_h=True, expected_epochs=1500)

# T2 sig adnn (all N)
for N in [1, 2, 3, 4]:
    scan(f"T2 sig adnn N={N}",
         f"results/phase2/runs/20260301_141024/tier_T2/level_L1/*/seed_*/integrator_exact/N_{N}/arch_adnn/summary.json",
         25, check_vbar_from_h=True, expected_epochs=1500)

# LSTM T1
scan("LSTM T1",
     "results/phase2/runs/20260224_123331/level_L1/*/seed_*/integrator_exact/N_4/arch_alstm/summary.json",
     25, check_vbar_from_h=True, expected_epochs=1500)

# LSTM T2
scan("LSTM T2",
     "results/phase2/runs/20260301_141024/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_alstm/summary.json",
     25, check_vbar_from_h=True, expected_epochs=1500)

# Petro historical
scan("Petro historical train",
     "results/phase2/runs_qmax/petro_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json",
     150, expected_vbar=10.0, expected_epochs=3000)

# Equities historical
scan("Equities historical train",
     "results/equities/V_MA/runs_qmax/eq_vma_qm_gp*/tier_T2/level_L1/*/seed_*/integrator_exact/N_4/arch_adnn/summary.json",
     150, expected_vbar=10.0, expected_epochs=3000)

print()
PYEOF

echo "[qa] $(date)"
