#!/bin/bash
#SBATCH --job-name=petcal-audit
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=results/slurm/petcal_audit_%j.out
#SBATCH --error=results/slurm/petcal_audit_%j.err

# One-shot audit of the canonical petroleum calibration + grid that backs
# Chapter 9 Tab 9.2 / 9.3 / Q_max derivation.
#
# Submit:  sbatch scripts/slurm/audit_petro_calibration.sbatch
# Result:  results/slurm/petcal_audit_<JOBID>.out  (cat & paste back to me)

set -euo pipefail

WS_NAME=${WS_NAME:-thesis}
PROJECT_DIR="$(ws_find ${WS_NAME})/thesis-empirical"
cd "${PROJECT_DIR}"
module load "$(cat .compiler_module)"
module load "$(cat .python_module)"
source venv/bin/activate

mkdir -p results/slurm

echo "================================================================"
echo " PETROLEUM CALIBRATION + GRID AUDIT"
echo " host=$(hostname)  date=$(date)"
echo " project=${PROJECT_DIR}"
echo "================================================================"

# ----------------------------------------------------------------------
# 1. Filesystem inventory: find every petroleum calibrations.json + grid
# ----------------------------------------------------------------------
echo
echo "== 1. Filesystem inventory (petroleum calibrations + grids) =="
echo
echo "-- calibrations.json (path, mtime, size, md5) --"
find . -name calibrations.json -path '*petro*' 2>/dev/null \
    -printf '%TY-%Tm-%Td %TH:%TM  %12s  %p\n' \
  | sort -r \
  | while read -r line; do
      f=$(echo "$line" | awk '{print $NF}')
      md5=$(md5sum "$f" 2>/dev/null | awk '{print $1}')
      printf '  %s  md5=%s\n' "$line" "$md5"
    done

echo
echo "-- param_grid.json (path, mtime, size, md5) --"
find . -name param_grid.json -path '*petro*' 2>/dev/null \
    -printf '%TY-%Tm-%Td %TH:%TM  %12s  %p\n' \
  | sort -r \
  | while read -r line; do
      f=$(echo "$line" | awk '{print $NF}')
      md5=$(md5sum "$f" 2>/dev/null | awk '{print $1}')
      printf '  %s  md5=%s\n' "$line" "$md5"
    done

# ----------------------------------------------------------------------
# 2. Statistics from the canonical (most-recent) calibrations.json
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 2. Stats from the canonical calibrations.json =="
echo "================================================================"

python3 - <<'PYEOF'
import json, glob, os, hashlib, numpy as np
fs = sorted(glob.glob('**/calibrations.json', recursive=True), key=os.path.getmtime, reverse=True)
fs = [f for f in fs if 'petro' in f.lower()]
if not fs:
    print("NO petroleum calibrations.json found")
    raise SystemExit(0)
f = fs[0]
md5 = hashlib.md5(open(f, 'rb').read()).hexdigest()
print(f"file:   {f}")
print(f"mtime:  {os.path.getmtime(f)}")
print(f"size:   {os.path.getsize(f)} bytes")
print(f"md5:    {md5}")
print()

d = json.load(open(f))
print(f"n_calibrations:       {d.get('n_calibrations')}")
md = d.get('calibration_metadata', {})
print(f"alpha_cir_method:     {md.get('alpha_cir_method')}")
print(f"kappa0_method:        {md.get('kappa0_method')}")
print(f"hedge_method:         {md.get('hedge_method')}")
print(f"tier1_lookback_kappa: {md.get('tier1_lookback_kappa')}")
print(f"tier1_lookback_cir:   {md.get('tier1_lookback_cir')}")
print(f"tier2_lookback:       {md.get('tier2_lookback')}")
print()

cals = d.get('calibrations', [])
print(f"date range: {cals[0]['date']} -> {cals[-1]['date']}")
is_cals  = [c for c in cals if c.get('date','')[:4] in ('2015','2016','2017','2018','2019','2020')]
oos_cals = [c for c in cals if c.get('date','')[:4] in ('2021','2022','2023','2024','2025')]
print(f"IS  cals: {len(is_cals)}  (2015-2020)")
print(f"OOS cals: {len(oos_cals)} (2021-2025)")
print()

def hu(c):
    hs = [c.get(k) for k in ('H_dfa','H_rs','H_variogram','H_gph')]
    hs = [h for h in hs if h is not None and 0.05 < h < 0.95]
    return float(np.median(hs)) if len(hs) >= 2 else None

print("-- IS parameter summary (median [Q25, Q75]) --")
print(f"{'param':<12s} {'median':>10s}  {'IQR':>26s}   {'n':>6s}")
for k in ('kappa0','alpha_cir','theta_cir','xi_cir'):
    a = np.array([c[k] for c in is_cals if c.get(k) is not None and np.isfinite(c.get(k) or float('nan'))])
    if len(a):
        print(f"  {k:<10s} {np.median(a):>10.4f}  [{np.quantile(a,0.25):>9.4f}, {np.quantile(a,0.75):>9.4f}]   {len(a):>6d}")
hs = np.array([h for c in is_cals for h in [hu(c)] if h is not None])
print(f"  {'H_med4':<10s} {np.median(hs):>10.4f}  [{np.quantile(hs,0.25):>9.4f}, {np.quantile(hs,0.75):>9.4f}]   {len(hs):>6d}")

print()
print("-- IS hedge ratio (Kalman) summary --")
betas = np.array([c['hedge_ratio'] for c in is_cals if c.get('hedge_ratio') is not None])
if len(betas):
    print(f"  beta IS: median={np.median(betas):.4f}  range=[{betas.min():.4f}, {betas.max():.4f}]  n={len(betas)}")
betas_oos = np.array([c['hedge_ratio'] for c in oos_cals if c.get('hedge_ratio') is not None])
if len(betas_oos):
    print(f"  beta OOS: median={np.median(betas_oos):.4f} range=[{betas_oos.min():.4f}, {betas_oos.max():.4f}] n={len(betas_oos)}")

# Daily realised variance / sigma_daily proxy
print()
print("-- IS spread sigma_daily check --")
# Extract daily spread series if available; otherwise rely on aux
# Note: calibrations.json likely doesn't store the spread series; compute from data
try:
    import pandas as pd
    bar_path = 'data/historical/petroleum/hourly.csv'
    if os.path.exists(bar_path):
        df = pd.read_csv(bar_path)
        df['hour_bin'] = pd.to_datetime(df['hour_bin'], utc=True)
        df = df.dropna(subset=['close_HO','close_RB'])
        df['logHO'] = np.log(df['close_HO'])
        df['logRB'] = np.log(df['close_RB'])
        is_mask = df['hour_bin'].dt.year.isin([2015,2016,2017,2018,2019,2020])
        df_is = df[is_mask].copy()
        # Use full-sample OLS hedge for consistency
        import statsmodels.api as sm
        X = sm.add_constant(df['logRB'].values)
        res = sm.OLS(df['logHO'].values, X).fit()
        beta_full, alpha_full = res.params[1], res.params[0]
        print(f"  full-sample OLS: beta={beta_full:.4f}, alpha={alpha_full:.4f}")
        df_is['Z'] = df_is['logHO'] - alpha_full - beta_full*df_is['logRB']
        df_is['date'] = df_is['hour_bin'].dt.date
        daily_Z = df_is.groupby('date')['Z'].last()
        daily_dZ = daily_Z.diff().dropna()
        print(f"  IS std(daily delta Z) = {daily_dZ.std():.6f}")
        print(f"  IS days = {len(daily_Z)}")
except Exception as e:
    print(f"  could not compute sigma_daily from data: {e}")
PYEOF

# ----------------------------------------------------------------------
# 3. Statistics from the canonical (most-recent) param_grid.json
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 3. Stats from the canonical param_grid.json =="
echo "================================================================"

python3 - <<'PYEOF'
import json, glob, os, hashlib, numpy as np
fs = sorted(glob.glob('**/param_grid.json', recursive=True), key=os.path.getmtime, reverse=True)
fs = [f for f in fs if 'petro' in f.lower()]
if not fs:
    print("NO petroleum param_grid.json found")
    raise SystemExit(0)
f = fs[0]
md5 = hashlib.md5(open(f, 'rb').read()).hexdigest()
print(f"file:   {f}")
print(f"mtime:  {os.path.getmtime(f)}")
print(f"size:   {os.path.getsize(f)} bytes")
print(f"md5:    {md5}")
print()

d = json.load(open(f))
print(f"pair_name:       {d.get('pair_name')}")
print(f"n_grid_points:   {d.get('n_grid_points')}")
print(f"d_effective:     {d.get('d_effective')}")
print(f"explained_variance: {d.get('explained_variance')}")
print(f"n_feller_fix:    {d.get('n_feller_fix')}")
print(f"fixed_params:    {d.get('fixed_params')}")
print()
print("-- Grid-point summary (median [min, max]) --")
gp = d['grid_points']
for k in ('kappa0','alpha_cir','theta_cir','xi_cir','H'):
    a = np.array([p[k] for p in gp])
    print(f"  {k:<12s} median={np.median(a):>10.4f}  IQR=[{np.quantile(a,0.25):>9.4f}, {np.quantile(a,0.75):>9.4f}]  range=[{a.min():.4f}, {a.max():.4f}]")
PYEOF

# ----------------------------------------------------------------------
# 4. Q_max self-derivation
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 4. Q_max derivation (qmax_result.json) =="
echo "================================================================"
for f in $(find . -name qmax_result.json -path '*petro*' 2>/dev/null | head -3); do
    echo "-- $f --"
    cat "$f"
    echo
done

# ----------------------------------------------------------------------
# 5. Cointegration JSON
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 5. Cointegration battery (full-sample + yearly) =="
echo "================================================================"
python3 - <<'PYEOF'
import json, glob, os
fs = sorted(glob.glob('**/cointegration.json', recursive=True), key=os.path.getmtime, reverse=True)
fs = [f for f in fs if 'petro' in f.lower()]
if not fs:
    print("NO petroleum cointegration.json found")
    raise SystemExit(0)
f = fs[0]
print(f"file: {f}\n")
d = json.load(open(f))
fs = d['full_sample']
print(f"FULL SAMPLE: hedge_ratio={fs['hedge_ratio']:.4f}  p={fs['coint_pvalue']:.4f}  is_coint={fs['is_cointegrated']}")
n_pass = sum(1 for y in d['yearly'] if y['is_cointegrated'])
print(f"YEARLY pass rate (5%): {n_pass}/{len(d['yearly'])}")
betas = [y['hedge_ratio'] for y in d['yearly']]
print(f"YEARLY beta range: [{min(betas):.4f}, {max(betas):.4f}]")
PYEOF

# ----------------------------------------------------------------------
# 6. Trace canonical pipeline jobs (grep slurm logs for grid rebuild)
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 6. Pipeline job trace (grid rebuild jobs) =="
echo "================================================================"
echo "-- last 20 grid-rebuild lines from slurm/*.out --"
grep -lE 'PETROLEUM GRID REBUILD|alpha_cir median|n_feller_fix' results/slurm/*.out 2>/dev/null \
  | head -5 \
  | while read -r f; do
      echo
      echo "  >>> $f"
      grep -nE 'PETROLEUM GRID|md5|alpha_cir median|sigma_daily|Q_max|n_feller_fix|started|grid_rebuild' "$f" | head -25
    done

# ----------------------------------------------------------------------
# 7. Carry-forward eval — what calibration was actually used
# ----------------------------------------------------------------------
echo
echo "================================================================"
echo "== 7. What did the carry-forward eval actually load? =="
echo "================================================================"
# Find the most recent eval log mentioning calibrations
grep -lE 'load_calibrations|calibrations.json|param_grid.json' results/slurm/*.out 2>/dev/null \
  | xargs -I{} stat -c '%Y {}' {} \
  | sort -nr \
  | head -3 \
  | awk '{print $2}' \
  | while read -r f; do
      echo "  >>> $f"
      grep -nE 'load_calibrations|calibrations.json|param_grid.json' "$f" | head -10
      echo
    done

echo
echo "================================================================"
echo " AUDIT COMPLETE — copy this entire output back to the assistant"
echo " file: results/slurm/petcal_audit_${SLURM_JOB_ID}.out"
echo "================================================================"
