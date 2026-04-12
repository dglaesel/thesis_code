#!/bin/bash
# Inspect the actual petroleum grid on HPC. Reports:
# - All 50 grid points with their CIR params
# - Feller condition status for each
# - Which points are at the extremes
# - Compares param_grid.json to the generated yaml configs
# Run on LOGIN NODE.
# Usage: bash scripts/slurm/inspect_petro_grid.sh

set -u
WS_NAME=${WS_NAME:-thesis}
cd "$(ws_find ${WS_NAME})/thesis-empirical"

GRID_JSON="results/historical/petroleum/param_grid.json"
CONFIG_DIR="config/petroleum_qmax_configs"

echo "============================================================"
echo " PETROLEUM GRID INSPECTION — $(date)"
echo "============================================================"

python3 << 'PYEOF'
import json, os, math

grid = json.load(open("results/historical/petroleum/param_grid.json"))
gps = grid["grid_points"]

print(f"\nGrid: {len(gps)} points")
print(f"Metadata: {json.dumps(grid.get('metadata', {}), indent=2)[:500]}")

print(f"\n{'GP':>4s}  {'kappa0':>8s}  {'alpha':>8s}  {'theta':>10s}  {'xi':>8s}  {'H':>8s}  {'2at':>10s}  {'xi2':>10s}  {'Feller':>7s}")
print("-" * 90)

feller_fail = []
for gp in gps:
    idx = gp["idx"]
    k0 = gp["kappa0"]
    a = gp["alpha_cir"]
    th = gp["theta_cir"]
    xi = gp["xi_cir"]
    H = gp["H"]
    two_at = 2 * a * th
    xi2 = xi * xi
    passes = two_at > xi2
    flag = "PASS" if passes else "** FAIL"

    print(f"{idx:>4d}  {k0:>8.3f}  {a:>8.3f}  {th:>10.6f}  {xi:>8.4f}  {H:>8.4f}  {two_at:>10.6f}  {xi2:>10.6f}  {flag}")

    if not passes:
        feller_fail.append(gp)

print()
if feller_fail:
    print(f"FELLER VIOLATIONS: {len(feller_fail)} grid points")
    for gp in feller_fail:
        print(f"  gp_{gp['idx']:03d}: alpha={gp['alpha_cir']:.4f} theta={gp['theta_cir']:.8f} xi={gp['xi_cir']:.6f}")
        print(f"           2*a*t={2*gp['alpha_cir']*gp['theta_cir']:.8f}  xi^2={gp['xi_cir']**2:.8f}")
        print(f"           To fix: need xi < {math.sqrt(2*gp['alpha_cir']*gp['theta_cir']):.6f}")
else:
    print("NO FELLER VIOLATIONS in param_grid.json")

# Compare param_grid.json to yaml configs for the failing points
print()
print("--- YAML CONFIG COMPARISON (failing grid points) ---")
for gp in feller_fail:
    idx = gp["idx"]
    yaml_path = f"config/petroleum_qmax_configs/gp_{idx:03d}.yaml"
    if os.path.exists(yaml_path):
        with open(yaml_path) as f:
            lines = f.readlines()
        in_tier2 = False
        yaml_t2 = {}
        for line in lines:
            if line.strip() == "tier2:":
                in_tier2 = True
                continue
            if in_tier2:
                if line[0] != " ":
                    break
                parts = line.strip().split(":", 1)
                if len(parts) == 2:
                    try:
                        yaml_t2[parts[0].strip()] = float(parts[1].strip())
                    except:
                        pass
        ya = yaml_t2.get("alpha_cir", "?")
        yt = yaml_t2.get("theta", "?")
        yx = yaml_t2.get("xi", "?")
        print(f"\n  gp_{idx:03d}:")
        print(f"    param_grid.json: alpha={gp['alpha_cir']:.6f}  theta={gp['theta_cir']:.8f}  xi={gp['xi_cir']:.6f}")
        print(f"    gp_{idx:03d}.yaml:    alpha={ya}  theta={yt}  xi={yx}")
        if isinstance(ya, float) and isinstance(yt, float) and isinstance(yx, float):
            match = abs(ya - gp['alpha_cir']) < 0.01 and abs(yt - gp['theta_cir']) < 0.0001 and abs(yx - gp['xi_cir']) < 0.001
            print(f"    Match: {'YES' if match else '** MISMATCH **'}")
    else:
        print(f"  gp_{idx:03d}: yaml NOT FOUND at {yaml_path}")

# Also show the parameter distribution
print()
print("--- PARAMETER DISTRIBUTION ---")
import numpy as np
for key in ["kappa0", "alpha_cir", "theta_cir", "xi_cir", "H"]:
    vals = np.array([gp[key] for gp in gps])
    print(f"  {key:>12s}: min={vals.min():.6f}  median={np.median(vals):.6f}  max={vals.max():.6f}")

# Show which grid points are extreme (bottom/top 3 by theta)
print()
print("--- EXTREME THETA GRID POINTS (lowest 5) ---")
by_theta = sorted(gps, key=lambda g: g["theta_cir"])
for gp in by_theta[:5]:
    two_at = 2 * gp["alpha_cir"] * gp["theta_cir"]
    print(f"  gp_{gp['idx']:03d}: theta={gp['theta_cir']:.8f}  alpha={gp['alpha_cir']:.4f}  xi={gp['xi_cir']:.6f}  2at={two_at:.8f}  Feller={'PASS' if two_at > gp['xi_cir']**2 else 'FAIL'}")

PYEOF

echo ""
echo "[inspect] $(date)"
