# Signature-Based Stochastic Control — Empirical Study

Companion code for Chapters 7–9 of the thesis.

## Folder structure

```
src/                  core library
  fbm.py                  fBm simulation (Davies–Harte)
  signatures.py           log-signature computation
  policy.py               linear and DNN signature policies, LSTM
  riccati.py              HJB Riccati ODE solver
  phase2_core.py          spread dynamics, features, rollout
  variance_matching.py    H-dependent steepness for Tier 2
  hjb_pairs.py            HJB benchmark for H=½, Tier 1
  risk_overlay.py         Sharpe filter, vol target, VaR budget

scripts/              CLI entry points and analysis
  phase1_tracking.py      Bank et al. (2024) Table 1 reproduction
  phase2_precompute.py    fBm + log-signature precompute
  phase2_train.py         signature policy training
  lstm_train.py           LSTM benchmark training
  historical_grid.py      petroleum grid construction
  historical_bank_evaluate_carryforward.py
                          petroleum carry-forward OOS evaluation

scripts/slurm/        SLURM batch scripts for bwUniCluster 3.0
config/               YAML configurations (default + robustness + petroleum)
tests/                unit tests
data/                 raw and processed market data (HO/RB hourly bars)
```
