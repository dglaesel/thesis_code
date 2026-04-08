#!/bin/bash
cd /pfs/work9/workspace/scratch/ma_dglaesel-thesis/thesis-empirical
tar czf results/equities/equities_pretraining_results.tar.gz \
  results/equities/V_MA/15min/ \
  results/equities/V_MA/qmax_result.json \
  results/equities/V_MA/roughness/ \
  2>/dev/null
ls -lh results/equities/equities_pretraining_results.tar.gz
