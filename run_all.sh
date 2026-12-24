#!/usr/bin/env bash
# Train every variant with and without wind on 5 seeds (30 runs), then evaluate and plot.
# JOBS sets how many runs go in parallel.
set -euo pipefail
JOBS="${JOBS:-2}"
for seed in 0 1 2 3 4; do
  for wind in 0 15; do
    for variant in dqn_no_target dqn double_dqn; do
      echo "--variant $variant --wind $wind --seed $seed"
    done
  done
done | xargs -P "$JOBS" -L 1 python train.py
python evaluate.py
python plot_results.py
