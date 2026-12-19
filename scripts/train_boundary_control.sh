#!/bin/bash
# Boundary-only control for the paper's pi vs pi_bnd ablation.
#
# Identical to v8 (scripts/train.sh with LOWDOSEP=0.75) in every respect except
# the dose-pair sampler: every pair targets routine dose (TFP=1) and no pair
# runs downward (DOWNP=0).  Compare against checkpoints/dose_flow_v8 at the
# SAME step with scripts/eval_boundary_control.sh.
#
#   ./run_train_boundary.sh            # submits a 30000-step run (~3 days, one B200)
#   STEPS=60000 ./run_train_boundary.sh
cd /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main && mkdir -p logs
NAME=dose_flow_bnd STEPS="${STEPS:-30000}" LOWDOSEP=0.75 TFP=1.0 DOWNP=0.0 AUTO_RESUME=1 \
    sbatch --job-name=bnd_train scripts/train.sh
