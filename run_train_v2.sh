#!/bin/bash
#SBATCH --job-name=dose_flow_v2
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=train_v2_%j.log
#SBATCH --error=train_v2_%j.err
#
# ==============================================================================
# DOSE-FLOW v2 TRAINING
# ==============================================================================
#
# What changed against the v1 run, and why:
#
# CONTINUOUS DOSE (--dataset_mode continuous)
#   v1 read the stored 20-dose grid, in which all 20 doses of a slice share one
#   noise realization (measured cross-dose residual correlation 0.98-0.999).
#   That makes dose transfer a deterministic shrinkage toward the HDCT rather
#   than denoising.  v2 keeps only HDCT_npy and the real 25% column and
#   resynthesises every dose with a fresh realization matched in radial NPS and
#   spatial non-stationarity, at any dose rather than 20 of them.
#
# TARGET BALANCE (--target_full_probability 0.6)
#   Uniform pair sampling over the grid puts ~19% of pairs at a 100% target and
#   ~0.3% on 5%->100% specifically, while inference is almost always X->100%.
#
# HELD-OUT PATIENTS (--exclude_patients)
#   The ten patients the new test archives are built from.  v1's "in-domain
#   test" patients were all in its own training set.
#
# EXPLICIT MSE (--lambda_mse 1)
#   PSNR is -10 log10(MSE); L1 and the global SSIM surrogate do not optimise it
#   directly.
#
# DISPLACEMENT VELOCITY LOSS (--velocity_loss_mode displacement)
#   The v1 velocity target is (end - start)/dd, which grows as 1/dd.  Under
#   continuous dose sampling dd spans ~0.025..0.95, so the squared target spans
#   ~1400x: over two consecutive logged steps of the first v2 attempt the
#   velocity term went from 6x smaller than every other loss combined to 13x
#   larger, purely on which dose gaps got drawn.  Weighting the error by dd makes
#   the term scale-free and equal to the predicted-endpoint error.
#
# The zeroed auxiliary weights are kept at zero deliberately.  The v1 logs show
# the run that enabled them (manifold 0.1, order 0.05, smooth 0.05) reaching
# 41.99 dB on 5%->100% against 46.35 dB for the run with them off, while its
# `order` term sat saturated at -0.9999 and `manifold` never trended down over
# 170k steps.
# ==============================================================================

set -euo pipefail

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="
command -v nvidia-smi >/dev/null 2>&1 && \
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
# `conda activate` does not reliably stick on these compute nodes -- a shell rc
# or SLURM prolog re-activates Dflow, so `which python` can come back as the old
# env.  Dflow has no selective_scan kernel, which would silently drop the model
# onto the reference scan: numerically fine, but 1000-8500x slower at these
# sequence lengths.  Address the interpreter absolutely.
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"

REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"

NAME=${NAME:-dose_flow_v2}
STEPS=${STEPS:-24000}
BATCH=${BATCH:-16}
LR=${LR:-2e-4}
HELD_OUT="L004,L049,L077,L116,L145,C002,C027,C067,C111,C135"

# Chained runs: the wall clock is 24h but a long schedule needs several jobs, and
# a job killed at the limit stops between checkpoints, so the step to resume from
# is not knowable at submit time.  Resolve it here, at job start, from whatever
# is actually on disk.  --train_num_steps is the *total* target and the trainer
# loads `step` from the checkpoint, so every job in the chain takes the same
# value and the last one simply finds the loop already satisfied.
# `|| true` on both lines is load-bearing under `set -euo pipefail`: `ls` exits 2
# when the checkpoint directory does not exist yet (a first run), pipefail
# propagates that out of the command substitution, and the job dies one second
# in with an empty error log.  Likewise a bare `[ -n "$LAST" ] && ...` returns 1
# when LAST is empty, which `set -e` also treats as fatal.
RESUME=-1
if [ "${AUTO_RESUME:-0}" = "1" ]; then
    LAST=$(ls "checkpoints/$NAME/sample/"model-*.pt 2>/dev/null \
           | sed 's/.*model-\([0-9]*\)\.pt/\1/' | sort -n | tail -1 || true)
    if [ -n "${LAST:-}" ]; then RESUME=$LAST; fi
fi
echo "=== resume_epoch=$RESUME  target_steps=$STEPS ==="

"$PY_BIN" medsem-dose-trajectory.py \
    --name "$NAME" \
    --is_train \
    --dataset_mode continuous \
    --data_root /home/d22001/Dose-Flow/mayo_dataset_2020_Simulated \
    --exclude_patients "$HELD_OUT" \
    --target_full_probability 0.6 \
    --matched_probability "${MATCHED:-0.5}" \
    --velocity_loss_mode "${VELMODE:-displacement}" \
    --min_dose 0.05 \
    --slice_stride 2 \
    --train_num_steps "$STEPS" \
    --train_batch_size "$BATCH" \
    --num_workers 16 \
    --train_lr "$LR" \
    --resume_epoch "$RESUME" \
    --save_and_sample_every "${SAVE_EVERY:-5000}" \
    --test_every 0 \
    --log_every 200 \
    --base_d_state 4 \
    --pretrain_ckpt "${PRETRAIN_CKPT:-$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth}" \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --lambda_velocity 1.0 \
    --lambda_l1 "${LL1:-1.0}" \
    --lambda_mse "${LMSE:-1.0}" \
    --lambda_psnr "${LPSNR:-0.0}" \
    --lambda_relmse "${LREL:-0.0}" \
    --amp_dtype "${AMPDTYPE:-bf16}" \
    --lambda_ssim 1.0 \
    --lambda_consistency 0.3 \
    --lambda_dose 0.0 \
    --lambda_anatomy 0.0 \
    --lambda_manifold 0.0 \
    --lambda_order 0.0 \
    --lambda_smooth 0.0

echo "=== done: checkpoints/$NAME ==="
