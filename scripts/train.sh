#!/bin/bash
# ==============================================================================
# v7 = v5's configuration plus the three corrections below.  v5's settings are
# kept verbatim (model_dim 48, base_d_state 16, stride 1,
# displacement velocity loss, bf16, 30000 steps) except for the render mode and
# archive, which change together for the reason given below.
#
# `interpolate` mode, reading mayo_dataset_2020_Simulated_v2 -- NOT the archive
# every previous run used.  Both halves of that matter.
#
#   WHY INTERPOLATE.  Off-grid doses are built by blending the two stored levels
#   bracketing them (35% and 40% to make 37%), so the amplitude is the patient's
#   own rather than a fitted curve's.  This is now safe because the bug that
#   made `render` ignore `matched_probability` is fixed (below).
#
#   WHY THE V2 ARCHIVE.  The old archive's stored ladder is the pre-correction
#   chest simulation, the one fitted against a 25% anchor when the real chest
#   scan was acquired at 10%.  Measured against the physics v5 trained on, its
#   lungs levels are 1.36x too loud at 10% dose and 0.10x -- ten times too
#   QUIET -- at 90%.  The v2 archive's lungs ladder agrees to 1.03-1.08 across
#   the range, and its abdomen ladder is byte-identical to the old one, abdomen
#   never having needed the correction.  Synthesize mode was never exposed to
#   this because it reads only HDCT_npy and 25% and rebuilds the rest, which is
#   why v5 is unaffected -- but any interpolate run on the old archive trains
#   half its data on the wrong noise-versus-dose law.
#
# CORRECTION 1 -- interior states are rendered, not blended.
#   The velocity supervision needs the image at a dose inside each interval.  It
#   built that by blending the two endpoint images by the dose fraction, which
#   was wrong twice over.
#
#   Wrong in noise level: amplitude is convex in dose, so a dose-fraction blend
#   is systematically noisier than its label -- 1.45x at the 95th percentile,
#   2.28x at worst, and on the headline 5% -> 100% path the half-way state was a
#   real 19.6%-dose image labelled 52.5%.  Since the velocity *target* is
#   computed from the true images, the consistent resolution for the model was
#   to read noise off the image and ignore the dose conditioning entirely.
#
#   Wrong in realisation: a blend of source and target literally contains a
#   fraction of the target's own noise field, so part of the answer arrives
#   inside the model's input.  Measured |corr(interior noise, target noise)| on
#   independent items: mean 0.623, max 0.997.
#
#   Both are fixed by having the dataset render the interior at its own dose,
#   through the same `render` the endpoints come from -- for interpolate mode
#   that means blending the two STORED archive levels bracketing it, e.g. 35%
#   and 40% to make 37%.  Measured after the change: noise level within 5% of
#   its label for 92-97% of states (the remainder is the -1024 clip floor, which
#   is a real property of the renderer), and correlation with the target down to
#   mean 0.013.  Costs 1-2 extra renders per item, ~0.14 s of wall time per
#   batch against a 9.2 s step, i.e. hidden.
#
#   An amplitude-weighted blend is retained as a fallback for callers that
#   cannot supply an interior, and is what still positions the interpolated
#   conditioning embedding.
#
# CORRECTION 2b -- two of every three MedSAM passes were discarded.
#   The conditioner produced both `e_a` (MedSAM at 1024x1024) and `e_d` (ViT at
#   224x224) for all three encoded images, but only the source's `e_a` is ever
#   read.  `e_a` is now requested only where it is used: conditioner cost per
#   step falls from 3x(MedSAM+ViT) to 1xMedSAM+3xViT, a 64% cut by token count.
#
# CORRECTION 2 -- dose field cut from 16 Fourier bands to 6.
#   Band 15 completed a cycle every 0.00006 of dose and could only alias.  On the
#   trained v5 field, bands 6-15 held 60.7% of the first layer's Fourier weight
#   energy while every one of them sat at its initialisation value, so the
#   network had neither learned to use them nor learned to suppress them -- they
#   only roughened the output.  Over a 5pp dose interval the field's path length
#   in embedding space was 22.5x the straight-line distance between endpoints,
#   on a manifold whose entire premise is that it is smooth.  Six bands resolve
#   0.0625, just finer than the 5pp grid the data carries.
#
# CORRECTION 3 -- `matched_probability` now works in interpolate mode.
#   The ladder branch of `render` never consulted it, because the archive stores
#   ONE realisation rescaled across every dose and a blend of stored levels can
#   only ever reproduce it.  So an interpolate run trained 100% on the shared
#   realisation that turns dose transfer into a closed-form shrinkage -- the
#   shortcut that collapses the moment noise is drawn independently, as it is in
#   any real repeat acquisition.  Unmatched items now keep the ladder's
#   patient-exact amplitude but get a fresh phase-randomised field, so the
#   source/target noise correlation drops from ~1.0 to 0.004 while the noise
#   LEVEL is preserved to 0.9985.
#
# CORRECTION 4 -- the online dose manifold bank is gone.
#   Three `update` calls and one `manifold_loss` per step, each a Python loop
#   over the batch with per-sample `.item()`, so roughly 110 GPU
#   synchronisations per step -- for outputs nothing read.  `manifold_loss` ran
#   at weight 0 and the dose field, not the bank, served every embedding.  Its
#   buffers also went into every checkpoint with shapes tied to
#   `--available_doses`, the recurring source of load_state_dict mismatches.
#
# Checkpoints now also record the run's own arguments, so a future load does not
# have to guess the architecture from tensor shapes.
# ==============================================================================
#SBATCH --job-name=v7_train        # override with sbatch --job-name
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=190G
#SBATCH --time=3-23:30:00
#SBATCH --output=logs/train_%x_%j.log
#SBATCH --error=logs/train_%x_%j.err

set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="
command -v nvidia-smi >/dev/null 2>&1 && \
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"

REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"

NAME=${NAME:-dose_flow_v8}
STEPS=${STEPS:-120000}
BATCH=${BATCH:-16}
LR=${LR:-2e-4}
HELD_OUT="L004,L049,L077,L116,L145,C002,C027,C067,C111,C135"

# -1 starts from scratch; a chained job finds the newest checkpoint below.
RESUME="${RESUME:--1}"
if [ "${AUTO_RESUME:-1}" = "1" ]; then
    LAST=$(ls "checkpoints/$NAME/sample/"model-*.pt 2>/dev/null \
           | sed 's/.*model-\([0-9]*\)\.pt/\1/' | sort -n | tail -1 || true)
    if [ -n "${LAST:-}" ]; then RESUME=$LAST; fi
fi
echo "=== resume_epoch=$RESUME  target_steps=$STEPS ==="

"$PY_BIN" medsem-dose-trajectory.py \
    --name "$NAME" \
    --is_train \
    --dataset_mode continuous \
    --data_root "${DATA_ROOT:-/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated_v2}" \
    --exclude_patients "$HELD_OUT" \
    --target_full_probability "${TFP:-0.6}" \
    --downward_probability "${DOWNP:-0.25}" \
    --matched_probability "${MATCHED:-0.5}" \
    --render_mode "${RENDER:-interpolate}" \
    --velocity_loss_mode "${VELMODE:-displacement}" \
    --low_dose_probability "${LOWDOSEP:-0.5}" \
    --low_dose_threshold "${LOWDOSET:-0.5}" \
    --dose_field_frequencies "${FIELDFREQ:-6}" \
    --min_dose 0.05 \
    --slice_stride "${STRIDE:-1}" \
    --train_num_steps "$STEPS" \
    --train_batch_size "$BATCH" \
    --model_dim "${MODELDIM:-48}" \
    --num_workers 16 \
    --train_lr "$LR" \
    --resume_epoch "$RESUME" \
    --save_and_sample_every "${SAVE_EVERY:-2500}" \
    --test_every 30000 \
    --log_every 200 \
    --base_d_state "${DSTATE:-16}" \
    --pretrain_ckpt "${PRETRAIN_CKPT:-$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth}" \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --lambda_velocity 1.0 \
    --lambda_l1 "${LL1:-1.0}" \
    --lambda_mse "${LMSE:-1.0}" \
    --lambda_psnr "${LPSNR:-0.0}" \
    --lambda_relmse "${LREL:-0.0}" \
    --amp_dtype "${AMPDTYPE:-bf16}" \
    --ema_decay "${EMA:-0.999}" \
    --lambda_ssim 1.0 \
    --lambda_consistency 0.3 \
    --lambda_dose 0.0 \
    --lambda_anatomy 0.0 \
    --lambda_manifold 0.0 \
    --lambda_order 0.0 \
    --lambda_smooth 0.0
