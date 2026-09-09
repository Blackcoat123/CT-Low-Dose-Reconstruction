#!/bin/bash
#SBATCH --job-name=eval_heldout
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=eval_heldout_%j.log
#SBATCH --error=eval_heldout_%j.err
#
# ==============================================================================
# HELD-OUT EVALUATION — every source dose -> 100%
# ==============================================================================
#
# Four configurations, chosen to separate three effects that the previous
# evaluation confounded:
#
#   matched     vs independent   -- how much of the score comes from the
#                                   training archive's shared noise realization
#                                   rather than from denoising
#   grid steps  vs 1 step        -- whether the 19-step Euler chain that the
#                                   default schedule walks for 5%->100% helps
#                                   or simply compounds error
#   model       vs identity      -- printed on every row by evaluate_heldout.py
#
# Patients are the ten that appear in the raw DICOM but in no training folder.
# The previous "in-domain test" used L248/L266/L273/L277/L299/C267/C268/C280/
# C295/C296, every one of which is in the training archive.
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
conda activate Dflow

REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"

CKPT_NAME=${CKPT_NAME:-dose_flow_v1}
EPOCH=${EPOCH:-200000}
MEDSAM_CKPT=${MEDSAM_CKPT:-/home/d22001/Dose-Flow/medsam_vit_b.pth}
PRETRAIN_CKPT=${PRETRAIN_CKPT:-$REPO/pretrain_output_new_less/pretrain_best_ep009.pth}
SLICES=${SLICES:-8}
RESULTS=$REPO/evaluation_results/heldout_${CKPT_NAME}_ep${EPOCH}
mkdir -p "$RESULTS"

for variant in matched independent; do
    for steps in 0 1; do
        tag="${variant}_steps$( [ "$steps" -eq 0 ] && echo grid || echo "$steps" )"
        echo ""
        echo "############ $tag ############"
        python evaluate_heldout.py \
            --name "$CKPT_NAME" \
            --epoch "$EPOCH" \
            --data_root "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${variant}" \
            --output_csv "$RESULTS/${tag}.csv" \
            --label "$tag" \
            --pretrain_ckpt "$PRETRAIN_CKPT" \
            --medsam_ckpt "$MEDSAM_CKPT" \
            --base_d_state 4 \
            --euler_steps "$steps" \
            --max_slices_per_patient "$SLICES"
    done
done

echo ""
echo "=== done -> $RESULTS ==="
