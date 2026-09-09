#!/bin/bash
#SBATCH --job-name=eval_alldose
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=eval_alldose_%j.log
#SBATCH --error=eval_alldose_%j.err
#
# ARBITRARY DOSE -> ARBITRARY DOSE.
#
# Every X->100% number reported so far tests only the task the model is aimed
# at.  "Generalises across dose" is the stronger claim that any ordered pair
# works, so this scores all 36 ascending pairs of the 9 off-grid test doses
# plus the 9 X->100% pairs.
#
# None of 3/7/13/22/37/48/63/77/88 is a multiple of 5, so none is on the
# training grid -- but under --dataset_mode continuous the model never saw a
# grid at all, it saw dose sampled continuously, so every one of these is
# interpolation rather than memorisation.  3% is below the 5% training floor and
# is the one genuine extrapolation probe.
#
# NOTE ON INTERMEDIATE TARGETS: a target below 100% is a noisy image, so the
# best an MSE-trained model can output for it is its conditional mean, which is
# smoother than the target.  Those rows are therefore scored against a moving
# reference and read lower than X->100% by construction.  The identity baseline
# on each row is the honest comparator.
set -euo pipefail
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"
CKPT_NAME=${CKPT_NAME:-dose_flow_v2}
EPOCH=${EPOCH:-20000}
OUT=$REPO/evaluation_results/alldose_${CKPT_NAME}_ep${EPOCH}
mkdir -p "$OUT"
python evaluate_heldout.py \
    --name "$CKPT_NAME" --epoch "$EPOCH" \
    --data_root /home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched \
    --output_csv "$OUT/alldose.csv" --label "${CKPT_NAME}_ep${EPOCH}_alldose" \
    --target_doses "7,13,22,37,48,63,77,88,100" \
    --protocols manifold \
    --pretrain_ckpt $REPO/pretrain_output_new_less/pretrain_best_ep009.pth \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --max_slices_per_patient 4
