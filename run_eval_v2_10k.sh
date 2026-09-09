#!/bin/bash
#SBATCH --job-name=eval_v2_10k
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=eval_v2_10k_%j.log
#SBATCH --error=eval_v2_10k_%j.err
set -euo pipefail
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"
OUT=$REPO/evaluation_results/heldout_dose_flow_v2_ep10000
mkdir -p "$OUT"
python evaluate_heldout.py \
    --name dose_flow_v2 --epoch 10000 \
    --data_root /home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched \
    --output_csv "$OUT/matched_stepsgrid.csv" --label v2_ep10000 \
    --pretrain_ckpt $REPO/pretrain_output_new_less/pretrain_best_ep009.pth \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --max_slices_per_patient 8
