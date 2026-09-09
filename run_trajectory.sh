#!/bin/bash
#SBATCH --job-name=dose_trajectory
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=200000:00:00
#SBATCH --output=trajectory_%j.log
#SBATCH --error=trajectory_%j.err

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
echo "GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Activate environment
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow

export PYTHONPATH=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main:$PYTHONPATH

python /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/medsem-dose-trajectory.py \
    --name dose_flow_v1\
    --is_train \
    --data_root /home/d22001/Dose-Flow/mayo_dataset_2020_Simulated \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --pretrain_ckpt /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/pretrain_output_new_less/pretrain_best_ep009.pth \
    --train_batch_size 16 \
    --num_workers 4 \
    --train_num_steps 200000 \
    --train_lr 2e-4

echo "=== Done ==="
