#!/bin/bash
#SBATCH --job-name=pretrain_less_1
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=pretrain_less_1_%j.log
#SBATCH --error=pretrain_less_1_%j.err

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

python /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/pretrain_less.py \
    --data_root /home/d22001/Dose-Flow/mayo_dataset_2020_Simulated \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --output_dir ./pretrain_output_new_less_1 \
    --epochs 50 \
    --batch_size 64 \
    --init_ckpt /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/pretrain_output_new_less/pretrain_best_ep009.pth\
    --lr 2e-4

echo "=== Done ==="
