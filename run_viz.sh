#!/bin/bash
#SBATCH --job-name=viz_pretrain
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=viz_pretrain_%j.log
#SBATCH --error=viz_pretrain_%j.err
set -euo pipefail
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow
cd /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
python viz_pretrain_v2.py
