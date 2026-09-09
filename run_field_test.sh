#!/bin/bash
#SBATCH --job-name=field_test
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=field_test_%j.log
#SBATCH --error=field_test_%j.err
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
PY_BIN="$HOME/miniconda3/envs/Dflow2/bin/python"
cd /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
"$PY_BIN" /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/tools_test_field_unseen.py
