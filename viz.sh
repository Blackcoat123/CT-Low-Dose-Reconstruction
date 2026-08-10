#!/bin/bash
#SBATCH --job-name=viz
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=viz%j.log
#SBATCH --error=viz%j.err

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
echo "GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Activate environment
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow

export PYTHONPATH=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main:$PYTHONPATH

python /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/visualization_code/viz_less.py \
    --data_root /home/d22001/Dose-Flow/mayo_dataset_2020_Simulated \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --output_dir ./visualization_code/pretrain_output_new_less_2 \

echo "=== Done ==="
