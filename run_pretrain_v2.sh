#!/bin/bash
#SBATCH --job-name=pretrain_v2
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=192G
#SBATCH --time=5-00:00:00
#SBATCH --output=pretrain_v2_%j.log
#SBATCH --error=pretrain_v2_%j.err
#
# ==============================================================================
# MedSEM PRETRAINING on the corrected archive
# ==============================================================================
#
# WHY pretrain.py AND NOT pretrain_less.py
#   The dose-flow conditioner (src/da_pretrained.py) imports its encoder classes
#   from pretrain.py.  The checkpoint in use until now came from
#   pretrain_less.py, whose classes differ in three ways that change the
#   computation without changing any tensor shape -- so load_state_dict(strict=
#   True) passed silently:
#     ViT input   (x/255 - mean)/std   vs   (x - mean)/std
#     head1       ReLU                 vs   GELU
#     MedSAM      (x - mean)/std       vs   (x*255 - mean)/std
#   Training with pretrain.py removes that whole class of mismatch.
#
# WHAT IS BEING FIXED
#   1. Dataset.  --data_root points at mayo_dataset_2020_Simulated_v2, where the
#      chest half is rebuilt against a 10% anchor rather than 25%.  Chest dose
#      labels come from folder names, so on the old archive every chest label was
#      wrong: its real acquisition sat in the folder named 25%.
#   2. e_a collapse.  --w_variance adds a VICReg variance term.  The previous
#      pretrain.py checkpoint produced an e_a with per-dimension std 4.1e-04 and
#      an abdomen/lungs cosine separation of exactly 0.0000, despite already
#      carrying L_contrastive, l_aux and L_diversity.  None of those penalises
#      collapse directly.
#
# WHAT IS DELIBERATELY LEFT ALONE
#   The dose machinery -- L_consistency, l_dose, L_ed_reg -- is not touched.  On
#   the previous checkpoint it predicts dose to MAE 2.98% with r=+0.996 once the
#   images are windowed as it was trained.  It works; the earlier appearance of
#   failure was a window mismatch in the conditioner, since fixed there.
#
#   The window stays WL=40/WW=400.  The conditioner now re-windows the flow
#   pipeline's -500/3000 images into it, a round trip verified lossless to 0.000
#   percentage points, so the encoder keeps the soft-tissue contrast it was
#   designed around.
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

python pretrain.py \
    --data_root "${DATA_ROOT:-/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated_v2}" \
    --output_dir "${OUT:-$REPO/pretrain_output_v2}" \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
    --epochs "${EPOCHS:-30}" \
    --batch_size "${BATCH:-16}" \
    --lr "${LR:-2e-4}" \
    --max_per_anatomy "${MAXPA:-40000}" \
    --w_variance "${WVAR:-1.0}" \
    --visualize_every 0

echo "=== done: ${OUT:-$REPO/pretrain_output_v2} ==="
