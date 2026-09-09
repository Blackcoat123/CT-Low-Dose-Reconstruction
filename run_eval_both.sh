#!/bin/bash
#SBATCH --job-name=eval_both
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=eval_both_%j.log
#SBATCH --error=eval_both_%j.err
#
# Score both candidate runs on the held-out archive, single primary config
# (matched noise, default grid schedule) since the four-way matched/independent
# x grid/1-step comparison was already settled on v1: matched and independent
# agree to 0.12 dB for X->100%, and the grid schedule beats 1 step by 1.7 dB.
set -euo pipefail
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"
MEDSAM_CKPT=/home/d22001/Dose-Flow/medsam_vit_b.pth
PRETRAIN_CKPT=$REPO/pretrain_output_new_less/pretrain_best_ep009.pth

for spec in "dose_flow_v2:20000" "dose_flow_v3:12000"; do
    NAME="${spec%%:*}"; EP="${spec##*:}"
    OUT=$REPO/evaluation_results/heldout_${NAME}_ep${EP}
    mkdir -p "$OUT"
    echo ""; echo "############ $NAME ep$EP ############"
    python evaluate_heldout.py \
        --name "$NAME" --epoch "$EP" \
        --data_root /home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched \
        --output_csv "$OUT/matched_stepsgrid.csv" \
        --label "${NAME}_ep${EP}" \
        --pretrain_ckpt "$PRETRAIN_CKPT" --medsam_ckpt "$MEDSAM_CKPT" \
        --max_slices_per_patient 8
done
echo "=== done ==="
