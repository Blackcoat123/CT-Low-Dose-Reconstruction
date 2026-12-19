#!/bin/bash
#SBATCH --job-name=eval_full
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=90G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/eval_full_%j.log
#SBATCH --error=logs/eval_full_%j.err
#
# v8 @ 120000 on EVERY slice of the held-out archives (496 slices x 9 doses),
# matched and independent, with both the deployable `manifold` (parametric
# dose field) and the upper-bound `oracle` (target embedding from the real
# target image) protocols, so that the paper's like-for-like tables no longer
# depend on an 8-slice-per-patient subset.  Also prints wall-clock per item.
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"; export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"; export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main; cd "$REPO"; mkdir -p logs
TAG="${TAG:-v8}"; EP="${EP:-120000}"
OUT=$REPO/evaluation_results/full_${TAG}_ep${EP}; mkdir -p "$OUT"
echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="
for ARCH in matched independent; do
  echo ""; echo "############ $TAG @ $EP  $ARCH  all slices, manifold+oracle ############"
  START=$(date +%s)
  "$PY_BIN" evaluate_heldout.py --name "dose_flow_${TAG}" --epoch "$EP" \
    --data_root "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${ARCH}" \
    --output_csv "$OUT/${ARCH}_up_all.csv" --label "${TAG}_ep${EP}_${ARCH}_up_all" \
    --protocols manifold,oracle --directions up --euler_steps 1 --model_dim 48 --base_d_state 16 \
    --pretrain_ckpt "$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth" \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth --max_slices_per_patient 0 \
    || echo "  ($ARCH failed -- continuing)"
  END=$(date +%s); echo "wall-clock for $ARCH: $((END-START)) s for 496 slices x 9 doses x 2 protocols"
done
echo "=== done: $OUT ==="
