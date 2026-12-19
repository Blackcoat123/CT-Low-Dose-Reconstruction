#!/bin/bash
#SBATCH --job-name=eval_bnd
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --output=logs/eval_bnd_%j.log
#SBATCH --error=logs/eval_bnd_%j.err
# Score the boundary-only control against v8 at the same step (default 30000),
# held-out matched + independent archives, restoration direction, 8 slices/patient.
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"; export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"; export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main; cd "$REPO"; mkdir -p logs
EP="${EP:-30000}"; OUT=$REPO/evaluation_results/boundary_vs_full_ep${EP}; mkdir -p "$OUT"
for TAG in bnd v8; do for ARCH in matched independent; do
  CK="checkpoints/dose_flow_${TAG}/sample/model-${EP}.pt"; [ -f "$CK" ] || { echo "!! $CK missing"; continue; }
  "$PY_BIN" evaluate_heldout.py --name "dose_flow_${TAG}" --epoch "$EP" \
    --data_root "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${ARCH}" \
    --output_csv "$OUT/${TAG}_${ARCH}_up.csv" --label "${TAG}_ep${EP}_${ARCH}_up" \
    --protocols manifold --directions up --euler_steps 1 --model_dim 48 --base_d_state 16 \
    --pretrain_ckpt "$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth" \
    --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth --max_slices_per_patient 8 \
    || echo "  ($TAG $ARCH failed -- continuing)"
done; done
echo "=== done: $OUT ==="
