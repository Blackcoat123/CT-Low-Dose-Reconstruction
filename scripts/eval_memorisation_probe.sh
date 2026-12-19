#!/bin/bash
#SBATCH --job-name=eval_doses
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=eval_doses_%j.log
#SBATCH --error=eval_doses_%j.err
#
# v8 @ 120000 (best checkpoint) scored at specific source doses -> 100%, on
#   TRAIN patients   (taken from mayo_dataset_2020_Simulated_v2, the archive v8
#                     trained on; off-grid doses rendered by the same ladder
#                     blend training uses)
#   HELD-OUT patients (the ten patients in no training folder)
# for two dose sets:  grid 5/10/15/25/50  and  off-grid 7/13/33/66.
# Train-vs-held-out at the same dose is the memorisation check.
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
ROOT=/home/d22001/Dose-Flow
cd "$REPO"
echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="

TAG="${TAG:-v8}"; EP="${EP:-120000}"
OUT=$REPO/evaluation_results/doses_${TAG}_ep${EP}
mkdir -p "$OUT"

# Held-out off-grid archive: same simulator as every other held-out set.
if [ ! -d "$ROOT/LDCT_Test_HeldOut_offgrid_matched" ]; then
    echo "--- generating held-out 7/13/33/66 ---"
    "$PY_BIN" simulation_code/make_heldout_testset.py \
        --output_root "$ROOT/LDCT_Test_HeldOut_offgrid" \
        --modes matched --doses 7,13,33,66
fi
if [ ! -d "$ROOT/EvalView_heldout_offgrid" ]; then
    "$PY_BIN" simulation_code/make_eval_view.py \
        --src "$ROOT/LDCT_Test_HeldOut_offgrid_matched" \
        --out "$ROOT/EvalView_heldout_offgrid" --doses 7,13,33,66
fi

for SPEC in train_grid train_offgrid heldout_grid heldout_offgrid; do
    echo ""
    echo "############ $TAG @ $EP   $SPEC ############"
    "$PY_BIN" evaluate_heldout.py \
        --name "dose_flow_${TAG}" --epoch "$EP" \
        --data_root "$ROOT/EvalView_${SPEC}" \
        --output_csv "$OUT/${SPEC}.csv" \
        --label "${TAG}_ep${EP}_${SPEC}" \
        --protocols manifold --directions up --euler_steps 1 \
        --model_dim 48 --base_d_state 16 \
        --pretrain_ckpt "$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth" \
        --medsam_ckpt "$ROOT/medsam_vit_b.pth" \
        --max_slices_per_patient 8 || echo "  ($SPEC failed -- continuing)"
done
echo "=== done: $OUT ==="
