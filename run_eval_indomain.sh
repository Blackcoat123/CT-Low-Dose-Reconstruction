#!/bin/bash
#SBATCH --job-name=eval_indomain
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=eval_indomain_%j.log
#SBATCH --error=eval_indomain_%j.err
#
# ==============================================================================
# IN-DOMAIN EVALUATION — Mayo 2020, off-grid dose levels
# ==============================================================================
#
# Evaluates a trained dose-flow model on the held-out in-domain test archive.
# The test doses (66/33/11/3%) are deliberately NOT multiples of 5, so none of
# them appears in the training grid.  The model must therefore interpolate
# (66/33/11%) and extrapolate below the training floor (3% < 5%), which makes
# this an honest generalisation probe along the dose axis.
#
# Outputs, under $OUTPUT_DIR:
#   per_slice_metrics.csv    one row per evaluated slice
#   per_pair_metrics.csv     mean/std per source->target dose pair
#   summary_metrics.csv      one row per protocol
#   evaluation_report.txt    formatted human-readable report
#   evaluation_run.txt       full run log
#   plots/                   qualitative panels
# ==============================================================================

set -euo pipefail

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
echo ""

# Activate environment
# Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow

REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
export PYTHONPATH=$REPO:$PYTHONPATH
cd "$REPO"

# ── Configuration ─────────────────────────────────────────────────────────────
CKPT_NAME=dose_flow_v1          # checkpoints/<CKPT_NAME>/sample/model-<EPOCH>.pt
EPOCH=200000                    # training step of the checkpoint to evaluate

# In-domain test archive written by simulation_test_indomain.py
DATA_ROOT=$REPO/simulation_code/Mayo_2020/LDCT_Simulated_Test_InDomain

# Off-grid test doses present in that archive.
TEST_DOSES="3,11,33,66"

# The dose grid the MODEL WAS TRAINED ON.  This sizes the manifold-bank buffers
# stored in the checkpoint, so it must match training exactly or the checkpoint
# will not load.  The doses actually scored come from TEST_DOSES above.
TRAIN_DOSES="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100"

MEDSAM_CKPT=/home/d22001/Dose-Flow/medsam_vit_b.pth
PRETRAIN_CKPT=$REPO/pretrain_output_new_less/pretrain_best_ep009.pth

OUTPUT_DIR=$REPO/evaluation_results/indomain_${CKPT_NAME}_ep${EPOCH}
mkdir -p "$OUTPUT_DIR"

echo "Checkpoint : checkpoints/$CKPT_NAME/sample/model-$EPOCH.pt"
echo "Data root  : $DATA_ROOT"
echo "Test doses : $TEST_DOSES"
echo "Output dir : $OUTPUT_DIR"
echo ""

# ── Run ───────────────────────────────────────────────────────────────────────
# --eval_pairs is omitted, so every ordered ascending pair of TEST_DOSES is
# evaluated: 3-11, 3-33, 3-66, 11-33, 11-66, 33-66.
python -u "$REPO/evaluate_dose_model.py" \
    --name "$CKPT_NAME" \
    --epoch "$EPOCH" \
    --domain indomain \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --available_doses "$TRAIN_DOSES" \
    --test_doses "$TEST_DOSES" \
    --pretrain_ckpt "$PRETRAIN_CKPT" \
    --medsam_ckpt "$MEDSAM_CKPT" \
    --image_size 512 \
    --model_dim 32 \
    --num_workers 4 \
    --protocols oracle,manifold \
    --plot_limit 20 \
    --log_every 50 \
    2>&1 | tee "$OUTPUT_DIR/console_output.txt"

echo ""
echo "=== Results written to $OUTPUT_DIR ==="
ls -la "$OUTPUT_DIR"
echo "=== Done ==="
