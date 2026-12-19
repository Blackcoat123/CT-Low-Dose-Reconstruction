#!/bin/bash
#SBATCH --job-name=eval_sweep
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=eval_sweep_%j.log
#SBATCH --error=eval_sweep_%j.err
#
# Three inference-side levers that cost no training and have NEVER been measured
# on this project.  All of them apply to checkpoints that already exist.
#
# 1. EULER STEP COUNT.  Every evaluation so far ran the default grid schedule,
#    which chains one step per training-grid dose -- NINETEEN steps for
#    7% -> 100%.  The training objective supervises a secant, so a single step
#    is exact for a perfectly fitted model and each extra step compounds its own
#    error.  The multi-step path is also off-distribution in a second way: after
#    the first step it feeds the model `current_ed` taken from the parametric
#    dose field, whereas training always supplied a real encoder embedding.
#    A single step avoids both.
#
# 2. EMA WEIGHTS.  Stored in every checkpoint alongside the raw ones and never
#    scored for v6 or v7.
#
# 3. TTA.  Averaging the 8 dihedral transforms.  Implemented months ago, enabled
#    in none of the eval scripts.  Costs 8x inference, which is why it is only
#    worth it if the gain is real.
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
export PATH="$CONDA_PREFIX/bin:$PATH"
PY_BIN="$CONDA_PREFIX/bin/python"
REPO=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
cd "$REPO"

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="
TAG="${TAG:-v6}"
EP="${EP:-30000}"
OUT=$REPO/evaluation_results/sweep_${TAG}_ep${EP}
mkdir -p "$OUT"

run () {   # name, extra args...
    local name="$1"; shift
    echo ""
    echo "############################################################"
    echo "#  $TAG @ $EP   $name"
    echo "############################################################"
    "$PY_BIN" evaluate_heldout.py \
        --name "dose_flow_${TAG}" --epoch "$EP" \
        --data_root /home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched \
        --output_csv "$OUT/${name}.csv" \
        --label "${TAG}_ep${EP}_${name}" \
        --protocols manifold --directions up \
        --model_dim 48 --base_d_state 16 \
        --pretrain_ckpt "$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth" \
        --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
        --max_slices_per_patient 8 "$@" || echo "  ($name failed -- continuing)"
}

run grid            --euler_steps 0
run euler1          --euler_steps 1
run euler2          --euler_steps 2
run euler4          --euler_steps 4
run euler1_ema      --euler_steps 1 --use_ema
run euler1_tta      --euler_steps 1 --tta

echo ""
echo "=== done: $OUT ==="
