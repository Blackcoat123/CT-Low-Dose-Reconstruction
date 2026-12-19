#!/bin/bash
#SBATCH --job-name=founddiff_eval
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=eval_%j.log
#SBATCH --error=eval_%j.err

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# The submitting shell exports VIRTUAL_ENV=.../envs/Dflow and puts Dflow's bin
# first on PATH; with --export=ALL that leaks in and makes `conda activate`
# a no-op, so the job silently runs against the wrong environment.
unset VIRTUAL_ENV
PY=/home/d22001/miniconda3/envs/founddiff/bin/python

cd /home/d22001/Dose-Flow/FoundDiff
export PYTHONPATH=/home/d22001/Dose-Flow/FoundDiff
export FD_TEST_ROOT=${FD_TEST_ROOT:-/home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched}
export FD_MAX_SLICES=${FD_MAX_SLICES:-0}

echo "python  : $($PY -c 'import sys; print(sys.executable)')"
echo "torch   : $($PY -c 'import torch; print(torch.__version__, torch.cuda.is_available())')"
echo "FD_TEST_ROOT=$FD_TEST_ROOT"
echo "FD_DOSES=[$FD_DOSES]  FD_SLICES_PER_PATIENT=$FD_SLICES_PER_PATIENT  FD_REGIONS=[$FD_REGIONS]"
echo "FD_MAX_SLICES=$FD_MAX_SLICES  FD_WORKERS=$FD_WORKERS  BATCH=${BATCH:-8}  OUT=${OUT_DIR:-results_heldout}"

$PY -u eval_founddiff.py \
    --name FoundDiff \
    --epoch 400 \
    --sampling_timesteps 2 \
    --batch_size ${BATCH:-8} \
    --out_dir ${OUT_DIR:-results_heldout} ${SAVE_NPY:+--save_npy}

echo "=== Done ==="
