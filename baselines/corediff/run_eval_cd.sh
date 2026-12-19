#!/bin/bash
#SBATCH --job-name=corediff_eval
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=cdeval_%j.log
#SBATCH --error=cdeval_%j.err

echo "=== Job $SLURM_JOB_ID on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# submitting shell exports VIRTUAL_ENV=.../Dflow and a Dflow-first PATH; with
# --export=ALL that leaks in and makes conda activate a silent no-op.
unset VIRTUAL_ENV
PY=/home/d22001/miniconda3/envs/founddiff/bin/python
cd /home/d22001/Dose-Flow/CoreDiff

echo "CD_TEST_ROOT=$CD_TEST_ROOT"
echo "CD_DOSES=[$CD_DOSES]  CD_SLICES_PER_PATIENT=$CD_SLICES_PER_PATIENT  OUT=${OUT_DIR}"

$PY -u eval_corediff.py \
  --ckpt /home/d22001/Dose-Flow/CoreDiff/weights/ema_model-150000 \
  --batch_size ${BATCH:-8} \
  --out_dir ${OUT_DIR:-results_corediff} ${SAVE_NPY:+--save_npy}

echo "=== Done ==="
