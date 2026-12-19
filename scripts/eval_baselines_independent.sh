#!/bin/bash
#SBATCH --job-name=baselines
#SBATCH --partition=small-b200
#SBATCH --qos=qos_small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:nvidia_b200_1g.45gb:1
#SBATCH --mem=46G
#SBATCH --time=1-12:00:00
#SBATCH --output=/home/d22001/Dose-Flow/logs/baselines_%j.log
#SBATCH --error=/home/d22001/Dose-Flow/logs/baselines_%j.err
#
# Baseline evaluations missing from the paper, run sequentially in one job
# because the cluster allows one job per QOS:
#   1. RED-CNN (released Mayo-2016 weights) on both held-out archives
#   2. CoreDiff on the independent-noise archive (matched already done)
#   3. FoundDiff on the independent-noise archive (matched already done)
set -o pipefail
unset VIRTUAL_ENV
PY=/home/d22001/miniconda3/envs/founddiff/bin/python
echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) ==="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "##### 1. RED-CNN"
cd /home/d22001/Dose-Flow/RED-CNN
for ARCH in matched independent; do
  RC_TEST_ROOT=/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${ARCH} $PY -u eval_redcnn.py --out_dir results_rc_heldout_${ARCH} --batch_size 4 || echo "RED-CNN $ARCH failed"
done

echo "##### 2. CoreDiff, independent archive"
cd /home/d22001/Dose-Flow/CoreDiff
CD_TEST_ROOT=/home/d22001/Dose-Flow/LDCT_Test_HeldOut_independent $PY -u eval_corediff.py \
  --ckpt /home/d22001/Dose-Flow/CoreDiff/weights/ema_model-150000 --batch_size 4 --out_dir results_cd_heldout_independent || echo "CoreDiff failed"

echo "##### 3. FoundDiff, independent archive"
cd /home/d22001/Dose-Flow/FoundDiff
export PYTHONPATH=/home/d22001/Dose-Flow/FoundDiff
FD_TEST_ROOT=/home/d22001/Dose-Flow/LDCT_Test_HeldOut_independent FD_MAX_SLICES=0 $PY -u eval_founddiff.py \
  --name FoundDiff --epoch 400 --sampling_timesteps 2 --batch_size 4 --out_dir results_heldout_independent || echo "FoundDiff failed"
echo "=== Done ==="
