#!/bin/bash
#SBATCH --job-name=redcnn_eval
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=rceval_%j.log
#SBATCH --error=rceval_%j.err
# RED-CNN released checkpoint on both held-out archives, all slices, all doses.
unset VIRTUAL_ENV
PY=/home/d22001/miniconda3/envs/founddiff/bin/python
cd /home/d22001/Dose-Flow/RED-CNN
for ARCH in matched independent; do
  RC_TEST_ROOT=/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${ARCH} \
    $PY -u eval_redcnn.py --out_dir results_rc_heldout_${ARCH} --batch_size ${BATCH:-8}
done
echo "=== Done ==="
