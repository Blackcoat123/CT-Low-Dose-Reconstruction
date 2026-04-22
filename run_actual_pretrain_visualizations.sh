#!/usr/bin/env bash
set -euo pipefail

source /DATA/grp9/miniconda3/etc/profile.d/conda.sh
conda activate /DATA/grp9/conda_envs/founddiff

export MPLCONFIGDIR=/tmp/matplotlib
export XDG_CACHE_HOME=/tmp
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

python /DATA/grp9/models/model1/FoundDiff/visualizing.py \
  --data_root /DATA/grp9/dataset \
  --dataset_layout actual_dicom \
  --output_dir /DATA/grp9/models/model1/FoundDiff/pretrain_visualizations_actual_full \
  --feature_mode both \
  --batch_size 10 \
  --num_workers 4
