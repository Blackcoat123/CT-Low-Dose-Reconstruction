#!/bin/bash
#SBATCH --job-name=best_ckpt
#SBATCH --partition=medium-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200_3g.90gb:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=best_ckpt_%j.log
#SBATCH --error=best_ckpt_%j.err
#
# Find which v8 checkpoint is actually best, then characterise it fully.
#
# WHY A SWEEP AND NOT JUST THE LAST ONE.  Held-out score is not monotone in
# training step on this project: v4 peaked at step 10000 and was 0.153 dB WORSE
# by 70000.  v6 happened to improve all the way to its end, but that is a fact
# about v6, not a rule.  The only way to name a best checkpoint is to score
# several.
#
# PROTOCOL.  One Euler step, which measured best on v6@30000 (+4.099 against
# +3.969 for the 19-step grid) and is also ~19x faster -- the training objective
# supervises a secant, so a single step is the fitted quantity and each extra
# step compounds its own error.  Source doses below the checkpoint's own
# recorded `min_dose` are reported separately rather than averaged into ALL.
#
# STAGE 1 sweeps candidate steps on matched/forward, the headline metric.
# STAGE 2 takes the winner and runs the other three combinations: the
# independent archive (where a shared-realisation shortcut cannot help) and the
# backward direction (which nothing measured until recently and where v6 and v7
# both scored WORSE than identity under independent noise).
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
TAG="${TAG:-v8}"
STEPS_LIST="${STEPS_LIST:-62500 75000 90000 100000 110000 120000}"
OUT=$REPO/evaluation_results/bestckpt_${TAG}
mkdir -p "$OUT"

score () {   # name, epoch, archive, direction, slices
    local name="$1" ep="$2" arch="$3" dir="$4" sl="$5"
    local ck="checkpoints/dose_flow_${TAG}/sample/model-${ep}.pt"
    if [ ! -f "$ck" ]; then echo "  !! no checkpoint at $ep -- skipped"; return 0; fi
    echo ""
    echo "############ $TAG @ $ep  $arch  $dir ############"
    "$PY_BIN" evaluate_heldout.py \
        --name "dose_flow_${TAG}" --epoch "$ep" \
        --data_root "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_${arch}" \
        --output_csv "$OUT/${name}.csv" \
        --label "${TAG}_ep${ep}_${arch}_${dir}" \
        --protocols manifold --directions "$dir" --euler_steps 1 \
        --model_dim 48 --base_d_state 16 \
        --pretrain_ckpt "$REPO/pretrain_output_v2/pretrain_periodic_ep020.pth" \
        --medsam_ckpt /home/d22001/Dose-Flow/medsam_vit_b.pth \
        --max_slices_per_patient "$sl" || echo "  ($name failed -- continuing)"
}

echo "##################### STAGE 1: sweep #####################"
for EP in $STEPS_LIST; do
    score "sweep_ep${EP}_matched_up" "$EP" matched up 8
done

echo ""
echo "##################### STAGE 1 RESULT #####################"
BEST=$("$PY_BIN" - "$OUT" <<'PY'
import csv, sys, glob, os, re
import numpy as np
out=sys.argv[1]; best=(None,-1e9)
rows=[]
for f in sorted(glob.glob(os.path.join(out,"sweep_ep*_matched_up.csv"))):
    ep=int(re.search(r"ep(\d+)",os.path.basename(f)).group(1))
    r=[x for x in csv.DictReader(open(f)) if int(x["source_dose"])>=5]
    if not r: continue
    g=np.mean([float(x["psnr"]) for x in r])-np.mean([float(x["psnr_identity"]) for x in r])
    p=np.mean([float(x["psnr"]) for x in r]); s=np.mean([float(x["ssim"]) for x in r])
    rows.append((ep,p,s,g))
    if g>best[1]: best=(ep,g)
for ep,p,s,g in sorted(rows):
    print(f"  step {ep:7d}:  PSNR={p:7.3f}  SSIM={s:.4f}  gain={g:+.3f} dB", file=sys.stderr)
print(best[0] if best[0] else "")
PY
)
echo "  >>> best step = $BEST"

if [ -n "$BEST" ]; then
    echo ""
    echo "############### STAGE 2: full characterisation of $BEST ###############"
    score "best_matched_up"       "$BEST" matched     up   8
    score "best_independent_up"   "$BEST" independent up   8
    score "best_matched_down"     "$BEST" matched     down 3
    score "best_independent_down" "$BEST" independent down 3
fi

echo ""
echo "=== done: $OUT  (best step $BEST) ==="
