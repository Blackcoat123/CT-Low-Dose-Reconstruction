#!/bin/bash
#SBATCH --job-name=doseflow_eval_all
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=eval_all_%j.log
#SBATCH --error=eval_all_%j.err
#
# =============================================================================
# DOSE-FLOW MODEL — COMPLETE EVALUATION (in-domain + cross-domain)
# =============================================================================
#
# Runs both evaluations with one submission and writes every result as CSV and
# TXT.  Configure the CONFIGURATION block below, then:
#
#     sbatch run_all_eval.sh          # queue on the cluster
#     bash   run_all_eval.sh          # run directly on the current node
#
# Preflight checks run before any GPU work, so a wrong path fails in seconds
# rather than after the job reaches the front of the queue.
#
# Outputs, per domain, under $RESULTS_ROOT/<domain>_<ckpt>_ep<epoch>/ :
#     per_slice_metrics.csv     one row per evaluated slice
#     per_pair_metrics.csv      mean/std per source->target dose pair
#     summary_metrics.csv       one row per protocol
#     evaluation_report.txt     formatted human-readable report
#     evaluation_run.txt        run log
#     console_output.txt        full console transcript
#     plots/                    qualitative panels
#
# Plus a combined roll-up across both domains:
#     $RESULTS_ROOT/combined_summary.csv
#     $RESULTS_ROOT/FINAL_REPORT.txt
# =============================================================================

set -uo pipefail

# ─── CONFIGURATION ───────────────────────────────────────────────────────────
# Repository root on the cluster.
REPO=${REPO:-/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main}

# Trained dose-flow checkpoint: $REPO/checkpoints/$CKPT_NAME/sample/model-$EPOCH.pt
CKPT_NAME=${CKPT_NAME:-dose_flow_v1}
EPOCH=${EPOCH:-200000}

# Frozen encoders.
MEDSAM_CKPT=${MEDSAM_CKPT:-/home/d22001/Dose-Flow/medsam_vit_b.pth}
PRETRAIN_CKPT=${PRETRAIN_CKPT:-$REPO/pretrain_output_new_less/pretrain_best_ep009.pth}

# Test archives written by the simulation scripts.
INDOMAIN_ROOT=${INDOMAIN_ROOT:-$REPO/simulation_code/Mayo_2020/LDCT_Simulated_Test_InDomain}
CROSSDOMAIN_ROOT=${CROSSDOMAIN_ROOT:-$REPO/simulation_code/Mayo_2016/LDCT_Simulated_Test_CrossDomain}

# The dose grid the MODEL WAS TRAINED ON.  This sizes the manifold-bank buffers
# stored inside the checkpoint, so it must match training exactly or the
# checkpoint will not load.  It is NOT the set of doses being scored.
TRAIN_DOSES=${TRAIN_DOSES:-"5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100"}

# Doses present in each test archive.
INDOMAIN_DOSES=${INDOMAIN_DOSES:-"3,11,33,66"}
CROSSDOMAIN_DOSES=${CROSSDOMAIN_DOSES:-"3,5,11,15,25,33,50,66,75"}

# In-domain: leave empty to score every ordered pair (6 pairs).
INDOMAIN_PAIRS=${INDOMAIN_PAIRS:-""}
# Cross-domain: a curated spread; all 36 ordered pairs would be wasteful.
CROSSDOMAIN_PAIRS=${CROSSDOMAIN_PAIRS:-"3-11,3-25,3-50,5-15,5-25,5-50,5-75,11-33,11-66,15-25,15-50,25-50,25-75,33-66,50-75"}

RESULTS_ROOT=${RESULTS_ROOT:-$REPO/evaluation_results}
CONDA_ENV=${CONDA_ENV:-Dflow}
IMAGE_SIZE=${IMAGE_SIZE:-512}
MODEL_DIM=${MODEL_DIM:-32}
NUM_WORKERS=${NUM_WORKERS:-4}
PLOT_LIMIT=${PLOT_LIMIT:-20}
PROTOCOLS=${PROTOCOLS:-oracle,manifold}
# ─────────────────────────────────────────────────────────────────────────────

echo "============================================================================="
echo "  DOSE-FLOW COMPLETE EVALUATION"
echo "============================================================================="
echo "  Job        : ${SLURM_JOB_ID:-local}"
echo "  Host       : $(hostname)"
echo "  Started    : $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Repo       : $REPO"
echo "  Checkpoint : $CKPT_NAME @ step $EPOCH"
echo ""

if command -v nvidia-smi >/dev/null 2>&1; then
    echo "  GPU:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/    /'
    echo ""
fi

# ─── ENVIRONMENT ─────────────────────────────────────────────────────────────
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    # Installing cuda-nvcc into Dflow2 added a conda activation hook that reads
# NVCC_PREPEND_FLAGS without a default, which aborts any script using `set -u`.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" || { echo "ERROR: cannot activate conda env '$CONDA_ENV'"; exit 1; }
    echo "  Conda env  : $CONDA_ENV"
elif [ -f ~/anaconda3/etc/profile.d/conda.sh ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate "$CONDA_ENV" || { echo "ERROR: cannot activate conda env '$CONDA_ENV'"; exit 1; }
    echo "  Conda env  : $CONDA_ENV"
else
    echo "  WARNING: no conda profile found; using the current python."
fi

export PYTHONPATH=$REPO:${PYTHONPATH:-}
cd "$REPO" || { echo "ERROR: cannot cd to REPO=$REPO"; exit 1; }
mkdir -p "$RESULTS_ROOT"

# ─── PREFLIGHT ───────────────────────────────────────────────────────────────
# Every prerequisite is checked before any GPU work begins, so a misconfigured
# path fails immediately instead of after the model has loaded.
echo ""
echo "  ---- Preflight ----"
PREFLIGHT_OK=1
check_path () {   # $1 = description, $2 = path, $3 = f|d
    if [ "$3" = "f" ] && [ -f "$2" ]; then
        echo "    OK      $1"
    elif [ "$3" = "d" ] && [ -d "$2" ]; then
        echo "    OK      $1"
    else
        echo "    MISSING $1"
        echo "            -> $2"
        PREFLIGHT_OK=0
    fi
}

CKPT_PATH="$REPO/checkpoints/$CKPT_NAME/sample/model-$EPOCH.pt"
check_path "dose-flow checkpoint"   "$CKPT_PATH"         f
check_path "MedSAM weights"         "$MEDSAM_CKPT"       f
check_path "Phase-1 pretrain ckpt"  "$PRETRAIN_CKPT"     f
check_path "in-domain archive"      "$INDOMAIN_ROOT"     d
check_path "cross-domain archive"   "$CROSSDOMAIN_ROOT"  d
check_path "evaluator script"       "$REPO/evaluate_dose_model.py" f

python -c "import torch, timm, segment_anything" 2>/dev/null \
    && echo "    OK      python deps (torch, timm, segment_anything)" \
    || { echo "    MISSING python deps (torch / timm / segment_anything)"; PREFLIGHT_OK=0; }

if [ "$PREFLIGHT_OK" -ne 1 ]; then
    echo ""
    echo "  Preflight FAILED. Fix the paths above and resubmit."
    echo "  Available checkpoints under $REPO/checkpoints:"
    ls -1 "$REPO/checkpoints" 2>/dev/null | sed 's/^/    /' || echo "    (no checkpoints directory)"
    exit 1
fi
echo "  Preflight passed."
echo ""

# ─── EVALUATION ──────────────────────────────────────────────────────────────
run_eval () {                      # $1 domain, $2 data root, $3 doses, $4 pairs
    local domain=$1 data_root=$2 doses=$3 pairs=$4
    local out_dir="$RESULTS_ROOT/${domain}_${CKPT_NAME}_ep${EPOCH}"
    mkdir -p "$out_dir"

    echo "-----------------------------------------------------------------------------"
    echo "  EVALUATION: ${domain^^}"
    echo "-----------------------------------------------------------------------------"
    echo "    data   : $data_root"
    echo "    doses  : $doses"
    echo "    pairs  : ${pairs:-<all ordered pairs>}"
    echo "    output : $out_dir"
    echo ""

    local extra=()
    [ -n "$pairs" ] && extra+=(--eval_pairs "$pairs")

    python -u "$REPO/evaluate_dose_model.py" \
        --name "$CKPT_NAME" \
        --epoch "$EPOCH" \
        --domain "$domain" \
        --data_root "$data_root" \
        --output_dir "$out_dir" \
        --available_doses "$TRAIN_DOSES" \
        --test_doses "$doses" \
        "${extra[@]}" \
        --pretrain_ckpt "$PRETRAIN_CKPT" \
        --medsam_ckpt "$MEDSAM_CKPT" \
        --image_size "$IMAGE_SIZE" \
        --model_dim "$MODEL_DIM" \
        --num_workers "$NUM_WORKERS" \
        --protocols "$PROTOCOLS" \
        --plot_limit "$PLOT_LIMIT" \
        --log_every 50 \
        2>&1 | tee "$out_dir/console_output.txt"

    local status=${PIPESTATUS[0]}
    if [ "$status" -eq 0 ]; then
        echo "    ${domain} evaluation OK"
    else
        echo "    ${domain} evaluation FAILED (exit $status) — see $out_dir/console_output.txt"
    fi
    echo ""
    return "$status"
}

IND_STATUS=0
CROSS_STATUS=0
run_eval indomain    "$INDOMAIN_ROOT"    "$INDOMAIN_DOSES"    "$INDOMAIN_PAIRS"    || IND_STATUS=$?
run_eval crossdomain "$CROSSDOMAIN_ROOT" "$CROSSDOMAIN_DOSES" "$CROSSDOMAIN_PAIRS" || CROSS_STATUS=$?

# ─── COMBINED ROLL-UP ────────────────────────────────────────────────────────
# Merges the two summary CSVs and writes a single comparison report, so the
# in-domain and cross-domain numbers can be read side by side.
echo "-----------------------------------------------------------------------------"
echo "  COMBINED SUMMARY"
echo "-----------------------------------------------------------------------------"

python - "$RESULTS_ROOT" "$CKPT_NAME" "$EPOCH" <<'PYEOF'
import csv, sys
from datetime import datetime
from pathlib import Path

results_root, ckpt_name, epoch = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = []
for domain in ("indomain", "crossdomain"):
    path = results_root / f"{domain}_{ckpt_name}_ep{epoch}" / "summary_metrics.csv"
    if path.is_file():
        with open(path) as handle:
            rows.extend(csv.DictReader(handle))
    else:
        print(f"    note: {domain} summary missing ({path})")

if not rows:
    print("    No summaries found; combined roll-up skipped.")
    raise SystemExit(0)

combined = results_root / "combined_summary.csv"
with open(combined, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(f"    wrote {combined}")

def number(row, key):
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return float("nan")

lines = ["=" * 78,
         "  DOSE-FLOW MODEL — FINAL EVALUATION REPORT",
         "=" * 78, "",
         f"  Generated  : {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"  Checkpoint : {ckpt_name} @ step {epoch}", "",
         "-" * 78,
         "  HEADLINE RESULTS",
         "-" * 78,
         f"  {'Domain':>12} | {'Protocol':>9} | {'n':>6} | {'PSNR (dB)':>10} | "
         f"{'SSIM':>8} | {'RMSE':>8}",
         "  " + "-" * 74]
for row in rows:
    lines.append(
        f"  {row.get('domain',''):>12} | {row.get('protocol',''):>9} | "
        f"{row.get('n_slices',''):>6} | {number(row,'psnr_mean'):10.4f} | "
        f"{number(row,'ssim_mean'):8.5f} | {number(row,'rmse_mean'):8.5f}")
lines.append("")

lines += ["-" * 78, "  GENERALISATION GAP", "-" * 78]
for protocol in sorted({r.get("protocol", "") for r in rows}):
    ind = next((r for r in rows if r.get("domain") == "indomain"
                and r.get("protocol") == protocol), None)
    cro = next((r for r in rows if r.get("domain") == "crossdomain"
                and r.get("protocol") == protocol), None)
    if ind and cro:
        lines.append(
            f"  {protocol:>9} | in-domain {number(ind,'psnr_mean'):7.3f} dB -> "
            f"cross-domain {number(cro,'psnr_mean'):7.3f} dB  "
            f"(drop {number(ind,'psnr_mean') - number(cro,'psnr_mean'):+.3f} dB)")
lines.append("")

lines += ["-" * 78, "  ORACLE vs MANIFOLD (cost of the learned dose manifold)", "-" * 78]
for domain in sorted({r.get("domain", "") for r in rows}):
    oracle = next((r for r in rows if r.get("domain") == domain
                   and r.get("protocol") == "oracle"), None)
    manifold = next((r for r in rows if r.get("domain") == domain
                     and r.get("protocol") == "manifold"), None)
    if oracle and manifold:
        lines.append(
            f"  {domain:>12} | oracle {number(oracle,'psnr_mean'):7.3f} dB -> "
            f"manifold {number(manifold,'psnr_mean'):7.3f} dB  "
            f"(cost {number(oracle,'psnr_mean') - number(manifold,'psnr_mean'):+.3f} dB)")
lines.append("")

lines += ["-" * 78, "  GAIN OVER THE UNTRANSFORMED SOURCE", "-" * 78]
for row in rows:
    lines.append(
        f"  {row.get('domain',''):>12} | {row.get('protocol',''):>9} | "
        f"source {number(row,'psnr_source_baseline_mean'):7.3f} dB | "
        f"model gain {number(row,'psnr_gain_over_source_mean'):+7.3f} dB | "
        f"SSIM gain {number(row,'ssim_gain_over_source_mean'):+8.5f}")

lines += ["", "-" * 78, "  OUTPUT FILES", "-" * 78,
          f"  {combined}"]
for domain in ("indomain", "crossdomain"):
    folder = results_root / f"{domain}_{ckpt_name}_ep{epoch}"
    if folder.is_dir():
        for name in ("per_slice_metrics.csv", "per_pair_metrics.csv",
                     "summary_metrics.csv", "evaluation_report.txt"):
            if (folder / name).is_file():
                lines.append(f"  {folder / name}")
lines += ["", "=" * 78, "  END OF REPORT", "=" * 78, ""]

report = results_root / "FINAL_REPORT.txt"
report.write_text("\n".join(lines), encoding="utf-8")
print(f"    wrote {report}")
print()
print("\n".join(lines[:24]))
PYEOF

echo ""
echo "============================================================================="
echo "  Finished : $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Results  : $RESULTS_ROOT"
echo "  in-domain exit=$IND_STATUS   cross-domain exit=$CROSS_STATUS"
echo "============================================================================="
ls -la "$RESULTS_ROOT" 2>/dev/null

if [ "$IND_STATUS" -ne 0 ] || [ "$CROSS_STATUS" -ne 0 ]; then
    exit 1
fi
echo "  ALL EVALUATIONS COMPLETED SUCCESSFULLY"
