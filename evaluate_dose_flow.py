"""
evaluate_dose_flow.py
=====================
Test-set evaluation for the DoseFlow CT denoising model.

Evaluation design
-----------------
  • Source doses : 5, 15, 25, 35, 45, 55, 65, 75, 85, 95  (all → 100% HDCT)
  • Anatomies    : abdomen  /  lungs
  • Metrics      : PSNR, SSIM, MAE, MSE, RMSE
  • CT windows   : Full (W3000/L-500)  |  Soft Tissue (W400/L40)  |  Lung (W1500/L-600)
  • Complete test dataset (use --slice_stride N to subsample)

Outputs
-------
  per_sample_results.csv     – one row per sample with all metrics × windows
  summary.json               – per-anatomy and per-dose aggregates
  plots/                     – box, bar, line, grouped-bar, heatmap, violin figures
  qualitative/               – multi-window image grids  (5 columns × 3 windows)
  sample_images/             – per-sample windowed saves
  latex/                     – LaTeX tables

Usage
-----
  cd /bio/Denoising_Flow/CT-Low-Dose-Reconstruction-main
  /bio/miniconda3/envs/Dflow/bin/python evaluate_dose_flow.py \\
      --name dose_flow_v1 --epoch 50000 \\
      --data_root /bio/Denoising_Flow/mayo_dataset_2020_Simulated \\
      --pretrain_ckpt pretrain_output_balanced_5more/pretrain_best_ep005.pth \\
      --medsam_ckpt /bio/Denoising_Flow/medsam_vit_b.pth \\
      --slice_stride 5           # use every 5th slice (practical for full dataset)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as sk_ssim
from torch import amp
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from data.dose_trajectory_dataset import DoseTrajectoryDataset, parse_available_doses
from src.da_conditioning import build_conditioner
from src.dose_flow_pipeline import DoseFlowPipeline
from src.dose_trajectory_backbone import DoseConditionedUNet

warnings.filterwarnings("ignore", category=UserWarning)


# ═══════════════════════════════════════════════════════════
# CT WINDOWS
# ═══════════════════════════════════════════════════════════

# Training normalisation: CTWindowNormalizer(level=-500, width=3000)
#   pixel = clip( (HU − (−2000)) / 3000 , 0, 1 )
TRAIN_LOWER = -2000.0
TRAIN_UPPER =  1000.0

CT_WINDOWS = {
    "full":        {"level": -500, "width": 3000, "label": "Full (W3000/L$-$500)"},
    "soft_tissue": {"level":   40, "width":  400, "label": "Soft Tissue (W400/L40)"},
    "lung":        {"level": -600, "width": 1500, "label": "Lung (W1500/L$-$600)"},
}
EVAL_WINDOWS = list(CT_WINDOWS.keys())   # ["full", "soft_tissue", "lung"]

METRIC_NAMES  = ["psnr", "ssim", "mae", "mse", "rmse"]
METRIC_LABELS = {
    "psnr": "PSNR (dB)", "ssim": "SSIM",
    "mae":  "MAE",       "mse":  "MSE",   "rmse": "RMSE",
}

# Source dose levels we evaluate (all target HDCT = 100%)
SOURCE_DOSES = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]

ANATOMY_COLORS = {"abdomen": "#2166AC", "lungs": "#D6604D"}
DOSE_CMAP      = plt.get_cmap("plasma")


def dose_color(src_pct: int) -> tuple:
    idx = SOURCE_DOSES.index(src_pct) if src_pct in SOURCE_DOSES else 0
    return DOSE_CMAP(idx / max(len(SOURCE_DOSES) - 1, 1))


# ═══════════════════════════════════════════════════════════
# WINDOWING
# ═══════════════════════════════════════════════════════════

def apply_window(img: np.ndarray, level: float, width: float) -> np.ndarray:
    """Training-normalised [0,1] image → CT-windowed [0,1]."""
    hu = img * (TRAIN_UPPER - TRAIN_LOWER) + TRAIN_LOWER
    lo, hi = level - width / 2.0, level + width / 2.0
    return np.clip((hu - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


# ═══════════════════════════════════════════════════════════
# METRICS
# ═══════════════════════════════════════════════════════════

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    """PSNR / SSIM / MAE / MSE / RMSE for float32 2-D arrays in [0,1].

    SSIM uses the standard local 11x11 Gaussian-weighted window (sigma=1.5,
    Wang et al. 2004 / MATLAB ssim.m convention) via skimage, not a single
    whole-image statistic -- a whole-image SSIM is dominated by uniform
    background and cannot detect localized structural mismatches.
    """
    diff = pred.astype(np.float64) - target.astype(np.float64)
    mse  = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae  = float(np.mean(np.abs(diff)))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-12)))

    ssim = float(sk_ssim(
        target.astype(np.float64), pred.astype(np.float64),
        data_range=1.0, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, win_size=11,
    ))

    return {"psnr": psnr, "ssim": ssim, "mae": mae, "mse": mse, "rmse": rmse}


def windowed_metrics(pred_n: np.ndarray, tgt_n: np.ndarray) -> Dict[str, float]:
    """Metrics for every EVAL_WINDOWS entry; keys = '<window>_<metric>'."""
    out: Dict[str, float] = {}
    for wname in EVAL_WINDOWS:
        wp = CT_WINDOWS[wname]
        for k, v in compute_metrics(
            apply_window(pred_n, wp["level"], wp["width"]),
            apply_window(tgt_n,  wp["level"], wp["width"]),
        ).items():
            out[f"{wname}_{k}"] = v
    return out


# ═══════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(pipeline, batch, use_amp: bool) -> torch.Tensor:
    """Encode target dose embedding, then multi-step flow prediction."""
    with amp.autocast("cuda", enabled=use_amp):
        target_ed = pipeline._encode_no_grad(batch["target"]).ed
        pred = pipeline.predict(
            batch["source"],
            batch["source_dose"],
            batch["target_dose"],
            target_ed=target_ed,
            anatomy_label=batch["anatomy_label"],
        )
    return pred.clamp(0.0, 1.0)


def str_val(v) -> str:
    return v[0] if isinstance(v, (list, tuple)) else str(v)


# ═══════════════════════════════════════════════════════════
# MATPLOTLIB RC  (TMI publication style)
# ═══════════════════════════════════════════════════════════

RC = {
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":  "stix",
    "font.size":          9,
    "axes.titlesize":     9,
    "axes.labelsize":     9,
    "xtick.labelsize":    8,
    "ytick.labelsize":    8,
    "legend.fontsize":    8,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.03,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.linewidth":    0.35,
    "grid.alpha":        0.45,
    "grid.color":        "#aaaaaa",
}

SINGLE_COL_W = 3.45   # inches — IEEE single-column
DOUBLE_COL_W = 7.16   # inches — IEEE double-column


def _show(ax, img, cmap="gray", vmin=0, vmax=1):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="nearest", aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ═══════════════════════════════════════════════════════════
# PLOT 1: Box plots  — per group  (anatomy or dose)
# ═══════════════════════════════════════════════════════════

def plot_boxplots(
    df: pd.DataFrame, out_dir: str,
    group_col: str, window: str, tag: str
) -> None:
    """5-panel box plot (one per metric) grouped by group_col."""
    if df.empty:
        return
    groups = sorted(df[group_col].unique(),
                    key=lambda g: int(g) if str(g).isdigit() else g)
    if group_col == "anatomy":
        colors = [ANATOMY_COLORS.get(g, "#607D8B") for g in groups]
    else:
        colors = [dose_color(int(g)) for g in groups]

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 5, figsize=(DOUBLE_COL_W + 2, 3.4))
        for ax, metric in zip(axes, METRIC_NAMES):
            col  = f"{window}_{metric}"
            data = [df.loc[df[group_col] == g, col].dropna().values for g in groups]
            bp   = ax.boxplot(
                data, patch_artist=True, showfliers=True,
                flierprops=dict(marker=".", markersize=1.8, alpha=0.30),
                medianprops=dict(color="black", linewidth=1.1),
                whiskerprops=dict(linewidth=0.7),
                capprops=dict(linewidth=0.7),
                boxprops=dict(linewidth=0.7),
            )
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(0.70)
            ax.set_xticks(range(1, len(groups) + 1))
            ax.set_xticklabels(
                [f"{g}%" if str(g).isdigit() else str(g) for g in groups],
                rotation=40, ha="right",
            )
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(CT_WINDOWS[window]["label"], fontsize=8, pad=3)

        fig.tight_layout(pad=0.4)
        base = os.path.join(out_dir, f"box_{tag}_{window}")
        fig.savefig(base + ".png"); fig.savefig(base + ".pdf")
        plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 2: Bar plots  (mean ± std)
# ═══════════════════════════════════════════════════════════

def plot_bars(
    df: pd.DataFrame, out_dir: str,
    group_col: str, window: str, tag: str
) -> None:
    if df.empty:
        return
    groups = sorted(df[group_col].unique(),
                    key=lambda g: int(g) if str(g).isdigit() else g)
    if group_col == "anatomy":
        colors = [ANATOMY_COLORS.get(g, "#607D8B") for g in groups]
    else:
        colors = [dose_color(int(g)) for g in groups]
    x = np.arange(len(groups))

    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 5, figsize=(DOUBLE_COL_W + 2, 3.4))
        for ax, metric in zip(axes, METRIC_NAMES):
            col   = f"{window}_{metric}"
            means = [df.loc[df[group_col] == g, col].mean() for g in groups]
            stds  = [df.loc[df[group_col] == g, col].std()  for g in groups]
            ax.bar(x, means, yerr=stds, width=0.55, capsize=3,
                   color=colors, alpha=0.78, linewidth=0.7, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels(
                [f"{g}%" if str(g).isdigit() else str(g) for g in groups],
                rotation=40, ha="right",
            )
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_title(CT_WINDOWS[window]["label"], fontsize=8, pad=3)

        fig.tight_layout(pad=0.4)
        base = os.path.join(out_dir, f"bar_{tag}_{window}")
        fig.savefig(base + ".png"); fig.savefig(base + ".pdf")
        plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 3: Line plot  —  metric vs. source dose, one line per anatomy
# ═══════════════════════════════════════════════════════════

def plot_dose_curves(df: pd.DataFrame, out_dir: str, window: str) -> None:
    """Key TMI figure: PSNR/SSIM vs source dose % for each anatomy."""
    if df.empty:
        return
    anatomies = sorted(df["anatomy"].unique())
    doses     = sorted(df["source_pct"].unique())
    markers   = {"abdomen": "o", "lungs": "s"}

    with plt.rc_context(RC):
        for metric in ["psnr", "ssim", "rmse"]:
            col = f"{window}_{metric}"
            fig, ax = plt.subplots(figsize=(SINGLE_COL_W, 2.6))
            for anat in anatomies:
                sub   = df[df["anatomy"] == anat]
                means = [sub.loc[sub["source_pct"] == d, col].mean() for d in doses]
                stds  = [sub.loc[sub["source_pct"] == d, col].std()  for d in doses]
                means = np.asarray(means, dtype=float)
                stds  = np.asarray(stds,  dtype=float)
                ax.plot(doses, means,
                        color=ANATOMY_COLORS.get(anat, "#607D8B"),
                        marker=markers.get(anat, "^"),
                        markersize=4, label=anat, linewidth=1.3)
                ax.fill_between(doses, means - stds, means + stds,
                                color=ANATOMY_COLORS.get(anat, "#607D8B"),
                                alpha=0.14)
            ax.set_xlabel("Source Dose (%)")
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_xticks(doses)
            ax.set_xticklabels([f"{d}" for d in doses], rotation=45, ha="right")
            ax.legend(frameon=False, loc="lower right" if metric != "rmse" else "upper right")
            ax.set_title(CT_WINDOWS[window]["label"], fontsize=8, pad=3)
            fig.tight_layout(pad=0.4)
            base = os.path.join(out_dir, f"curve_dose_{window}_{metric}")
            fig.savefig(base + ".png"); fig.savefig(base + ".pdf")
            plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 4: Grouped bars — dose × anatomy for each metric
# ═══════════════════════════════════════════════════════════

def plot_grouped_bars(df: pd.DataFrame, out_dir: str, window: str) -> None:
    """x = source dose, groups = anatomy — for PSNR, SSIM, RMSE."""
    if df.empty:
        return
    anatomies = sorted(df["anatomy"].unique())
    doses     = sorted(df["source_pct"].unique())
    x = np.arange(len(doses))
    width = 0.35 if len(anatomies) == 2 else 0.6 / max(len(anatomies), 1)

    with plt.rc_context(RC):
        for metric in ["psnr", "ssim", "rmse"]:
            col = f"{window}_{metric}"
            fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 3.0))
            for oi, anat in enumerate(anatomies):
                shift = (oi - (len(anatomies) - 1) / 2.0) * width
                means = [df.loc[(df["anatomy"] == anat) & (df["source_pct"] == d), col].mean()
                         for d in doses]
                stds  = [df.loc[(df["anatomy"] == anat) & (df["source_pct"] == d), col].std()
                         for d in doses]
                ax.bar(x + shift, means, width=width, yerr=stds, capsize=2.5,
                       label=anat,
                       color=ANATOMY_COLORS.get(anat, "#607D8B"),
                       alpha=0.78, linewidth=0.6, edgecolor="black")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{d}%" for d in doses], rotation=40, ha="right")
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_xlabel("Source Dose (%)")
            ax.set_title(f"{CT_WINDOWS[window]['label']} — {METRIC_LABELS[metric]}", fontsize=9)
            ax.legend(frameon=False)
            fig.tight_layout(pad=0.4)
            base = os.path.join(out_dir, f"grouped_{window}_{metric}")
            fig.savefig(base + ".png"); fig.savefig(base + ".pdf")
            plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 5: PSNR heat-map anatomy × dose  (one cell per combination)
# ═══════════════════════════════════════════════════════════

def plot_heatmap(df: pd.DataFrame, out_dir: str, window: str) -> None:
    for metric in ["psnr", "ssim"]:
        col = f"{window}_{metric}"
        if col not in df.columns or df.empty:
            continue
        pivot = df.pivot_table(values=col, index="anatomy",
                               columns="source_pct", aggfunc="mean")
        if pivot.empty:
            continue
        with plt.rc_context(RC):
            fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 1.8))
            cmap = "viridis" if metric == "psnr" else "magma"
            im   = ax.imshow(pivot.values, aspect="auto", cmap=cmap,
                             interpolation="nearest")
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([f"{c}%" for c in pivot.columns],
                               rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=8)
            ax.set_xlabel("Source Dose (%)")
            ax.set_title(
                f"{METRIC_LABELS[metric]} — {CT_WINDOWS[window]['label']}",
                fontsize=8, pad=3,
            )
            # annotate cells
            for r in range(pivot.shape[0]):
                for c in range(pivot.shape[1]):
                    v = pivot.values[r, c]
                    if not np.isnan(v):
                        txt = f"{v:.2f}" if metric == "psnr" else f"{v:.3f}"
                        ax.text(c, r, txt, ha="center", va="center",
                                fontsize=6.5,
                                color="white" if v < pivot.values.mean() else "black")
            plt.colorbar(im, ax=ax, fraction=0.035, pad=0.03,
                         label=METRIC_LABELS[metric])
            fig.tight_layout(pad=0.4)
            base = os.path.join(out_dir, f"heatmap_{window}_{metric}")
            fig.savefig(base + ".png"); fig.savefig(base + ".pdf")
            plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 6: Per-patient violin
# ═══════════════════════════════════════════════════════════

def plot_patient_violin(df: pd.DataFrame, out_dir: str, window: str) -> None:
    col = f"{window}_psnr"
    if col not in df.columns or df.empty:
        return
    counts = df.groupby("patient_id")[col].count().sort_values(ascending=False)
    top_n  = min(24, len(counts))
    pids   = counts.index[:top_n].tolist()
    data   = [df.loc[df["patient_id"] == p, col].dropna().values for p in pids]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(max(7, top_n * 0.55 + 2.0), 4.0))
        vp = ax.violinplot(data, positions=range(len(pids)),
                           showmedians=True, showextrema=True)
        anat_of = {p: df.loc[df["patient_id"] == p, "anatomy"].iloc[0]
                   for p in pids}
        for pi, body in enumerate(vp["bodies"]):
            body.set_facecolor(ANATOMY_COLORS.get(anat_of[pids[pi]], "#607D8B"))
            body.set_alpha(0.55)
        ax.set_xticks(range(len(pids)))
        ax.set_xticklabels(pids, rotation=55, ha="right", fontsize=6)
        ax.set_ylabel(METRIC_LABELS["psnr"])
        ax.set_title(f"Per-patient PSNR — {CT_WINDOWS[window]['label']}", fontsize=9)
        # legend
        import matplotlib.patches as mpatches
        handles = [mpatches.Patch(color=c, alpha=0.7, label=a)
                   for a, c in ANATOMY_COLORS.items()]
        ax.legend(handles=handles, frameon=False)
        fig.tight_layout(pad=0.4)
        fig.savefig(os.path.join(out_dir, f"violin_patient_{window}.png"), dpi=300)
        plt.close(fig)


# ═══════════════════════════════════════════════════════════
# PLOT 7: Qualitative grid  (5 cols × n_win rows per sample)
# ═══════════════════════════════════════════════════════════

def plot_qual_grid(
    records: List[Dict], out_path: str, title: str = ""
) -> None:
    """
    Columns: Low-dose Input | HDCT Target | Predicted | |Error|×5 | Pred − Input
    Rows:    one block of 3 windows per sample
    """
    if not records:
        return
    n_rows = len(records)
    n_win  = len(EVAL_WINDOWS)
    n_cols = 5
    col_labels = ["Low-dose Input", "HDCT Target", "Predicted",
                  "|Error| ×5", "Pred − Input"]

    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            n_rows * n_win, n_cols,
            figsize=(n_cols * 1.6, n_rows * n_win * 1.55),
            gridspec_kw={"wspace": 0.025, "hspace": 0.035},
        )
        axes = np.array(axes).reshape(n_rows * n_win, n_cols)

        for ri, rec in enumerate(records):
            src_n = rec["source_n"].squeeze()
            tgt_n = rec["target_n"].squeeze()
            prd_n = rec["pred_n"].squeeze()

            for wi, wname in enumerate(EVAL_WINDOWS):
                wp  = CT_WINDOWS[wname]
                src = apply_window(src_n, wp["level"], wp["width"])
                tgt = apply_window(tgt_n, wp["level"], wp["width"])
                prd = apply_window(prd_n, wp["level"], wp["width"])
                err = np.clip(np.abs(prd - tgt) * 5.0, 0.0, 1.0)
                dif = prd - src
                vd  = max(float(np.abs(dif).max()), 1e-6)

                row = ri * n_win + wi
                _show(axes[row, 0], src)
                _show(axes[row, 1], tgt)
                _show(axes[row, 2], prd)
                _show(axes[row, 3], err, cmap="hot")
                _show(axes[row, 4], dif, cmap="coolwarm", vmin=-vd, vmax=vd)
                axes[row, 0].set_ylabel(
                    CT_WINDOWS[wname]["label"].replace("$-$", "−"),
                    fontsize=6.5, labelpad=2
                )

            # column titles on very first window row only
            if ri == 0:
                for c, lbl in enumerate(col_labels):
                    axes[0, c].set_title(lbl, fontsize=8, pad=3)

            # annotation
            psnr_v = rec.get("full_psnr", float("nan"))
            ssim_v = rec.get("full_ssim", float("nan"))
            ann = (f"{rec.get('anatomy','')} | {rec.get('patient_id','')} | "
                   f"src={rec.get('source_pct','')}%→100%  "
                   f"PSNR={psnr_v:.2f} dB  SSIM={ssim_v:.4f}")
            axes[ri * n_win, 0].annotate(
                ann, xy=(0, 1.05), xycoords="axes fraction",
                fontsize=6.2, color="#333333", ha="left",
            )

        if title:
            fig.suptitle(title, fontsize=9, y=1.001)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300)
        plt.close(fig)


# ═══════════════════════════════════════════════════════════
# LATEX TABLE
# ═══════════════════════════════════════════════════════════

def to_latex(
    df_raw: pd.DataFrame, group_col: str,
    metric_cols: List[str], caption: str, label: str,
    sort_numeric: bool = False,
) -> str:
    groups = sorted(df_raw[group_col].unique(),
                    key=lambda g: int(g) if sort_numeric and str(g).isdigit() else g)
    header = " & ".join([""] + [c.replace("_", r"\_") for c in metric_cols])
    lines  = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{l" + "c" * len(metric_cols) + "}",
        r"\toprule", header + r" \\", r"\midrule",
    ]
    for g in groups:
        sub  = df_raw[df_raw[group_col] == g]
        row  = [f"{g}\\%" if sort_numeric and str(g).isdigit() else str(g)]
        for col in metric_cols:
            m = sub[col].mean() if col in sub.columns else float("nan")
            s = sub[col].std()  if col in sub.columns else float("nan")
            if np.isnan(m):
                row.append("—")
            elif "psnr" in col:
                row.append(f"${m:.2f}\\!\\pm\\!{s:.2f}$")
            elif "ssim" in col:
                row.append(f"${m:.4f}\\!\\pm\\!{s:.4f}$")
            else:
                row.append(f"${m:.5f}\\!\\pm\\!{s:.5f}$")
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_latex(df: pd.DataFrame, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for window in EVAL_WINDOWS:
        cols = [f"{window}_{m}" for m in ["psnr", "ssim", "mae", "rmse"]]
        cap_win = CT_WINDOWS[window]["label"].replace("$-$", "-")

        # anatomy table
        with open(os.path.join(out_dir, f"anatomy_{window}.tex"), "w") as f:
            f.write(to_latex(df, "anatomy", cols,
                             caption=f"Anatomy-wise metrics ({cap_win}, mean $\\pm$ std).",
                             label=f"tab:anatomy:{window}"))

        # source-dose table
        with open(os.path.join(out_dir, f"dose_{window}.tex"), "w") as f:
            f.write(to_latex(df, "source_pct", cols,
                             caption=f"Source-dose metrics ({cap_win}, all \\% $\\to$ HDCT, mean $\\pm$ std).",
                             label=f"tab:dose:{window}",
                             sort_numeric=True))


# ═══════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════

def build_eval_pairs() -> str:
    """5-100, 15-100, … , 95-100"""
    return ",".join(f"{d}-100" for d in SOURCE_DOSES)


def make_loader(
    data_root: str, available_doses: str, pairs: str,
    max_groups: Optional[int], slice_stride: int, num_workers: int
) -> DataLoader:
    ds = DoseTrajectoryDataset(
        phase="test",
        data_root=data_root,
        available_doses=available_doses,
        fixed_pairs=pairs,
        include_midpoint=False,
        slice_stride=slice_stride,
        max_items=max_groups,
    )
    print(f"     {len(ds):,} items  (stride={slice_stride}  max_groups={max_groups or 'all'})")
    return DataLoader(
        ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )


def prep(batch: Dict, device: torch.device, image_size: int) -> Dict:
    out: Dict = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            t = v.to(device)
            if k in {"source", "target", "mid"} and t.ndim == 4 and t.shape[-1] != image_size:
                t = F.interpolate(t, size=(image_size, image_size),
                                  mode="bilinear", align_corners=False)
            out[k] = t
        else:
            out[k] = v
    return out


# ═══════════════════════════════════════════════════════════
# EVALUATION LOOP
# ═══════════════════════════════════════════════════════════

def run_eval(
    pipeline, loader: DataLoader, device: torch.device,
    use_amp: bool, image_size: int,
    qual_pool: List[Dict], max_qual: int, qual_every: int,
) -> List[Dict]:
    pipeline.eval()
    rows: List[Dict] = []

    for idx, batch in enumerate(tqdm(loader, desc="  inference", leave=False, dynamic_ncols=True)):
        batch   = prep(batch, device, image_size)
        pred    = run_inference(pipeline, batch, use_amp)
        src_n   = batch["source"].cpu().float().numpy().squeeze()
        tgt_n   = batch["target"].cpu().float().numpy().squeeze()
        prd_n   = pred.cpu().float().numpy().squeeze()

        src_pct  = int(round(float(batch["source_dose"].item()) * 100))
        tgt_pct  = int(round(float(batch["target_dose"].item()) * 100))
        anat     = str_val(batch["anatomy_name"])
        pid      = str_val(batch["patient_id"])
        slc      = str_val(batch["slice_name"])

        m = windowed_metrics(prd_n, tgt_n)
        row = {
            "anatomy": anat, "patient_id": pid, "slice_name": slc,
            "source_pct": src_pct, "target_pct": tgt_pct,
        }
        row.update(m)
        rows.append(row)

        if len(qual_pool) < max_qual and idx % qual_every == 0:
            qual_pool.append({
                "anatomy": anat, "patient_id": pid, "slice_name": slc,
                "source_pct": src_pct,
                "source_n": src_n, "target_n": tgt_n, "pred_n": prd_n,
                **m,
            })

    return rows


# ═══════════════════════════════════════════════════════════
# ARGS
# ═══════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser("DoseFlow evaluation — anatomy-wise and dose-wise")
    p.add_argument("--name",   required=True, help="Checkpoint folder under checkpoints/")
    p.add_argument("--epoch",  type=int, required=True, help="Checkpoint step to load")
    p.add_argument("--data_root",
                   default="/bio/Denoising_Flow/mayo_dataset_2020_Simulated")
    p.add_argument("--pretrain_ckpt",
                   default="pretrain_output_balanced_5more/pretrain_best_ep005.pth")
    p.add_argument("--medsam_ckpt",
                   default="/bio/Denoising_Flow/medsam_vit_b.pth")
    p.add_argument("--available_doses",
                   default="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100")
    p.add_argument("--image_size",  type=int, default=512)
    p.add_argument("--model_dim",   type=int, default=32)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--slice_stride", type=int, default=1,
                   help="Use every Nth slice (1 = all slices, 5 = every 5th). "
                        "Recommended: 5 for a practical full-dataset run.")
    p.add_argument("--max_groups", type=int, default=None,
                   help="Cap on patient-slice groups (None = all)")
    p.add_argument("--out_dir", default=None,
                   help="Output dir (default: eval_results/<name>/step<epoch>/)")
    p.add_argument("--qual_rows",  type=int, default=4,
                   help="Rows per anatomy in qualitative grids")
    p.add_argument("--qual_every", type=int, default=100,
                   help="Save 1 qualitative sample every N items")
    p.add_argument("--disable_amp", action="store_true")
    p.add_argument("--manifold_momentum", type=float, default=0.05)
    return p.parse_args()


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.disable_amp

    # resolve relative paths from repo root
    for attr in ("pretrain_ckpt", "medsam_ckpt"):
        v = getattr(args, attr)
        if not os.path.isabs(v):
            setattr(args, attr, str(ROOT / v))

    out_dir  = args.out_dir or os.path.join("eval_results", args.name, f"step{args.epoch}")
    dirs     = {k: os.path.join(out_dir, k)
                for k in ("plots", "qualitative", "sample_images", "latex")}
    os.makedirs(out_dir, exist_ok=True)
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"  DoseFlow Evaluation  |  checkpoint step {args.epoch}  |  {device}")
    print(f"  Dataset:  {args.data_root}")
    print(f"  Output:   {out_dir}")
    print(f"{'='*62}\n")

    # ── 1. Build model ────────────────────────────────────────
    print("[1/5] Loading model …")
    conditioner = build_conditioner(
        "medsem",
        pretrain_ckpt=args.pretrain_ckpt,
        medsam_ckpt=args.medsam_ckpt,
    )
    model = DoseConditionedUNet(
        dim=args.model_dim,
        dim_mults=(1, 2, 4, 8),
        ea_dim=conditioner.expected_ea_dim,
        ed_dim=conditioner.expected_ed_dim,
        predict_residual=False,
        use_checkpoint=False,
    )
    pipeline = DoseFlowPipeline(
        model, conditioner,
        available_doses=parse_available_doses(args.available_doses),
        manifold_momentum=args.manifold_momentum,
    ).to(device)

    ckpt_path = os.path.join("checkpoints", args.name, "sample", f"model-{args.epoch}.pt")
    if not os.path.isfile(ckpt_path):
        sys.exit(f"[ERROR] Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    pipeline.load_state_dict(ckpt["model"], strict=True)
    step = int(ckpt.get("step", args.epoch))
    print(f"     Checkpoint loaded  (training step {step})\n")

    # ── 2. Build dataset: every source dose → 100% ────────────
    pairs = build_eval_pairs()
    print(f"[2/5] Building dataset  pairs: {pairs}")
    qual_pool: List[Dict] = []
    loader = make_loader(
        args.data_root, args.available_doses, pairs,
        args.max_groups, args.slice_stride, args.num_workers,
    )

    # ── 3. Run inference ──────────────────────────────────────
    print(f"\n[3/5] Running inference …")
    rows = run_eval(
        pipeline, loader, device, use_amp, args.image_size,
        qual_pool=qual_pool,
        max_qual=args.qual_rows * 20,
        qual_every=args.qual_every,
    )
    print(f"     {len(rows):,} samples evaluated")

    # ── 4. Save CSV + JSON ────────────────────────────────────
    print("\n[4/5] Saving results …")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_sample_results.csv"), index=False)

    # ── Console report ─────────────────────────────────────────
    print(f"\n{'─'*62}")
    print(f"  {'Anatomy-wise results':<40}  (full window)")
    print(f"  {'Anatomy':<12}  {'N':>6}  {'PSNR':>8}  {'SSIM':>7}  {'RMSE':>10}  {'MAE':>10}")
    print(f"  {'─'*10}  {'─'*6}  {'─'*8}  {'─'*7}  {'─'*10}  {'─'*10}")
    for anat, sub in df.groupby("anatomy"):
        print(f"  {anat:<12}  {len(sub):>6}  "
              f"{sub['full_psnr'].mean():>8.3f}  "
              f"{sub['full_ssim'].mean():>7.4f}  "
              f"{sub['full_rmse'].mean():>10.6f}  "
              f"{sub['full_mae'].mean():>10.6f}")

    print(f"\n{'─'*62}")
    print(f"  {'Dose-wise results (source % → 100%)':<40}  (full window)")
    print(f"  {'Src %':<7}  {'N':>6}  {'PSNR':>8}  {'SSIM':>7}  {'RMSE':>10}  {'MAE':>10}")
    print(f"  {'─'*5}  {'─'*6}  {'─'*8}  {'─'*7}  {'─'*10}  {'─'*10}")
    for d, sub in sorted(df.groupby("source_pct")):
        print(f"  {d:>4}%    {len(sub):>6}  "
              f"{sub['full_psnr'].mean():>8.3f}  "
              f"{sub['full_ssim'].mean():>7.4f}  "
              f"{sub['full_rmse'].mean():>10.6f}  "
              f"{sub['full_mae'].mean():>10.6f}")

    print(f"\n{'─'*62}")
    print(f"  Window-wise overall summary")
    print(f"  {'Window':<32}  {'PSNR':>8}  {'SSIM':>7}  {'RMSE':>10}")
    print(f"  {'─'*30}  {'─'*8}  {'─'*7}  {'─'*10}")
    for wname in EVAL_WINDOWS:
        print(f"  {CT_WINDOWS[wname]['label'].replace('$-$','−'):<32}  "
              f"{df[f'{wname}_psnr'].mean():>8.3f}  "
              f"{df[f'{wname}_ssim'].mean():>7.4f}  "
              f"{df[f'{wname}_rmse'].mean():>10.6f}")
    print(f"{'─'*62}\n")

    # JSON
    def _agg(sub: pd.DataFrame, col: str) -> dict:
        mcols = [f"{w}_{m}" for w in EVAL_WINDOWS for m in METRIC_NAMES]
        avail = [c for c in mcols if c in sub.columns]
        out: dict = {}
        for g, grp in sub.groupby(col):
            entry: dict = {}
            for mc in avail:
                entry[f"{mc}_mean"]   = float(grp[mc].mean())
                entry[f"{mc}_std"]    = float(grp[mc].std())
                entry[f"{mc}_median"] = float(grp[mc].median())
            out[str(g)] = entry
        return out

    json_payload = {
        "checkpoint": ckpt_path, "step": step,
        "n_samples": len(df),
        "anatomy":   _agg(df, "anatomy"),
        "dose":      _agg(df, "source_pct"),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(json_payload, f, indent=2)

    # ── 5. Plots ──────────────────────────────────────────────
    print("[5/5] Generating plots …")
    pd_ = dirs["plots"]

    for window in EVAL_WINDOWS:
        # box plots
        plot_boxplots(df, pd_, group_col="anatomy",    window=window, tag="anatomy")
        plot_boxplots(df, pd_, group_col="source_pct", window=window, tag="dose")
        # bar plots
        plot_bars(df, pd_, group_col="anatomy",    window=window, tag="anatomy")
        plot_bars(df, pd_, group_col="source_pct", window=window, tag="dose")
        # dose curves (PSNR/SSIM/RMSE vs source dose%)
        plot_dose_curves(df, pd_, window=window)
        # grouped bars: dose × anatomy
        plot_grouped_bars(df, pd_, window=window)
        # heatmap: anatomy rows × dose cols
        plot_heatmap(df, pd_, window=window)
        # patient violin
        plot_patient_violin(df, pd_, window=window)

    # qualitative grids: 4 samples × each anatomy × (standard + hard doses)
    for anat in ["abdomen", "lungs"]:
        # all doses combined
        recs = [r for r in qual_pool if r["anatomy"] == anat][: args.qual_rows]
        if recs:
            plot_qual_grid(
                recs,
                out_path=os.path.join(dirs["qualitative"], f"{anat}_all_doses.png"),
                title=f"{anat.capitalize()} — all source doses → 100% HDCT  (step {step})",
            )
        # low-dose only (≤ 25%)
        recs_ld = [r for r in qual_pool
                   if r["anatomy"] == anat and r["source_pct"] <= 25][: args.qual_rows]
        if recs_ld:
            plot_qual_grid(
                recs_ld,
                out_path=os.path.join(dirs["qualitative"], f"{anat}_lowdose.png"),
                title=f"{anat.capitalize()} — low-dose (≤25%) → 100% HDCT  (step {step})",
            )
        # high-dose (≥ 65%)
        recs_hd = [r for r in qual_pool
                   if r["anatomy"] == anat and r["source_pct"] >= 65][: args.qual_rows]
        if recs_hd:
            plot_qual_grid(
                recs_hd,
                out_path=os.path.join(dirs["qualitative"], f"{anat}_highdose.png"),
                title=f"{anat.capitalize()} — high-dose (≥65%) → 100% HDCT  (step {step})",
            )

    # per-sample windowed images (up to 80)
    n_save = min(80, len(qual_pool))
    with plt.rc_context(RC):
        for rec in qual_pool[:n_save]:
            src_n  = rec["source_n"].squeeze()
            tgt_n  = rec["target_n"].squeeze()
            prd_n  = rec["pred_n"].squeeze()
            name   = (f"{rec['anatomy']}_{rec['patient_id']}_"
                      f"{rec['slice_name'].replace('.npy','')}_"
                      f"src{rec['source_pct']}to100")
            nw     = len(EVAL_WINDOWS)
            fig, axes = plt.subplots(
                nw, 5, figsize=(10, 2.1 * nw),
                gridspec_kw={"wspace": 0.025, "hspace": 0.07},
            )
            axes = np.array(axes).reshape(nw, 5)
            for wi, wname in enumerate(EVAL_WINDOWS):
                wp  = CT_WINDOWS[wname]
                src = apply_window(src_n, wp["level"], wp["width"])
                tgt = apply_window(tgt_n, wp["level"], wp["width"])
                prd = apply_window(prd_n, wp["level"], wp["width"])
                err = np.clip(np.abs(prd - tgt) * 5.0, 0.0, 1.0)
                dif = prd - src
                vd  = max(float(np.abs(dif).max()), 1e-6)
                _show(axes[wi, 0], src)
                _show(axes[wi, 1], tgt)
                _show(axes[wi, 2], prd)
                _show(axes[wi, 3], err, cmap="hot")
                _show(axes[wi, 4], dif, cmap="coolwarm", vmin=-vd, vmax=vd)
                axes[wi, 0].set_ylabel(
                    CT_WINDOWS[wname]["label"].replace("$-$", "−"),
                    fontsize=7, labelpad=2,
                )
            for c, lbl in enumerate(
                ["Low-dose Input", "HDCT Target", "Predicted", "|Error| ×5", "Pred − Input"]
            ):
                axes[0, c].set_title(lbl, fontsize=8)
            fig.suptitle(
                f"{rec['anatomy']} | {rec['patient_id']} | {rec['source_pct']}%→100%  "
                f"PSNR={rec.get('full_psnr', float('nan')):.2f} dB  "
                f"SSIM={rec.get('full_ssim', float('nan')):.4f}",
                fontsize=8, y=1.003,
            )
            fig.savefig(os.path.join(dirs["sample_images"], f"{name}.png"), dpi=200)
            plt.close(fig)

    # LaTeX tables
    write_latex(df, dirs["latex"])

    # ── Summary ───────────────────────────────────────────────
    plot_count = sum(
        1 for f in os.listdir(pd_) if f.endswith(".png")
    )
    print(f"\n  Plots        ({plot_count} PNGs + PDFs)  → {dirs['plots']}/")
    print(f"  Qual grids                           → {dirs['qualitative']}/")
    print(f"  Sample imgs  ({n_save})               → {dirs['sample_images']}/")
    print(f"  LaTeX tables                         → {dirs['latex']}/")
    print(f"  CSV  ({len(df):,} rows)               → {out_dir}/per_sample_results.csv")
    print(f"  JSON                                 → {out_dir}/summary.json")
    print(f"\n{'='*62}")
    print("  Evaluation complete.")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()
