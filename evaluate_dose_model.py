"""
Dose-flow model evaluation on a held-out test archive.

Loads a trained dose-flow checkpoint and evaluates it over every fixed
source->target dose pair present in a test dataset, writing machine-readable
CSV results and a human-readable text report.

The script is domain-agnostic: the same code evaluates the in-domain test set
(Mayo 2020, off-grid doses) and the cross-domain test set (Mayo 2016), so the
two are directly comparable.  Only the data root, the dose grid and the output
location differ, and those are supplied by the calling shell script.

IMPORTANT -- --available_doses
------------------------------
This flag sizes the OnlineDoseManifoldBank buffers, which are part of the
checkpoint.  It must therefore be the grid the model was TRAINED on, not the
test grid: passing the test grid changes the buffer shape and the checkpoint
load fails.  Keeping the training grid is also what we want physically, since
the trained manifold supplies the dose embeddings used during Euler
integration.  The doses actually evaluated are controlled by --eval_pairs.

Two prediction protocols are reported, and the gap between them is the
informative quantity:

  ORACLE    the target dose embedding is encoded from the real target image.
            Upper bound: measures the transport model in isolation.

  MANIFOLD  the target dose embedding comes from the learned manifold bank.
            The deployable setting, since at inference no target image exists.

Outputs (all under --output_dir):

    per_slice_metrics.csv     one row per evaluated slice
    per_pair_metrics.csv      mean/std per source->target dose pair
    summary_metrics.csv       one row per protocol, over all slices
    evaluation_report.txt     formatted human-readable report
    plots/                    optional qualitative panels
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.dose_trajectory_dataset import DoseTrajectoryDataset, parse_available_doses
from src.da_conditioning import build_conditioner
from src.dose_flow_pipeline import DoseFlowLossWeights, DoseFlowPipeline
from src.dose_trajectory_backbone import DoseConditionedUNet
from src.pipeline_trainer import compute_psnr, compute_rmse, compute_ssim, set_seed


# ─────────────────────────────────────────────────────────────────────────────
# ARGUMENTS
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained dose-flow model on a test archive.")

    parser.add_argument("--name", type=str, required=True,
                        help="Checkpoint folder name under checkpoints/.")
    parser.add_argument("--epoch", type=int, required=True,
                        help="Checkpoint step to load (sample/model-<epoch>.pt).")
    parser.add_argument("--domain", type=str, default="indomain",
                        help="Label for this run, used in outputs (e.g. indomain).")

    parser.add_argument("--data_root", type=str, required=True,
                        help="Root of the test archive: <root>/<anatomy>/<pid>/<dose>%%/*.npy")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory for CSV and TXT results.")

    parser.add_argument("--available_doses", type=str,
                        default="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100",
                        help="TRAINING dose grid. Sizes the manifold bank; must match "
                             "the value used at training time or the checkpoint will "
                             "not load.")
    parser.add_argument("--test_doses", type=str, required=True,
                        help="Dose levels present in the test archive, e.g. '3,11,33,66'.")
    parser.add_argument("--eval_pairs", type=str, default="",
                        help="Explicit source-target pairs, e.g. '3-11,11-33'. "
                             "Empty means every ordered ascending pair of --test_doses.")

    parser.add_argument("--pretrain_ckpt", type=str, required=True)
    parser.add_argument("--medsam_ckpt", type=str, required=True)

    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--model_dim", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Kept at 1: predict() integrates each item over its own "
                             "dose schedule.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--slice_stride", type=int, default=1)
    parser.add_argument("--max_items", type=int, default=0,
                        help="Cap on evaluated items (0 = no cap).")
    parser.add_argument("--dataset_max_items", type=int, default=0,
                        help="Cap on aligned slice groups before pair expansion (0 = none).")
    parser.add_argument("--plot_limit", type=int, default=20,
                        help="Number of qualitative panels to save (0 = none).")
    parser.add_argument("--log_every", type=int, default=50)

    parser.add_argument("--protocols", type=str, default="oracle,manifold",
                        help="Comma-separated subset of {oracle, manifold}.")
    parser.add_argument("--disable_amp", action="store_true")
    parser.add_argument("--disable_midpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def dose_label(value: float) -> str:
    pct = float(value) * 100.0
    return f"{int(round(pct))}" if abs(pct - round(pct)) < 1e-9 else f"{pct:g}"


def build_all_pairs(doses) -> str:
    """Every ordered ascending pair of the given dose levels."""
    ordered = sorted(doses)
    return ",".join(
        f"{dose_label(a)}-{dose_label(b)}"
        for index, a in enumerate(ordered)
        for b in ordered[index + 1:]
    )


def write_csv(rows: List[Dict], path: Path, columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def summarise(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan"), "median": float("nan")}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)), "std": float(np.std(array)),
        "min": float(np.min(array)), "max": float(np.max(array)),
        "median": float(np.median(array)),
    }


METRIC_KEYS = ["psnr", "ssim", "rmse", "l1", "dose_cos", "anatomy_cos", "order_cos"]


# ─────────────────────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(args: argparse.Namespace, device: torch.device) -> DoseFlowPipeline:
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
        use_checkpoint=False,          # inference only
    )
    pipeline = DoseFlowPipeline(
        model,
        conditioner,
        available_doses=parse_available_doses(args.available_doses),
        loss_weights=DoseFlowLossWeights(),
    )
    return pipeline.to(device)


def load_checkpoint(pipeline: DoseFlowPipeline, args: argparse.Namespace,
                    device: torch.device) -> int:
    path = Path("checkpoints") / args.name / "sample" / f"model-{args.epoch}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\n"
            f"Expected <repo>/checkpoints/{args.name}/sample/model-{args.epoch}.pt"
        )
    payload = torch.load(path, map_location=device)
    pipeline.load_state_dict(payload["model"], strict=True)
    return int(payload.get("step", args.epoch))


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_protocol(pipeline: DoseFlowPipeline, loader: DataLoader,
                      protocol: str, args: argparse.Namespace,
                      device: torch.device, plot_dir: Path,
                      report) -> List[Dict]:
    """Evaluate every item under one prediction protocol.

    ORACLE   supplies the target dose embedding encoded from the real target
             image, isolating the transport model.
    MANIFOLD supplies it from the learned manifold bank, which is the
             deployable setting because no target image exists at inference.
    """
    use_amp = device.type == "cuda" and not args.disable_amp
    rows: List[Dict] = []
    plots_saved = 0
    limit = args.max_items if args.max_items > 0 else len(loader)

    for index, batch in enumerate(loader):
        if index >= limit:
            break

        source = batch["source"].to(device)
        target = batch["target"].to(device)
        if source.shape[-1] != args.image_size:
            source = F.interpolate(source, size=(args.image_size, args.image_size),
                                   mode="bilinear", align_corners=False)
            target = F.interpolate(target, size=(args.image_size, args.image_size),
                                   mode="bilinear", align_corners=False)
        source_dose = batch["source_dose"].to(device)
        target_dose = batch["target_dose"].to(device)
        anatomy_label = batch["anatomy_label"].to(device)

        with amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if protocol == "oracle":
                target_ed = pipeline._encode_no_grad(target).ed
            else:
                target_ed = None
            prediction = pipeline.predict(
                source, source_dose, target_dose,
                target_ed=target_ed,
                anatomy_label=anatomy_label,
            )

            source_condition = pipeline._encode_no_grad(source)
            target_condition = pipeline._encode_no_grad(target)
            pred_condition = pipeline._encode_no_grad(prediction)

        psnr = float(compute_psnr(prediction, target))
        ssim = float(compute_ssim(prediction, target))
        rmse = float(compute_rmse(prediction, target))
        l1 = float(F.l1_loss(prediction, target))
        dose_cos = float(F.cosine_similarity(
            pred_condition.ed, target_condition.ed, dim=1, eps=1e-8).mean())
        anatomy_cos = float(F.cosine_similarity(
            pred_condition.ea, source_condition.ea, dim=1, eps=1e-8).mean())
        order_cos = float(F.cosine_similarity(
            pred_condition.ed - source_condition.ed,
            target_condition.ed - source_condition.ed,
            dim=1, eps=1e-8).mean())

        # Baseline: the untransformed source scored against the target. Any
        # value the model adds must exceed this, so it is recorded per slice.
        psnr_source = float(compute_psnr(source.clamp(0.0, 1.0), target))
        ssim_source = float(compute_ssim(source.clamp(0.0, 1.0), target))

        source_pct = int(round(float(source_dose.flatten()[0].item()) * 100.0))
        target_pct = int(round(float(target_dose.flatten()[0].item()) * 100.0))
        sample_name = (batch["sample_name"][0]
                       if isinstance(batch["sample_name"], list)
                       else str(batch["sample_name"]))
        anatomy_name = (batch["anatomy_name"][0]
                        if isinstance(batch["anatomy_name"], list)
                        else str(batch["anatomy_name"]))
        patient_id = (batch["patient_id"][0]
                      if isinstance(batch["patient_id"], list)
                      else str(batch["patient_id"]))

        rows.append({
            "protocol": protocol,
            "sample_name": sample_name,
            "patient_id": patient_id,
            "anatomy": anatomy_name,
            "slice_name": (batch["slice_name"][0]
                           if isinstance(batch["slice_name"], list)
                           else str(batch["slice_name"])),
            "source_dose_pct": source_pct,
            "target_dose_pct": target_pct,
            "dose_pair": f"{source_pct}->{target_pct}",
            "dose_gap_pct": target_pct - source_pct,
            "psnr": psnr, "ssim": ssim, "rmse": rmse, "l1": l1,
            "dose_cos": dose_cos, "anatomy_cos": anatomy_cos, "order_cos": order_cos,
            "psnr_source_baseline": psnr_source,
            "ssim_source_baseline": ssim_source,
            "psnr_gain_over_source": psnr - psnr_source,
            "ssim_gain_over_source": ssim - ssim_source,
        })

        if plots_saved < args.plot_limit:
            save_panel(plot_dir, protocol, sample_name, source, target,
                       prediction, source_pct, target_pct, psnr, ssim)
            plots_saved += 1

        if (index + 1) % args.log_every == 0 or (index + 1) == limit:
            recent = [r["psnr"] for r in rows]
            report(f"    [{protocol}] {index + 1}/{limit} "
                   f"running PSNR={np.mean(recent):.4f} dB")

    return rows


def save_panel(plot_dir: Path, protocol: str, sample_name: str,
               source, target, prediction,
               source_pct: int, target_pct: int,
               psnr: float, ssim: float) -> None:
    """Qualitative panel: source, target, prediction and residual."""
    try:
        os.environ.setdefault("MPLCONFIGDIR", str(plot_dir / ".mplcache"))
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception:
        return

    (plot_dir / protocol).mkdir(parents=True, exist_ok=True)
    residual = (prediction - source)[0].detach().cpu().float().squeeze().numpy()
    panels = [
        ("source", source[0].detach().cpu().float().squeeze().numpy(), "gray"),
        ("target", target[0].detach().cpu().float().squeeze().numpy(), "gray"),
        ("prediction", prediction[0].detach().cpu().float().squeeze().numpy(), "gray"),
        ("pred - source", residual, "coolwarm"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (title, image, cmap) in zip(axes, panels):
        if cmap == "coolwarm":
            vmax = max(float(np.abs(image).max()), 1e-6)
            ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.axis("off")
    figure.suptitle(f"[{protocol}] {sample_name} | {source_pct}% -> {target_pct}% | "
                    f"PSNR={psnr:.2f} dB  SSIM={ssim:.4f}")
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    figure.savefig(plot_dir / protocol / f"{sample_name}.png",
                   dpi=150, bbox_inches="tight")
    plt.close(figure)


# ─────────────────────────────────────────────────────────────────────────────
# AGGREGATION AND REPORTING
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_pairs(rows: List[Dict]) -> List[Dict]:
    """Mean and standard deviation per (protocol, dose pair)."""
    grouped: Dict[tuple, List[Dict]] = {}
    for row in rows:
        grouped.setdefault((row["protocol"], row["dose_pair"]), []).append(row)

    out: List[Dict] = []
    for (protocol, pair), items in sorted(
            grouped.items(),
            key=lambda kv: (kv[0][0], items_sort_key(kv[1][0]))):
        entry = {
            "protocol": protocol,
            "dose_pair": pair,
            "source_dose_pct": items[0]["source_dose_pct"],
            "target_dose_pct": items[0]["target_dose_pct"],
            "dose_gap_pct": items[0]["dose_gap_pct"],
            "n_slices": len(items),
        }
        for key in METRIC_KEYS:
            stats = summarise([item[key] for item in items])
            entry[f"{key}_mean"] = stats["mean"]
            entry[f"{key}_std"] = stats["std"]
        entry["psnr_gain_over_source_mean"] = summarise(
            [item["psnr_gain_over_source"] for item in items])["mean"]
        entry["ssim_gain_over_source_mean"] = summarise(
            [item["ssim_gain_over_source"] for item in items])["mean"]
        out.append(entry)
    return out


def items_sort_key(row: Dict) -> tuple:
    return (row["source_dose_pct"], row["target_dose_pct"])


def aggregate_summary(rows: List[Dict], args: argparse.Namespace,
                      step: int) -> List[Dict]:
    """One row per protocol, aggregated over every evaluated slice."""
    out: List[Dict] = []
    for protocol in sorted({row["protocol"] for row in rows}):
        items = [row for row in rows if row["protocol"] == protocol]
        entry = {
            "domain": args.domain,
            "protocol": protocol,
            "checkpoint": args.name,
            "checkpoint_step": step,
            "n_slices": len(items),
            "n_pairs": len({item["dose_pair"] for item in items}),
            "n_patients": len({item["patient_id"] for item in items}),
        }
        for key in METRIC_KEYS:
            stats = summarise([item[key] for item in items])
            for stat_name, value in stats.items():
                entry[f"{key}_{stat_name}"] = value
        entry["psnr_source_baseline_mean"] = summarise(
            [item["psnr_source_baseline"] for item in items])["mean"]
        entry["ssim_source_baseline_mean"] = summarise(
            [item["ssim_source_baseline"] for item in items])["mean"]
        entry["psnr_gain_over_source_mean"] = summarise(
            [item["psnr_gain_over_source"] for item in items])["mean"]
        entry["ssim_gain_over_source_mean"] = summarise(
            [item["ssim_gain_over_source"] for item in items])["mean"]
        out.append(entry)
    return out


def write_report(path: Path, args: argparse.Namespace, step: int,
                 per_slice: List[Dict], per_pair: List[Dict],
                 summary: List[Dict], dataset_size: int) -> None:
    lines: List[str] = []
    rule = "=" * 78

    lines += [rule,
              f"  DOSE-FLOW MODEL EVALUATION — {args.domain.upper()}",
              rule, "",
              f"  Timestamp      : {datetime.now():%Y-%m-%d %H:%M:%S}",
              f"  Checkpoint     : checkpoints/{args.name}/sample/model-{args.epoch}.pt",
              f"  Training step  : {step}",
              f"  Data root      : {args.data_root}",
              f"  Test doses     : {args.test_doses}",
              f"  Evaluated pairs: {args.eval_pairs}",
              f"  Evaluation items : {dataset_size}",
              f"  Rows written     : {len(per_slice)} "
              f"({len(summary)} protocol(s) x {dataset_size} items)",
              ""]

    lines += ["-" * 78,
              "  PROTOCOLS",
              "-" * 78,
              "  oracle   : target dose embedding encoded from the real target image.",
              "             Upper bound; isolates the transport model.",
              "  manifold : target dose embedding taken from the learned manifold bank.",
              "             Deployable setting; no target image exists at inference.",
              "  The gap between them isolates the manifold bank's contribution.",
              ""]

    lines += ["-" * 78,
              "  OVERALL RESULTS",
              "-" * 78,
              f"  {'Protocol':>9} | {'PSNR (dB)':>16} | {'SSIM':>15} | "
              f"{'RMSE':>9} | {'dose_cos':>9}",
              "  " + "-" * 74]
    for entry in summary:
        lines.append(
            f"  {entry['protocol']:>9} | "
            f"{entry['psnr_mean']:8.4f} +/- {entry['psnr_std']:5.3f} | "
            f"{entry['ssim_mean']:7.5f} +/- {entry['ssim_std']:5.4f} | "
            f"{entry['rmse_mean']:9.5f} | {entry['dose_cos_mean']:9.5f}")
    lines.append("")

    lines += ["  Baseline (untransformed source scored against target):"]
    for entry in summary:
        lines.append(
            f"    {entry['protocol']:>9} | source PSNR={entry['psnr_source_baseline_mean']:8.4f} dB"
            f" | model gain={entry['psnr_gain_over_source_mean']:+7.4f} dB"
            f" | SSIM gain={entry['ssim_gain_over_source_mean']:+8.5f}")
    lines.append("")

    if len(summary) == 2:
        oracle = next((e for e in summary if e["protocol"] == "oracle"), None)
        manifold = next((e for e in summary if e["protocol"] == "manifold"), None)
        if oracle and manifold:
            lines += ["  Oracle - manifold gap (the manifold bank's cost):",
                      f"    PSNR {oracle['psnr_mean'] - manifold['psnr_mean']:+.4f} dB"
                      f"   SSIM {oracle['ssim_mean'] - manifold['ssim_mean']:+.5f}",
                      ""]

    lines += ["-" * 78,
              "  RESULTS PER DOSE PAIR",
              "-" * 78]
    for protocol in sorted({entry["protocol"] for entry in per_pair}):
        lines.append(f"  Protocol: {protocol}")
        lines.append(f"    {'Pair':>10} | {'n':>5} | {'PSNR (dB)':>10} | {'SSIM':>8} | "
                     f"{'RMSE':>8} | {'dose_cos':>9} | {'PSNR gain':>10}")
        lines.append("    " + "-" * 72)
        for entry in [e for e in per_pair if e["protocol"] == protocol]:
            lines.append(
                f"    {entry['dose_pair']:>10} | {entry['n_slices']:>5} | "
                f"{entry['psnr_mean']:10.4f} | {entry['ssim_mean']:8.5f} | "
                f"{entry['rmse_mean']:8.5f} | {entry['dose_cos_mean']:9.5f} | "
                f"{entry['psnr_gain_over_source_mean']:+10.4f}")
        lines.append("")

    lines += ["-" * 78,
              "  RESULTS PER ANATOMY",
              "-" * 78]
    for protocol in sorted({row["protocol"] for row in per_slice}):
        for anatomy in sorted({row["anatomy"] for row in per_slice}):
            items = [r for r in per_slice
                     if r["protocol"] == protocol and r["anatomy"] == anatomy]
            if not items:
                continue
            lines.append(
                f"  {protocol:>9} | {anatomy:>8} | n={len(items):>5} | "
                f"PSNR={summarise([i['psnr'] for i in items])['mean']:8.4f} dB | "
                f"SSIM={summarise([i['ssim'] for i in items])['mean']:8.5f}")
    lines += ["", rule, "  END OF REPORT", rule, ""]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    log_path = output_dir / "evaluation_run.txt"
    log_handle = open(log_path, "w", encoding="utf-8")

    def report(message: str = "") -> None:
        print(message, flush=True)
        log_handle.write(message + "\n")
        log_handle.flush()

    try:
        test_doses = parse_available_doses(args.test_doses)
        if not args.eval_pairs:
            args.eval_pairs = build_all_pairs(test_doses)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        report("=" * 78)
        report(f"  DOSE-FLOW EVALUATION — {args.domain.upper()}")
        report("=" * 78)
        report(f"  Device        : {device}")
        report(f"  Data root     : {args.data_root}")
        report(f"  Checkpoint    : checkpoints/{args.name}/sample/model-{args.epoch}.pt")
        report(f"  Test doses    : {args.test_doses}")
        report(f"  Eval pairs    : {args.eval_pairs}")
        report(f"  Manifold grid : {args.available_doses}")
        report("")

        report("  Loading model ...")
        pipeline = build_pipeline(args, device)
        step = load_checkpoint(pipeline, args, device)
        pipeline.eval()
        report(f"  Loaded checkpoint at training step {step}.")

        report("  Indexing test dataset ...")
        dataset = DoseTrajectoryDataset(
            phase="test",
            data_root=args.data_root,
            available_doses=args.test_doses,
            fixed_pairs=args.eval_pairs,
            include_midpoint=not args.disable_midpoint,
            slice_stride=args.slice_stride,
            max_items=args.dataset_max_items if args.dataset_max_items > 0 else None,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers,
                            pin_memory=torch.cuda.is_available())
        report(f"  Evaluation items: {len(dataset)}")
        report("")

        protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
        all_rows: List[Dict] = []
        for protocol in protocols:
            report(f"  Running protocol: {protocol}")
            all_rows += evaluate_protocol(pipeline, loader, protocol, args,
                                          device, plot_dir, report)
            report("")

        if not all_rows:
            report("  No items were evaluated; nothing written.")
            return 1

        per_pair = aggregate_pairs(all_rows)
        summary = aggregate_summary(all_rows, args, step)

        slice_columns = [
            "protocol", "sample_name", "patient_id", "anatomy", "slice_name",
            "source_dose_pct", "target_dose_pct", "dose_pair", "dose_gap_pct",
            "psnr", "ssim", "rmse", "l1", "dose_cos", "anatomy_cos", "order_cos",
            "psnr_source_baseline", "ssim_source_baseline",
            "psnr_gain_over_source", "ssim_gain_over_source",
        ]
        pair_columns = (["protocol", "dose_pair", "source_dose_pct",
                         "target_dose_pct", "dose_gap_pct", "n_slices"]
                        + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")]
                        + ["psnr_gain_over_source_mean", "ssim_gain_over_source_mean"])
        summary_columns = (["domain", "protocol", "checkpoint", "checkpoint_step",
                            "n_slices", "n_pairs", "n_patients"]
                           + [f"{k}_{s}" for k in METRIC_KEYS
                              for s in ("mean", "std", "min", "max", "median")]
                           + ["psnr_source_baseline_mean", "ssim_source_baseline_mean",
                              "psnr_gain_over_source_mean", "ssim_gain_over_source_mean"])

        write_csv(all_rows, output_dir / "per_slice_metrics.csv", slice_columns)
        write_csv(per_pair, output_dir / "per_pair_metrics.csv", pair_columns)
        write_csv(summary, output_dir / "summary_metrics.csv", summary_columns)
        write_report(output_dir / "evaluation_report.txt", args, step,
                     all_rows, per_pair, summary, len(dataset))

        report("-" * 78)
        report("  SUMMARY")
        report("-" * 78)
        for entry in summary:
            report(f"  {entry['protocol']:>9} | n={entry['n_slices']:>5} | "
                   f"PSNR={entry['psnr_mean']:8.4f} dB | "
                   f"SSIM={entry['ssim_mean']:8.5f} | "
                   f"RMSE={entry['rmse_mean']:8.5f}")
        report("")
        report("  Written:")
        for name in ("per_slice_metrics.csv", "per_pair_metrics.csv",
                     "summary_metrics.csv", "evaluation_report.txt"):
            report(f"    {output_dir / name}")
        report("=" * 78)
        report("  EVALUATION COMPLETED SUCCESSFULLY")
        report("=" * 78)
        return 0

    except Exception as exc:
        report("")
        report("  EVALUATION FAILED")
        report(f"  {type(exc).__name__}: {exc}")
        report(traceback.format_exc())
        return 1
    finally:
        log_handle.close()


if __name__ == "__main__":
    sys.exit(main())
