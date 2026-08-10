#!/usr/bin/env python3
"""
Generate dose-separability plots directly from the Mayo dataset and pretrained
weights, without writing any `by_dose` intermediate artifacts.

This script mirrors the data-loading and checkpoint-loading behavior from
`visualizing.py`, but only writes the final dose-separability outputs that are
normally useful for comparing dose buckets across anatomies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import visualize_dose_separability as dose_vis
from visualizing import (
    AllCTSlicesDataset,
    build_dose_datasets,
    build_summary,
    finalize_embeddings,
    load_pretrain_modules,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Extract pretrained embeddings from mayo_dataset_new and write only "
            "dose-separability plots/stats."
        )
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(here / "mayo_dataset_new"),
        help="Root directory of the Mayo-style dataset.",
    )
    parser.add_argument(
        "--pretrain_ckpt",
        type=str,
        default=str(here / "pretrain_output_new" / "pretrain_best_ep028.pth"),
        help="Checkpoint produced by pretrain.py.",
    )
    parser.add_argument(
        "--medsam_ckpt",
        type=str,
        default="/DATA/grp9/models/FoundDiff/medsam_vit_b.pth",
        help="Path to the MedSAM ViT-B checkpoint.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=here / "pretrain_visualizations_new" / "dose_separability",
        help="Directory where dose-separability plots and summaries will be saved.",
    )
    parser.add_argument("--img_size", type=int, default=512, help="Input size used for CT slices.")
    parser.add_argument("--batch_size", type=int, default=8, help="Feature extraction batch size.")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--sample_stride", type=int, default=1, help="Keep every Nth slice while scanning.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Optional cap on total extracted samples. 0 means use all scanned samples.",
    )
    parser.add_argument(
        "--dataset_layout",
        type=str,
        default="auto",
        choices=("auto", "simulated_npy", "actual_dicom"),
        help="Dataset layout: simulated Mayo-style .npy tree, actual DICOM tree, or auto-detect.",
    )
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="ea",
        choices=("ea", "ed", "both"),
        help="Which pretrained embeddings to analyze.",
    )
    parser.add_argument(
        "--disable_l2_normalize",
        action="store_true",
        help="Disable row-wise L2 normalization before plotting and metrics.",
    )
    parser.add_argument(
        "--max_points_per_group",
        type=int,
        default=400,
        help="Maximum sampled points per (dose, anatomy) group in scatter plots.",
    )
    parser.add_argument(
        "--max_boxplot_points_per_dose",
        type=int,
        default=1200,
        help="Maximum sampled projections per dose in the 1D dose-axis boxplots.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Saved figure DPI.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_dose_embeddings(
    args: argparse.Namespace,
    dataset: AllCTSlicesDataset,
    device: torch.device,
    modules: tuple,
    dose_name: str,
) -> tuple[np.ndarray, np.ndarray, object]:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    medsam_enc, attn_pool, vit = modules
    use_amp = device.type == "cuda"

    all_ea: list[np.ndarray] = []
    all_ed: list[np.ndarray] = []
    metadata_rows: list[dict] = []

    for batch in tqdm(loader, desc=f"extracting_{dose_name}"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                e_a = None
                e_d = None

                if medsam_enc is not None and attn_pool is not None:
                    medsam_feat = medsam_enc(images)
                    e_a, _ = attn_pool(medsam_feat)

                if vit is not None:
                    e_d = vit(images)

        if e_a is not None:
            all_ea.append(e_a.detach().cpu().float().numpy())
        if e_d is not None:
            all_ed.append(e_d.detach().cpu().float().numpy())

        batch_size = images.shape[0]
        for idx in range(batch_size):
            metadata_rows.append(
                {
                    "path": batch["path"][idx],
                    "anatomy_name": batch["anatomy_name"][idx],
                    "anatomy_label": int(batch["anatomy_label"][idx].item()),
                    "dose_name": batch["dose_name"][idx],
                    "dose_value": float(batch["dose_value"][idx].item()),
                    "source_dose_name": batch["source_dose_name"][idx],
                    "patient_id": batch["patient_id"][idx],
                    "slice_name": batch["slice_name"][idx],
                }
            )

    return finalize_embeddings(all_ea, all_ed, metadata_rows, args)


def split_embeddings_by_anatomy(features: np.ndarray, metadata) -> dict[str, np.ndarray]:
    anatomy_names = metadata["anatomy_name"].astype(str).to_numpy()
    groups: dict[str, np.ndarray] = {}
    for anatomy_name in sorted(set(anatomy_names.tolist())):
        groups[anatomy_name] = features[anatomy_names == anatomy_name]
    return groups


def feature_names_for_mode(feature_mode: str) -> list[str]:
    feature_names = []
    if feature_mode in {"ea", "both"}:
        feature_names.append("e_a")
    if feature_mode in {"ed", "both"}:
        feature_names.append("e_d")
    return feature_names


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_root)

    dataset = AllCTSlicesDataset(
        data_root=args.data_root,
        img_size=args.img_size,
        sample_stride=args.sample_stride,
        max_samples=args.max_samples,
        dataset_layout=args.dataset_layout,
    )
    if len(dataset) == 0:
        raise RuntimeError(
            f"No CT slices were found under {args.data_root}. "
            "Pass --data_root to the Mayo dataset root."
        )

    dataset_summary = build_summary(dataset)
    feature_names = feature_names_for_mode(args.feature_mode)
    feature_groups = {feature_name: {} for feature_name in feature_names}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modules = load_pretrain_modules(args, device)

    dose_sequence: list[str] = []
    dose_dataset_summaries: list[dict[str, object]] = []
    for dose_name, dose_dataset in build_dose_datasets(dataset):
        print(
            f"[dose {dose_name}] samples={len(dose_dataset)} "
            f"feature_mode={args.feature_mode} batch_size={args.batch_size}"
        )
        e_a, e_d, metadata = extract_dose_embeddings(
            args=args,
            dataset=dose_dataset,
            device=device,
            modules=modules,
            dose_name=dose_name,
        )
        if metadata.empty:
            continue

        dose_sequence.append(dose_name)
        dose_summary = build_summary(dose_dataset)
        dose_summary["dose_name"] = dose_name
        dose_dataset_summaries.append(dose_summary)

        dose_value = float(metadata["dose_value"].iloc[0])
        if "e_a" in feature_groups and len(e_a) > 0:
            feature_groups["e_a"][dose_name] = {
                "dose_value": dose_value,
                "by_anatomy": split_embeddings_by_anatomy(e_a, metadata),
            }
        if "e_d" in feature_groups and len(e_d) > 0:
            feature_groups["e_d"][dose_name] = {
                "dose_value": dose_value,
                "by_anatomy": split_embeddings_by_anatomy(e_d, metadata),
            }

    dose_colors = dose_vis.build_dose_palette(dose_sequence)
    rng = np.random.default_rng(args.seed)

    run_summary: dict[str, object] = {
        "data_root": str(Path(args.data_root).resolve()),
        "pretrain_ckpt": str(Path(args.pretrain_ckpt).resolve()),
        "medsam_ckpt": str(Path(args.medsam_ckpt).resolve()),
        "output_root": str(args.output_root.resolve()),
        "dataset_summary": dataset_summary,
        "dose_summaries": dose_dataset_summaries,
        "dose_sequence": dose_sequence,
        "feature_mode": args.feature_mode,
        "writes_by_dose_outputs": False,
        "feature_summaries": {},
    }

    for feature_name in feature_names:
        available_groups = feature_groups[feature_name]
        available_doses = [dose_name for dose_name in dose_sequence if dose_name in available_groups]
        if not available_doses:
            print(f"[warn] No embeddings available for {feature_name}; skipping.")
            continue

        feature_output_dir = args.output_root / feature_name
        ensure_dir(feature_output_dir)

        anatomies = sorted(
            {
                anatomy_name
                for payload in available_groups.values()
                for anatomy_name in payload["by_anatomy"].keys()
            }
        )
        markers = dose_vis.anatomy_marker_map(anatomies)

        feature_summary = {
            "feature_name": feature_name,
            "combined": dose_vis.save_combined_scatter(
                feature_name=feature_name,
                feature_groups=available_groups,
                output_dir=feature_output_dir,
                dose_colors=dose_colors,
                markers=markers,
                max_points_per_group=args.max_points_per_group,
                rng=rng,
                dpi=args.dpi,
            ),
            "anatomies": {},
        }

        for anatomy_name in anatomies:
            anatomy_output_dir = feature_output_dir / dose_vis.slugify_name(anatomy_name)
            ensure_dir(anatomy_output_dir)

            metrics = dose_vis.anatomy_dose_metrics(anatomy_name, available_doses, available_groups)
            scatter_summary = dose_vis.save_anatomy_scatter_and_trajectory(
                feature_name=feature_name,
                anatomy_name=anatomy_name,
                dose_sequence=available_doses,
                feature_groups=available_groups,
                output_dir=anatomy_output_dir,
                dose_colors=dose_colors,
                max_points_per_group=args.max_points_per_group,
                rng=rng,
                dpi=args.dpi,
            )
            scatter_3d_summary = {}
            if feature_name == "e_d":
                scatter_3d_summary = dose_vis.save_anatomy_scatter_and_trajectory_3d(
                    feature_name=feature_name,
                    anatomy_name=anatomy_name,
                    dose_sequence=available_doses,
                    feature_groups=available_groups,
                    output_dir=anatomy_output_dir,
                    dose_colors=dose_colors,
                    max_points_per_group=args.max_points_per_group,
                    rng=rng,
                    dpi=args.dpi,
                )
            projection_summary = dose_vis.save_axis_boxplot(
                feature_name=feature_name,
                anatomy_name=anatomy_name,
                dose_sequence=available_doses,
                feature_groups=available_groups,
                output_dir=anatomy_output_dir,
                dose_colors=dose_colors,
                max_points_per_dose=args.max_boxplot_points_per_dose,
                rng=rng,
                dpi=args.dpi,
            )
            dose_vis.save_centroid_heatmap(
                feature_name=feature_name,
                anatomy_name=anatomy_name,
                metrics=metrics,
                output_dir=anatomy_output_dir,
                dpi=args.dpi,
            )

            anatomy_summary = {}
            anatomy_summary.update(metrics)
            anatomy_summary.update(scatter_summary)
            anatomy_summary.update(scatter_3d_summary)
            anatomy_summary.update(projection_summary)
            feature_summary["anatomies"][anatomy_name] = anatomy_summary
            dose_vis.save_summary_json(anatomy_output_dir / "summary.json", anatomy_summary)

        run_summary["feature_summaries"][feature_name] = feature_summary
        dose_vis.save_summary_json(feature_output_dir / "summary.json", feature_summary)

    with open(args.output_root / "summary.json", "w", encoding="ascii") as handle:
        json.dump(run_summary, handle, indent=2)

    print(f"Saved dose-separability outputs to: {args.output_root}")


if __name__ == "__main__":
    main()
