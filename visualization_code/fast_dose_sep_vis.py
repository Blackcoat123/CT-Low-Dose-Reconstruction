#!/usr/bin/env python3
"""
Generate only the two e_d dose-separability PCA plots directly from
`mayo_dataset_new` using the pretrained checkpoint.

Outputs:
  pretrain_visualizations_new/dose_separability/e_d/abdomen/pca_2d_by_dose.png
  pretrain_visualizations_new/dose_separability/e_d/lungs/pca_2d_by_dose.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import visualize_dose_separability as dose_vis
from visualizing import (
    AllCTSlicesDataset,
    build_dose_datasets,
    finalize_embeddings,
    load_pretrain_modules,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Generate only the e_d abdomen/lungs PCA 2D dose-separability plots."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(root / "mayo_dataset_new"),
        help="Root directory of the Mayo-style dataset.",
    )
    parser.add_argument(
        "--pretrain_ckpt",
        type=str,
        default=str(root / "pretrain_output_new" / "pretrain_best_ep028.pth"),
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
        default=root / "pretrain_visualizations_new" / "dose_separability" / "e_d",
        help="Directory where the two PCA plots will be written.",
    )
    parser.add_argument("--img_size", type=int, default=512, help="Input size used for CT slices.")
    parser.add_argument("--batch_size", type=int, default=24, help="Feature extraction batch size.")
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
        "--disable_l2_normalize",
        action="store_true",
        help="Disable row-wise L2 normalization before PCA.",
    )
    parser.add_argument(
        "--max_points_per_group",
        type=int,
        default=400,
        help="Maximum sampled points per dose for each anatomy in the PCA scatter.",
    )
    parser.add_argument("--dpi", type=int, default=200, help="Saved figure DPI.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="ed",
        choices=("ed",),
        help="Fixed to e_d extraction only.",
    )
    return parser.parse_args()


def extract_ed_embeddings(
    args: argparse.Namespace,
    dataset: AllCTSlicesDataset,
    device: torch.device,
    modules: tuple,
    dose_name: str,
) -> tuple[np.ndarray, object]:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    _, _, vit = modules
    if vit is None:
        raise RuntimeError("Failed to load the e_d encoder from the pretrained checkpoint.")

    use_amp = device.type == "cuda"
    all_ed: list[np.ndarray] = []
    metadata_rows: list[dict] = []

    for batch in tqdm(loader, desc=f"extracting_{dose_name}"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=use_amp):
                vit_out = vit(images)
                e_d = vit_out[0] if isinstance(vit_out, (tuple, list)) else vit_out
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

    _, e_d, metadata = finalize_embeddings([], all_ed, metadata_rows, args)
    return e_d, metadata


def split_embeddings_by_anatomy(features: np.ndarray, metadata) -> dict[str, np.ndarray]:
    anatomy_names = metadata["anatomy_name"].astype(str).to_numpy()
    groups: dict[str, np.ndarray] = {}
    for anatomy_name in sorted(set(anatomy_names.tolist())):
        groups[anatomy_name] = features[anatomy_names == anatomy_name]
    return groups


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modules = load_pretrain_modules(args, device)

    dose_sequence: list[str] = []
    feature_groups: dict[str, dict[str, object]] = {}
    for dose_name, dose_dataset in build_dose_datasets(dataset):
        print(f"[dose {dose_name}] samples={len(dose_dataset)} batch_size={args.batch_size}")
        e_d, metadata = extract_ed_embeddings(
            args=args,
            dataset=dose_dataset,
            device=device,
            modules=modules,
            dose_name=dose_name,
        )
        if metadata.empty or len(e_d) == 0:
            continue

        dose_sequence.append(dose_name)
        feature_groups[dose_name] = {
            "dose_value": float(metadata["dose_value"].iloc[0]),
            "by_anatomy": split_embeddings_by_anatomy(e_d, metadata),
        }

    if not feature_groups:
        raise RuntimeError("No e_d embeddings were extracted from mayo_dataset_new.")

    dose_colors = dose_vis.build_dose_palette(dose_sequence)
    rng = np.random.default_rng(args.seed)

    print(f"Using data_root: {Path(args.data_root).resolve()}")
    print(f"Using pretrain_ckpt: {Path(args.pretrain_ckpt).resolve()}")

    for anatomy_name in ("abdomen", "lungs"):
        anatomy_output_dir = args.output_root / dose_vis.slugify_name(anatomy_name)
        dose_vis.ensure_dir(anatomy_output_dir)
        dose_vis.save_anatomy_scatter_and_trajectory(
            feature_name="e_d",
            anatomy_name=anatomy_name,
            dose_sequence=dose_sequence,
            feature_groups=feature_groups,
            output_dir=anatomy_output_dir,
            dose_colors=dose_colors,
            max_points_per_group=args.max_points_per_group,
            rng=rng,
            dpi=args.dpi,
        )
        print(f"Saved: {anatomy_output_dir / 'pca_2d_by_dose.png'}")


if __name__ == "__main__":
    main()
