#!/usr/bin/env python3
"""
Fast PCA visualizer for the new Mayo pretraining checkpoint.

Uses only 10 patients total:
  - 5 abdomen patients
  - 5 lungs patients

Writes only three plots:
  1. e_a PCA for all 10 patients, colored by anatomy
  2. e_d PCA for the 5 lungs patients
  3. e_d PCA for the 5 abdomen patients
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize as sklearn_normalize
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from pretrain1 import (
    CTAnatomyDataset,
    FrozenMedSAMEncoder,
    FrozenViTWithTrainableHeads,
    MultiHeadSpatialPool,
)


DEFAULT_CKPT = (
    "/DATA/grp9/models/model1/FoundDiff/"
    "pretrain_output_mayo_dataset_2020_new/pretrain_best_ep006.pth"
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Fast e_a/e_d PCA plots for 10 Mayo patients.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(root / "mayo_dataset_2020_new"),
        help="Mayo-style dataset root with abdomen/ and lungs/ folders.",
    )
    parser.add_argument("--medsam_ckpt", type=str, default="/DATA/grp9/models/FoundDiff/medsam_vit_b.pth")
    parser.add_argument("--output_dir", type=str, default=str(root / "fast_pretrain_visualizations_ep006"))
    parser.add_argument("--patients_per_anatomy", type=int, default=5)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--sample_stride", type=int, default=1)
    parser.add_argument(
        "--max_slices_per_patient",
        type=int,
        default=0,
        help="Optional cap per patient after scanning. 0 means use all selected patient slices.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_l2_normalize", action="store_true")
    args = parser.parse_args()
    args.pretrain_ckpt = DEFAULT_CKPT
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SelectedMayoPatientsDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        patients_per_anatomy: int,
        img_size: int,
        sample_stride: int,
        max_slices_per_patient: int,
        seed: int,
    ) -> None:
        self.data_root = Path(data_root)
        self.patients_per_anatomy = int(patients_per_anatomy)
        self.img_size = int(img_size)
        self.sample_stride = max(1, int(sample_stride))
        self.max_slices_per_patient = max(0, int(max_slices_per_patient))
        self.rng = np.random.default_rng(seed)
        self.samples = self._scan_selected_samples()

    def _scan_selected_samples(self) -> list[dict]:
        samples: list[dict] = []
        missing = []

        for anatomy_name, anatomy_label in CTAnatomyDataset.ANATOMY_MAP.items():
            anatomy_dir = self.data_root / anatomy_name
            if not anatomy_dir.is_dir():
                missing.append(str(anatomy_dir))
                continue

            patient_dirs = sorted(path for path in anatomy_dir.iterdir() if path.is_dir())
            if len(patient_dirs) < self.patients_per_anatomy:
                raise RuntimeError(
                    f"Need {self.patients_per_anatomy} {anatomy_name} patients, "
                    f"found only {len(patient_dirs)} under {anatomy_dir}"
                )

            selected_patients = patient_dirs[: self.patients_per_anatomy]
            for patient_dir in selected_patients:
                patient_samples = []
                for dose_dir in sorted(path for path in patient_dir.iterdir() if path.is_dir()):
                    dose_value = CTAnatomyDataset.DOSE_MAP.get(dose_dir.name)
                    if dose_value is None:
                        continue

                    npy_files = sorted(path for path in dose_dir.iterdir() if path.suffix == ".npy")
                    npy_files = npy_files[:: self.sample_stride]
                    for npy_path in npy_files:
                        patient_samples.append(
                            {
                                "path": str(npy_path),
                                "anatomy_name": anatomy_name,
                                "anatomy_label": anatomy_label,
                                "patient_id": patient_dir.name,
                                "dose_name": dose_dir.name,
                                "dose_value": float(dose_value),
                                "slice_name": npy_path.stem,
                            }
                        )

                if self.max_slices_per_patient > 0 and len(patient_samples) > self.max_slices_per_patient:
                    keep = self.rng.choice(len(patient_samples), size=self.max_slices_per_patient, replace=False)
                    keep = np.sort(keep)
                    patient_samples = [patient_samples[idx] for idx in keep]

                samples.extend(patient_samples)

        if missing:
            raise RuntimeError("Missing anatomy folders: " + ", ".join(missing))
        if not samples:
            raise RuntimeError(f"No .npy slices found under {self.data_root}")

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def _window(self, arr: np.ndarray) -> np.ndarray:
        lo = CTAnatomyDataset.WL - CTAnatomyDataset.WW / 2.0
        hi = CTAnatomyDataset.WL + CTAnatomyDataset.WW / 2.0
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return (arr * 255.0).astype(np.float32)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        arr = np.load(sample["path"]).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        arr = self._window(arr)

        arr_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr_t = F.interpolate(
            arr_t,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )

        return {
            "image": arr_t.squeeze(0),
            "path": sample["path"],
            "anatomy_name": sample["anatomy_name"],
            "anatomy_label": torch.tensor(sample["anatomy_label"], dtype=torch.long),
            "patient_id": sample["patient_id"],
            "dose_name": sample["dose_name"],
            "dose_value": torch.tensor(sample["dose_value"], dtype=torch.float32),
            "slice_name": sample["slice_name"],
        }


def load_modules(args: argparse.Namespace, device: torch.device):
    ckpt = torch.load(args.pretrain_ckpt, map_location="cpu")
    print(f"Loaded checkpoint: {args.pretrain_ckpt}")
    if "epoch" in ckpt:
        print(f"  epoch={ckpt['epoch']}  val_loss={ckpt.get('val_loss', float('nan')):.4f}")

    medsam_enc = FrozenMedSAMEncoder(args.medsam_ckpt, device=str(device))
    attn_pool = MultiHeadSpatialPool(256, 256, 4).to(device)
    vit = FrozenViTWithTrainableHeads(device=str(device))

    attn_pool.load_state_dict(ckpt["attn_pool"], strict=True)
    vit.head1.load_state_dict(ckpt["medclip_head1"], strict=True)

    medsam_enc.eval()
    attn_pool.eval()
    vit.set_eval()
    return medsam_enc, attn_pool, vit


def extract_embeddings(args: argparse.Namespace, dataset: SelectedMayoPatientsDataset, device: torch.device):
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    medsam_enc, attn_pool, vit = load_modules(args, device)
    use_amp = device.type == "cuda"

    all_ea, all_ed, rows = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="extracting embeddings", dynamic_ncols=True):
            images = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                medsam_feat = medsam_enc(images)
                e_a, _ = attn_pool(medsam_feat)
                e_d = vit(images)

            all_ea.append(e_a.detach().cpu().float().numpy())
            all_ed.append(e_d.detach().cpu().float().numpy())

            for idx in range(images.shape[0]):
                rows.append(
                    {
                        "path": batch["path"][idx],
                        "anatomy_name": batch["anatomy_name"][idx],
                        "anatomy_label": int(batch["anatomy_label"][idx].item()),
                        "patient_id": batch["patient_id"][idx],
                        "dose_name": batch["dose_name"][idx],
                        "dose_value": float(batch["dose_value"][idx].item()),
                        "slice_name": batch["slice_name"][idx],
                    }
                )

    e_a = np.concatenate(all_ea, axis=0)
    e_d = np.concatenate(all_ed, axis=0)
    if not args.disable_l2_normalize:
        e_a = sklearn_normalize(e_a, norm="l2")
        e_d = sklearn_normalize(e_d, norm="l2")

    return e_a, e_d, pd.DataFrame(rows)


def compute_pca_2d(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(features) < 2:
        raise ValueError("Need at least 2 samples for PCA.")
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features)
    return coords, pca.explained_variance_ratio_


def marker_map(labels: list[str]) -> dict[str, str]:
    markers = ["o", "^", "s", "D", "P", "X", "v", "<", ">", "*"]
    return {label: markers[idx % len(markers)] for idx, label in enumerate(sorted(labels))}


def plot_ea_anatomy(features: np.ndarray, metadata: pd.DataFrame, output_path: Path) -> None:
    coords, explained = compute_pca_2d(features)
    colors = {"abdomen": "#1f77b4", "lungs": "#d62728"}
    markers = marker_map(metadata["patient_id"].astype(str).unique().tolist())

    fig, ax = plt.subplots(figsize=(11, 8))
    for anatomy_name in ["abdomen", "lungs"]:
        anatomy_mask = metadata["anatomy_name"].astype(str).to_numpy() == anatomy_name
        for patient_id in sorted(metadata.loc[anatomy_mask, "patient_id"].astype(str).unique()):
            mask = anatomy_mask & (metadata["patient_id"].astype(str).to_numpy() == patient_id)
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=14,
                alpha=0.6,
                c=colors[anatomy_name],
                marker=markers[patient_id],
                linewidths=0,
            )

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="abdomen", markerfacecolor=colors["abdomen"], markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label="lungs", markerfacecolor=colors["lungs"], markersize=8),
    ]
    ax.legend(handles=handles, loc="best", frameon=True)
    ax.set_title(
        "e_a PCA: 10 patients, abdomen + lungs "
        f"(PC1 {explained[0] * 100:.1f}%, PC2 {explained[1] * 100:.1f}%)"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ed_anatomy(features: np.ndarray, metadata: pd.DataFrame, anatomy_name: str, output_path: Path) -> None:
    anatomy_mask = metadata["anatomy_name"].astype(str).to_numpy() == anatomy_name
    sub_features = features[anatomy_mask]
    sub_meta = metadata.loc[anatomy_mask].reset_index(drop=True)
    coords, explained = compute_pca_2d(sub_features)

    patients = sorted(sub_meta["patient_id"].astype(str).unique())
    markers = marker_map(patients)

    fig, ax = plt.subplots(figsize=(11, 8))
    scatter = None
    for patient_id in patients:
        mask = sub_meta["patient_id"].astype(str).to_numpy() == patient_id
        scatter = ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            c=sub_meta.loc[mask, "dose_value"].to_numpy() * 100.0,
            cmap="viridis",
            vmin=0,
            vmax=100,
            s=14,
            alpha=0.65,
            marker=markers[patient_id],
            linewidths=0,
            label=patient_id,
        )

    ax.legend(loc="best", fontsize=8, frameon=True, title="patient")
    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("dose (%)")
    ax.set_title(
        f"e_d PCA: {anatomy_name} 5 patients "
        f"(PC1 {explained[0] * 100:.1f}%, PC2 {explained[1] * 100:.1f}%)"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_summary(output_dir: Path, args: argparse.Namespace, metadata: pd.DataFrame) -> None:
    by_anatomy = {}
    for anatomy_name, frame in metadata.groupby("anatomy_name"):
        by_anatomy[str(anatomy_name)] = {
            "patients": sorted(frame["patient_id"].astype(str).unique().tolist()),
            "num_slices": int(len(frame)),
            "dose_counts": {
                str(k): int(v)
                for k, v in frame["dose_name"].astype(str).value_counts().sort_index().items()
            },
        }

    summary = {
        "data_root": args.data_root,
        "pretrain_ckpt": args.pretrain_ckpt,
        "total_slices": int(len(metadata)),
        "patients_per_anatomy": int(args.patients_per_anatomy),
        "sample_stride": int(args.sample_stride),
        "max_slices_per_patient": int(args.max_slices_per_patient),
        "by_anatomy": by_anatomy,
    }
    with open(output_dir / "summary.json", "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = SelectedMayoPatientsDataset(
        data_root=args.data_root,
        patients_per_anatomy=args.patients_per_anatomy,
        img_size=args.img_size,
        sample_stride=args.sample_stride,
        max_slices_per_patient=args.max_slices_per_patient,
        seed=args.seed,
    )
    print(f"Selected {len(dataset)} slices from {args.patients_per_anatomy * 2} patients")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e_a, e_d, metadata = extract_embeddings(args, dataset, device)

    metadata.to_csv(output_dir / "selected_metadata.csv", index=False)
    write_summary(output_dir, args, metadata)

    plot_ea_anatomy(e_a, metadata, output_dir / "ea_pca_10_patients_abdomen_lungs.png")
    plot_ed_anatomy(e_d, metadata, "lungs", output_dir / "ed_pca_lungs_5_patients.png")
    plot_ed_anatomy(e_d, metadata, "abdomen", output_dir / "ed_pca_abdomen_5_patients.png")

    print(f"Saved plots to: {output_dir}")


if __name__ == "__main__":
    main()
