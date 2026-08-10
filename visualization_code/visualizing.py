"""
Visualize pretrained embeddings from `pretrain.py` with faster, progressive output.

Compared with the original version, this script now:
- Processes one dose folder at a time for faster time-to-first-plot.
- Defaults to batch size 1 so plots can refresh frequently.
- Writes live PCA 2D / 3D previews while extraction is still running.
- Saves final PCA 2D / 3D and t-SNE 2D / 3D plots for each processed dose.

By default it saves both `e_a` and `e_d` plots so anatomy and dose embedding
separation can be checked together dose-by-dose.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize as sklearn_normalize
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

try:
    import pydicom
except ImportError:  # pragma: no cover - optional dependency for actual DICOM layout
    pydicom = None

from pretrain import (
    CTAnatomyDataset,
    FrozenMedSAMEncoder,
    FrozenViTWithTrainableHeads,
    MultiHeadSpatialPool,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract pretrained MedSEM embeddings and visualize them with PCA and t-SNE."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated",
        help="Root directory of the Mayo-style dataset.",
    )
    parser.add_argument(
        "--pretrain_ckpt",
        type=str,
        default="/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/pretrain_output_new_less/pretrain_best_ep009.pth",
        help="Checkpoint produced by pretrain.py.",
    )
    parser.add_argument(
        "--medsam_ckpt",
        type=str,
        default="/home/d22001/Dose-Flow/medsam_vit_b.pth",
        help="Path to the MedSAM ViT-B checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "pretrain_visualizations_new")),
        help="Directory where plots and embeddings will be saved.",
    )
    parser.add_argument("--img_size", type=int, default=512, help="Input size used for CT slices.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Feature extraction batch size. Default is 1 so live plot refreshes happen quickly.",
    )
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--sample_stride", type=int, default=1, help="Keep every Nth slice while scanning.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Optional cap on total extracted samples. 0 means use all scanned samples.",
    )
    parser.add_argument(
        "--tsne_max_points",
        type=int,
        default=1500,
        help="Optional cap for points sent into t-SNE. 0 means use all extracted samples.",
    )
    parser.add_argument("--tsne_perplexity", type=float, default=30.0, help="Base t-SNE perplexity.")
    parser.add_argument("--tsne_max_iter", type=int, default=1000, help="Maximum t-SNE iterations.")
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="both",
        choices=("ea", "ed", "both"),
        help="Which pretrained embeddings to visualize. Default is `both` so e_a and e_d plots are both saved.",
    )
    parser.add_argument(
        "--disable_l2_normalize",
        action="store_true",
        help="Disable row-wise L2 normalization before PCA/t-SNE.",
    )
    parser.add_argument(
        "--live_update_every",
        type=int,
        default=250,
        help="Refresh live PCA previews after every N extracted samples within a dose. 0 disables live refreshes.",
    )
    parser.add_argument(
        "--live_max_points",
        type=int,
        default=2000,
        help="Maximum number of points to use for each live PCA refresh.",
    )
    parser.add_argument(
        "--dataset_layout",
        type=str,
        default="auto",
        choices=("auto", "simulated_npy", "actual_dicom"),
        help="Dataset layout: simulated Mayo-style .npy tree, actual DICOM tree, or auto-detect.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AllCTSlicesDataset(Dataset):
    """Scan all Mayo slices using the same CT windowing as pretrain.py."""

    ACTUAL_ANATOMY_DIRS = {
        "abdomen": ("abdomen", "ABDOMEN"),
        "lungs": ("lungs", "LUNGS"),
    }
    ACTUAL_DOSE_MAP = {
        "LDCT": ("25%", 0.25),
        "HDCT": ("HDCT_npy", 1.0),
    }

    def __init__(
        self,
        data_root: str,
        img_size: int = 512,
        sample_stride: int = 1,
        max_samples: int = 0,
        dataset_layout: str = "auto",
        samples: list[dict] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.img_size = int(img_size)
        self.sample_stride = max(1, int(sample_stride))
        self.max_samples = max(0, int(max_samples))
        self.dataset_layout = self._resolve_dataset_layout(dataset_layout)

        self.anatomy_map = dict(CTAnatomyDataset.ANATOMY_MAP)
        self.dose_map = dict(CTAnatomyDataset.DOSE_MAP)
        self.wl = float(CTAnatomyDataset.WL)
        self.ww = float(CTAnatomyDataset.WW)

        self.samples = list(samples) if samples is not None else self._scan_all_samples()
        if self.max_samples > 0 and len(self.samples) > self.max_samples:
            rng = np.random.default_rng(42)
            chosen = rng.choice(len(self.samples), size=self.max_samples, replace=False)
            chosen = np.sort(chosen)
            self.samples = [self.samples[i] for i in chosen]

    def subset(self, samples: list[dict]) -> "AllCTSlicesDataset":
        return AllCTSlicesDataset(
            data_root=str(self.data_root),
            img_size=self.img_size,
            sample_stride=self.sample_stride,
            max_samples=0,
            dataset_layout=self.dataset_layout,
            samples=samples,
        )

    def _resolve_dataset_layout(self, dataset_layout: str) -> str:
        if dataset_layout != "auto":
            return dataset_layout

        for anatomy_dirs in self.ACTUAL_ANATOMY_DIRS.values():
            for candidate in anatomy_dirs:
                anatomy_dir = self.data_root / candidate
                if anatomy_dir.is_dir() and any((anatomy_dir / dose_name).is_dir() for dose_name in self.ACTUAL_DOSE_MAP):
                    return "actual_dicom"

        return "simulated_npy"

    def _scan_all_samples(self) -> list[dict]:
        if self.dataset_layout == "actual_dicom":
            return self._scan_actual_dicom_samples()
        return self._scan_simulated_npy_samples()

    def _scan_simulated_npy_samples(self) -> list[dict]:
        samples = []
        for anatomy_name, anatomy_label in self.anatomy_map.items():
            anatomy_dir = self.data_root / anatomy_name
            if not anatomy_dir.is_dir():
                continue

            for patient_dir in sorted(anatomy_dir.iterdir()):
                if not patient_dir.is_dir():
                    continue

                for dose_name in sorted(entry.name for entry in patient_dir.iterdir() if entry.is_dir()):
                    if dose_name == "100%":
                        continue
                    if dose_name not in self.dose_map:
                        continue

                    dose_dir = patient_dir / dose_name
                    npy_files = sorted(path for path in dose_dir.iterdir() if path.suffix == ".npy")
                    npy_files = npy_files[:: self.sample_stride]

                    for npy_path in npy_files:
                        samples.append(
                            {
                                "path": str(npy_path),
                                "anatomy_name": anatomy_name,
                                "anatomy_label": anatomy_label,
                                "dose_name": dose_name,
                                "dose_value": float(self.dose_map[dose_name]),
                                "source_dose_name": dose_name,
                                "patient_id": patient_dir.name,
                                "slice_name": npy_path.stem,
                            }
                        )
        return samples

    def _scan_actual_dicom_samples(self) -> list[dict]:
        if pydicom is None:
            raise ImportError("pydicom is required for --dataset_layout actual_dicom.")

        samples = []
        for anatomy_name, anatomy_label in self.anatomy_map.items():
            anatomy_dir = None
            for candidate in self.ACTUAL_ANATOMY_DIRS.get(anatomy_name, (anatomy_name,)):
                candidate_dir = self.data_root / candidate
                if candidate_dir.is_dir():
                    anatomy_dir = candidate_dir
                    break
            if anatomy_dir is None:
                continue

            for source_dose_name, (dose_name, dose_value) in self.ACTUAL_DOSE_MAP.items():
                dose_dir = anatomy_dir / source_dose_name
                if not dose_dir.is_dir():
                    continue

                for patient_dir in sorted(path for path in dose_dir.iterdir() if path.is_dir()):
                    dcm_files = sorted(path for path in patient_dir.iterdir() if path.suffix.lower() == ".dcm")
                    dcm_files = dcm_files[:: self.sample_stride]

                    for dcm_path in dcm_files:
                        samples.append(
                            {
                                "path": str(dcm_path),
                                "anatomy_name": anatomy_name,
                                "anatomy_label": anatomy_label,
                                "dose_name": dose_name,
                                "dose_value": float(dose_value),
                                "source_dose_name": source_dose_name,
                                "patient_id": patient_dir.name,
                                "slice_name": dcm_path.stem,
                            }
                        )
        return samples

    def _load_dicom(self, path: str) -> np.ndarray:
        if pydicom is None:
            raise ImportError("pydicom is required to load DICOM slices.")

        ds = pydicom.dcmread(path)
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
            arr = arr.max() - arr
        return arr

    def _window(self, arr: np.ndarray) -> np.ndarray:
        lo = self.wl - self.ww / 2.0
        hi = self.wl + self.ww / 2.0
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return (arr * 255.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        if sample["path"].lower().endswith(".dcm"):
            arr = self._load_dicom(sample["path"])
        else:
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
            "dose_name": sample["dose_name"],
            "dose_value": torch.tensor(sample["dose_value"], dtype=torch.float32),
            "source_dose_name": sample.get("source_dose_name", sample["dose_name"]),
            "patient_id": sample["patient_id"],
            "slice_name": sample["slice_name"],
        }


def build_summary(dataset: AllCTSlicesDataset) -> dict:
    anatomy_counts = Counter()
    dose_counts = Counter()
    anatomy_dose_counts = defaultdict(int)
    patient_counts = Counter()

    for sample in dataset.samples:
        anatomy_counts[sample["anatomy_name"]] += 1
        dose_counts[sample["dose_name"]] += 1
        anatomy_dose_counts[f"{sample['anatomy_name']}|{sample['dose_name']}"] += 1
        patient_counts[sample["patient_id"]] += 1

    return {
        "data_root": str(dataset.data_root),
        "total_samples": len(dataset.samples),
        "sample_stride": dataset.sample_stride,
        "anatomy_counts": dict(sorted(anatomy_counts.items())),
        "dose_counts": dict(sorted(dose_counts.items())),
        "anatomy_dose_counts": dict(sorted(anatomy_dose_counts.items())),
        "num_patients": len(patient_counts),
    }


def load_pretrain_modules(args, device: torch.device):
    ckpt = torch.load(args.pretrain_ckpt, map_location="cpu")

    medsam_enc = None
    attn_pool = None
    vit = None

    if args.feature_mode in {"ea", "both"}:
        medsam_enc = FrozenMedSAMEncoder(args.medsam_ckpt, device=str(device))
        attn_pool = MultiHeadSpatialPool(256, 256, 4).to(device)

        # Remap checkpoint keys to match the current MultiHeadSpatialPool architecture.
        # The checkpoint was saved with an older version where:
        #   - proj used index 1  (now index 2, a new layer was inserted before it)
        #   - attn_temp did not exist yet
        raw_state = ckpt["attn_pool"]
        remapped_state = {}
        for k, v in raw_state.items():
            if k == "proj.1.weight":
                remapped_state["proj.2.weight"] = v
            elif k == "proj.1.bias":
                remapped_state["proj.2.bias"] = v
            else:
                remapped_state[k] = v

        # Seed attn_temp from the current model's default if absent in checkpoint.
        if "attn_temp" not in remapped_state:
            print(
                "Warning: 'attn_temp' not found in checkpoint; "
                "initialising from current model default."
            )
            remapped_state["attn_temp"] = attn_pool.state_dict()["attn_temp"].clone()

        missing, unexpected = attn_pool.load_state_dict(remapped_state, strict=False)
        if missing:
            print(f"Warning: still-missing keys after remap: {missing}")
        if unexpected:
            print(f"Warning: unexpected keys after remap (ignored): {unexpected}")

        medsam_enc.eval()
        attn_pool.eval()

    if args.feature_mode in {"ed", "both"}:
        vit = FrozenViTWithTrainableHeads(device=str(device))
        vit.head1.load_state_dict(ckpt["medclip_head1"], strict=True)
        vit.set_eval()

    return medsam_enc, attn_pool, vit


def finalize_embeddings(
    all_ea: list[np.ndarray],
    all_ed: list[np.ndarray],
    metadata_rows: list[dict],
    args,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    e_a = np.concatenate(all_ea, axis=0) if all_ea else np.empty((0, 256), dtype=np.float32)
    e_d = np.concatenate(all_ed, axis=0) if all_ed else np.empty((0, 1024), dtype=np.float32)
    metadata = pd.DataFrame(metadata_rows)

    if not args.disable_l2_normalize:
        if len(e_a) > 0:
            e_a = sklearn_normalize(e_a, norm="l2")
        if len(e_d) > 0:
            e_d = sklearn_normalize(e_d, norm="l2")

    return e_a, e_d, metadata


def slugify_name(value: str) -> str:
    return str(value).replace("%", "pct").replace("/", "_").replace(" ", "_")


def write_live_status(
    output_root: Path,
    dose_name: str,
    processed: int,
    total: int,
    feature_mode: str,
) -> None:
    status = {
        "current_dose": dose_name,
        "processed_samples": int(processed),
        "total_samples": int(total),
        "feature_mode": feature_mode,
        "progress_fraction": float(processed / total) if total else 0.0,
    }
    with open(output_root / "live_status.json", "w", encoding="ascii") as handle:
        json.dump(status, handle, indent=2)


def save_live_pca_update(
    feature_name: str,
    features: np.ndarray,
    metadata: pd.DataFrame,
    output_root: Path,
    dose_name: str,
    processed: int,
    total: int,
    args,
) -> None:
    if len(features) < 3 or metadata.empty:
        return

    # Use ALL available data for PCA (no subsampling)
    live_metadata = metadata.reset_index(drop=True)
    live_features = features

    if len(features) > args.live_max_points and args.live_max_points > 0:
        live_features = features[:args.live_max_points]
        live_metadata = metadata.iloc[:args.live_max_points].reset_index(drop=True)

    pca_coords, explained = compute_pca(live_features)
    live_root = output_root / feature_name / "live"
    ensure_dir(live_root)

    title_prefix = f"{dose_name} {feature_name} live PCA ({processed}/{total})"
    plot_embedding(
        pca_coords[:, :2],
        live_metadata["anatomy_name"],
        f"{title_prefix} 2D by anatomy",
        str(live_root / "pca_2d_by_anatomy.png"),
    )
    plot_embedding(
        pca_coords[:, :3],
        live_metadata["anatomy_name"],
        f"{title_prefix} 3D by anatomy",
        str(live_root / "pca_3d_by_anatomy.png"),
    )
    save_projection_csv(live_root / "pca_coords.csv", live_metadata, pca_coords, "pca")

    live_summary = {
        "dose_name": dose_name,
        "feature_name": feature_name,
        "processed_samples": int(processed),
        "total_samples": int(total),
        "num_points_in_live_plot": int(len(live_features)),
        "pca_explained_variance_ratio": [float(x) for x in explained.tolist()],
    }
    with open(live_root / "summary.json", "w", encoding="ascii") as handle:
        json.dump(live_summary, handle, indent=2)


def extract_embeddings(
    args,
    dataset: AllCTSlicesDataset,
    device: torch.device,
    dose_output_root: Path,
    dose_name: str,
    modules: tuple,
    status_root: Path,
):
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    medsam_enc, attn_pool, vit = modules
    use_amp = device.type == "cuda"

    all_ea = []
    all_ed = []
    metadata_rows = []
    total_samples = len(dataset)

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
        for i in range(batch_size):
            metadata_rows.append(
                {
                    "path": batch["path"][i],
                    "anatomy_name": batch["anatomy_name"][i],
                    "anatomy_label": int(batch["anatomy_label"][i].item()),
                    "dose_name": batch["dose_name"][i],
                    "dose_value": float(batch["dose_value"][i].item()),
                    "source_dose_name": batch["source_dose_name"][i],
                    "patient_id": batch["patient_id"][i],
                    "slice_name": batch["slice_name"][i],
                }
            )

        processed = len(metadata_rows)
        if args.live_update_every > 0 and processed % args.live_update_every == 0:
            live_ea, live_ed, live_metadata = finalize_embeddings(all_ea, all_ed, metadata_rows, args)
            if args.feature_mode in {"ea", "both"} and len(live_ea) > 0:
                save_live_pca_update(
                    "e_a",
                    live_ea,
                    live_metadata,
                    dose_output_root,
                    dose_name,
                    processed,
                    total_samples,
                    args,
                )
            if args.feature_mode in {"ed", "both"} and len(live_ed) > 0:
                save_live_pca_update(
                    "e_d",
                    live_ed,
                    live_metadata,
                    dose_output_root,
                    dose_name,
                    processed,
                    total_samples,
                    args,
                )
            write_live_status(status_root, dose_name, processed, total_samples, args.feature_mode)

    e_a, e_d, metadata = finalize_embeddings(all_ea, all_ed, metadata_rows, args)

    if args.feature_mode in {"ea", "both"} and len(e_a) > 0:
        save_live_pca_update("e_a", e_a, metadata, dose_output_root, dose_name, len(metadata), total_samples, args)
    if args.feature_mode in {"ed", "both"} and len(e_d) > 0:
        save_live_pca_update("e_d", e_d, metadata, dose_output_root, dose_name, len(metadata), total_samples, args)
    write_live_status(status_root, dose_name, len(metadata), total_samples, args.feature_mode)

    return e_a, e_d, metadata


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def make_label_codes(series: pd.Series) -> tuple[np.ndarray, list[str]]:
    labels = [str(item) for item in series.tolist()]
    unique_labels = sorted(set(labels))
    code_map = {label: idx for idx, label in enumerate(unique_labels)}
    codes = np.array([code_map[label] for label in labels], dtype=np.int32)
    return codes, unique_labels


def plot_embedding(points: np.ndarray, labels: pd.Series, title: str, output_path: str) -> None:
    ensure_dir(Path(output_path).parent)
    codes, unique_labels = make_label_codes(labels)
    cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
    colors = [cmap(code % cmap.N) for code in codes]

    if points.shape[1] == 2:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=10, alpha=0.75, linewidths=0)
        ax.set_xlabel("component_1")
        ax.set_ylabel("component_2")
    elif points.shape[1] == 3:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors, s=8, alpha=0.75, depthshade=True)
        ax.set_xlabel("component_1")
        ax.set_ylabel("component_2")
        ax.set_zlabel("component_3")
    else:
        raise ValueError(f"Expected 2D or 3D points, got shape {points.shape}")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=label, markerfacecolor=cmap(idx % cmap.N), markersize=7)
        for idx, label in enumerate(unique_labels)
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_pca(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_components = min(3, features.shape[1], len(features))
    if n_components < 2:
        raise ValueError("Need at least 2 samples for PCA.")

    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(features)
    explained = pca.explained_variance_ratio_

    if coords.shape[1] < 3:
        pad_width = 3 - coords.shape[1]
        coords = np.pad(coords, ((0, 0), (0, pad_width)))
        explained = np.pad(explained, (0, pad_width))

    return coords, explained


def choose_tsne_subset(metadata: pd.DataFrame, max_points: int, seed: int) -> np.ndarray:
    n = len(metadata)
    if max_points <= 0 or n <= max_points:
        return np.arange(n)

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for idx, row in metadata.iterrows():
        groups[(row["anatomy_name"], row["dose_name"])].append(idx)

    allocations = {}
    total = 0
    for group_key, indices in groups.items():
        count = max(1, int(round(len(indices) / n * max_points)))
        count = min(count, len(indices))
        allocations[group_key] = count
        total += count

    while total > max_points:
        adjustable = [key for key, count in allocations.items() if count > 1]
        if not adjustable:
            break
        key = max(adjustable, key=lambda item: allocations[item])
        allocations[key] -= 1
        total -= 1

    while total < max_points:
        adjustable = [key for key, indices in groups.items() if allocations[key] < len(indices)]
        if not adjustable:
            break
        key = max(adjustable, key=lambda item: len(groups[item]) - allocations[item])
        allocations[key] += 1
        total += 1

    chosen = []
    for group_key, indices in groups.items():
        indices = np.array(indices, dtype=np.int32)
        rng.shuffle(indices)
        chosen.extend(indices[: allocations[group_key]].tolist())

    chosen = np.array(sorted(chosen), dtype=np.int32)
    if len(chosen) > max_points:
        chosen = chosen[:max_points]
    return chosen


def compute_tsne(features: np.ndarray, n_components: int, perplexity: float, max_iter: int, seed: int) -> np.ndarray:
    if len(features) < 3:
        raise ValueError("Need at least 3 samples for t-SNE.")

    pca_dims = min(50, features.shape[1], len(features))
    reduced = PCA(n_components=pca_dims, random_state=seed).fit_transform(features)
    effective_perplexity = min(perplexity, max(2.0, float(len(features) - 1) / 3.0))

    tsne = TSNE(
        n_components=n_components,
        perplexity=effective_perplexity,
        learning_rate="auto",
        init="pca",
        max_iter=max_iter,
        random_state=seed,
    )
    return tsne.fit_transform(reduced)


def save_projection_csv(output_path: str, metadata: pd.DataFrame, coords: np.ndarray, component_prefix: str) -> None:
    ensure_dir(Path(output_path).parent)
    frame = metadata.copy()
    for dim_index in range(coords.shape[1]):
        frame[f"{component_prefix}_{dim_index + 1}"] = coords[:, dim_index]
    frame.to_csv(output_path, index=False)


def run_visualization_set(
    feature_name: str,
    features: np.ndarray,
    metadata: pd.DataFrame,
    output_root: Path,
    args,
    dose_name: str,
) -> None:
    feature_root = output_root / feature_name
    ensure_dir(feature_root)

    pca_coords, explained = compute_pca(features)
    np.savez(feature_root / "pca_coords.npz", coords=pca_coords, explained_variance_ratio=explained)
    save_projection_csv(feature_root / "pca_coords.csv", metadata, pca_coords, "pca")

    plot_embedding(
        pca_coords[:, :2],
        metadata["anatomy_name"],
        f"{dose_name} {feature_name} PCA 2D colored by anatomy",
        str(feature_root / "pca_2d_by_anatomy.png"),
    )
    plot_embedding(
        pca_coords[:, :3],
        metadata["anatomy_name"],
        f"{dose_name} {feature_name} PCA 3D colored by anatomy",
        str(feature_root / "pca_3d_by_anatomy.png"),
    )

    tsne_indices = choose_tsne_subset(metadata, args.tsne_max_points, args.seed)
    tsne_metadata = metadata.iloc[tsne_indices].reset_index(drop=True)
    tsne_features = features[tsne_indices]
    np.save(feature_root / "tsne_indices.npy", tsne_indices)

    tsne_2d = compute_tsne(tsne_features, 2, args.tsne_perplexity, args.tsne_max_iter, args.seed)
    tsne_3d = compute_tsne(tsne_features, 3, args.tsne_perplexity, args.tsne_max_iter, args.seed)

    np.savez(feature_root / "tsne_coords.npz", coords_2d=tsne_2d, coords_3d=tsne_3d)
    save_projection_csv(feature_root / "tsne_2d_coords.csv", tsne_metadata, tsne_2d, "tsne2d")
    save_projection_csv(feature_root / "tsne_3d_coords.csv", tsne_metadata, tsne_3d, "tsne3d")

    plot_embedding(
        tsne_2d,
        tsne_metadata["anatomy_name"],
        f"{dose_name} {feature_name} t-SNE 2D colored by anatomy",
        str(feature_root / "tsne_2d_by_anatomy.png"),
    )
    plot_embedding(
        tsne_3d,
        tsne_metadata["anatomy_name"],
        f"{dose_name} {feature_name} t-SNE 3D colored by anatomy",
        str(feature_root / "tsne_3d_by_anatomy.png"),
    )

    summary = {
        "feature_name": feature_name,
        "dose_name": dose_name,
        "num_points_for_pca": int(len(features)),
        "num_points_for_tsne": int(len(tsne_features)),
        "pca_explained_variance_ratio": [float(x) for x in explained.tolist()],
    }
    with open(feature_root / "summary.json", "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    if feature_name == "e_a":
        save_per_anatomy_visualization_sets(
            feature_name=feature_name,
            features=features,
            metadata=metadata,
            feature_root=feature_root,
            args=args,
            dose_name=dose_name,
        )


def save_per_anatomy_visualization_sets(
    feature_name: str,
    features: np.ndarray,
    metadata: pd.DataFrame,
    feature_root: Path,
    args,
    dose_name: str,
) -> None:
    """Save one plot set per anatomy so abdomen/lungs cannot hide in the combined plot."""
    expected_anatomies = tuple(CTAnatomyDataset.ANATOMY_MAP.keys())
    anatomy_counts = metadata["anatomy_name"].value_counts().to_dict()
    missing_anatomies = [name for name in expected_anatomies if anatomy_counts.get(name, 0) == 0]

    per_anatomy_root = feature_root / "per_anatomy"
    ensure_dir(per_anatomy_root)

    summary_rows = {
        "feature_name": feature_name,
        "dose_name": dose_name,
        "anatomy_counts": {name: int(anatomy_counts.get(name, 0)) for name in expected_anatomies},
        "missing_anatomies": missing_anatomies,
    }

    if missing_anatomies:
        print(
            f"Warning: {dose_name} {feature_name} is missing anatomy samples for "
            f"{', '.join(missing_anatomies)}. Only present anatomies can be plotted."
        )

    for anatomy_name in expected_anatomies:
        anatomy_mask = metadata["anatomy_name"].astype(str) == anatomy_name
        anatomy_metadata = metadata.loc[anatomy_mask].reset_index(drop=True)
        if anatomy_metadata.empty:
            continue

        anatomy_features = features[np.flatnonzero(anatomy_mask.to_numpy())]
        anatomy_root = per_anatomy_root / slugify_name(anatomy_name)
        ensure_dir(anatomy_root)
        anatomy_metadata.to_csv(anatomy_root / "metadata.csv", index=False)

        if len(anatomy_features) < 2:
            print(
                f"Warning: {dose_name} {feature_name} {anatomy_name} has fewer than 2 samples; "
                "skipping PCA/t-SNE plots."
            )
            continue

        pca_coords, explained = compute_pca(anatomy_features)
        np.savez(anatomy_root / "pca_coords.npz", coords=pca_coords, explained_variance_ratio=explained)
        save_projection_csv(anatomy_root / "pca_coords.csv", anatomy_metadata, pca_coords, "pca")

        plot_embedding(
            pca_coords[:, :2],
            anatomy_metadata["patient_id"],
            f"{dose_name} {feature_name} PCA 2D for {anatomy_name}",
            str(anatomy_root / "pca_2d_by_patient.png"),
        )
        plot_embedding(
            pca_coords[:, :3],
            anatomy_metadata["patient_id"],
            f"{dose_name} {feature_name} PCA 3D for {anatomy_name}",
            str(anatomy_root / "pca_3d_by_patient.png"),
        )

        anatomy_summary = {
            "feature_name": feature_name,
            "dose_name": dose_name,
            "anatomy_name": anatomy_name,
            "num_points_for_pca": int(len(anatomy_features)),
            "pca_explained_variance_ratio": [float(x) for x in explained.tolist()],
            "num_points_for_tsne": 0,
        }

        if len(anatomy_features) >= 3:
            tsne_indices = choose_tsne_subset(anatomy_metadata, args.tsne_max_points, args.seed)
            tsne_metadata = anatomy_metadata.iloc[tsne_indices].reset_index(drop=True)
            tsne_features = anatomy_features[tsne_indices]
            np.save(anatomy_root / "tsne_indices.npy", tsne_indices)

            tsne_2d = compute_tsne(tsne_features, 2, args.tsne_perplexity, args.tsne_max_iter, args.seed)
            tsne_3d = compute_tsne(tsne_features, 3, args.tsne_perplexity, args.tsne_max_iter, args.seed)
            np.savez(anatomy_root / "tsne_coords.npz", coords_2d=tsne_2d, coords_3d=tsne_3d)
            save_projection_csv(anatomy_root / "tsne_2d_coords.csv", tsne_metadata, tsne_2d, "tsne2d")
            save_projection_csv(anatomy_root / "tsne_3d_coords.csv", tsne_metadata, tsne_3d, "tsne3d")

            plot_embedding(
                tsne_2d,
                tsne_metadata["patient_id"],
                f"{dose_name} {feature_name} t-SNE 2D for {anatomy_name}",
                str(anatomy_root / "tsne_2d_by_patient.png"),
            )
            plot_embedding(
                tsne_3d,
                tsne_metadata["patient_id"],
                f"{dose_name} {feature_name} t-SNE 3D for {anatomy_name}",
                str(anatomy_root / "tsne_3d_by_patient.png"),
            )
            anatomy_summary["num_points_for_tsne"] = int(len(tsne_features))

        with open(anatomy_root / "summary.json", "w", encoding="ascii") as handle:
            json.dump(anatomy_summary, handle, indent=2)

    with open(per_anatomy_root / "summary.json", "w", encoding="ascii") as handle:
        json.dump(summary_rows, handle, indent=2)


def ordered_dose_names(samples: list[dict], dose_map: dict[str, float]) -> list[str]:
    available = {sample["dose_name"] for sample in samples}
    return sorted(available, key=lambda name: (dose_map.get(name, float("inf")), name))


def build_dose_datasets(dataset: AllCTSlicesDataset) -> list[tuple[str, AllCTSlicesDataset]]:
    by_dose = defaultdict(list)
    for sample in dataset.samples:
        by_dose[sample["dose_name"]].append(sample)

    dose_datasets = []
    for dose_name in ordered_dose_names(dataset.samples, dataset.dose_map):
        dose_datasets.append((dose_name, dataset.subset(by_dose[dose_name])))
    return dose_datasets


def main():
    args = parse_args()
    set_seed(args.seed)

    output_root = Path(args.output_dir)
    ensure_dir(output_root)

    dataset = AllCTSlicesDataset(
        data_root=args.data_root,
        img_size=args.img_size,
        sample_stride=args.sample_stride,
        max_samples=args.max_samples,
        dataset_layout=args.dataset_layout,
    )

    if len(dataset) == 0:
        raise RuntimeError(
            f"No .npy CT slices were found under {args.data_root}. "
            "Pass --data_root to the actual Mayo dataset root."
        )

    summary = build_summary(dataset)
    with open(output_root / "dataset_summary.json", "w", encoding="ascii") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modules = load_pretrain_modules(args, device)
    by_dose_root = output_root / "by_dose"
    ensure_dir(by_dose_root)

    dose_summaries = []
    for dose_name, dose_dataset in build_dose_datasets(dataset):
        dose_slug = slugify_name(dose_name)
        dose_output_root = by_dose_root / dose_slug
        ensure_dir(dose_output_root)

        dose_summary = build_summary(dose_dataset)
        dose_summary["dose_name"] = dose_name
        with open(dose_output_root / "dataset_summary.json", "w", encoding="ascii") as handle:
            json.dump(dose_summary, handle, indent=2)

        print(
            f"[dose {dose_name}] samples={len(dose_dataset)} "
            f"feature_mode={args.feature_mode} batch_size={args.batch_size}"
        )

        e_a, e_d, metadata = extract_embeddings(
            args=args,
            dataset=dose_dataset,
            device=device,
            dose_output_root=dose_output_root,
            dose_name=dose_name,
            modules=modules,
            status_root=output_root,
        )

        metadata.to_csv(dose_output_root / "metadata.csv", index=False)
        np.savez(dose_output_root / "embeddings.npz", e_a=e_a, e_d=e_d)

        if args.feature_mode in {"ea", "both"} and len(e_a) > 0:
            run_visualization_set("e_a", e_a, metadata, dose_output_root, args, dose_name)
        if args.feature_mode in {"ed", "both"} and len(e_d) > 0:
            run_visualization_set("e_d", e_d, metadata, dose_output_root, args, dose_name)

        dose_summaries.append(dose_summary)

    with open(output_root / "dose_summaries.json", "w", encoding="ascii") as handle:
        json.dump(dose_summaries, handle, indent=2)

    print(f"Saved dose-wise visualizations to: {by_dose_root}")


if __name__ == "__main__":
    main()
