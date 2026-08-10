"""
cluster_viz_10patients.py
=========================
Visualize e_a (anatomy) and e_d (dose) embeddings from the pretrained checkpoint
for exactly 10 chest (lungs) and 10 abdomen patients.

Produces:
  1. e_a PCA/t-SNE  — colored by anatomy   (chest vs abdomen)
  2. e_a PCA/t-SNE  — colored by patient   (20 patients, all doses merged)
  3. e_d PCA/t-SNE  — chest patients only,   colored by dose level
  4. e_d PCA/t-SNE  — abdomen patients only, colored by dose level
  5. e_d PCA/t-SNE  — both anatomies,        colored by anatomy

Usage (from the CT-Low-Dose-Reconstruction-main directory):
  /bio/miniconda3/envs/Dflow/bin/python visualization_code/cluster_viz_10patients.py \
      --data_root /bio/Denoising_Flow/mayo_dataset_2020_Simulated \
      --pretrain_ckpt /bio/Denoising_Flow/pretrain_output/pretrain_best_ep007.pth \
      --medsam_ckpt /bio/Denoising_Flow/medsam_vit_b.pth \
      --output_dir /bio/Denoising_Flow/pretrain_output/cluster_viz_10patients \
      --n_chest 10 --n_abdomen 10
"""

from __future__ import annotations

import argparse
import os
import sys
import random

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize as l2_normalize
from torch.utils.data import Dataset, DataLoader

# ── resolve imports relative to pretrain.py ──────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pretrain import (
    CTAnatomyDataset,
    FrozenMedSAMEncoder,
    FrozenViTWithTrainableHeads,
    MultiHeadSpatialPool,
)


# ════════════════════════════════════════════════════════════════
# DATASET
# ════════════════════════════════════════════════════════════════

class PatientSliceDataset(Dataset):
    """
    Loads all slices for a fixed list of (anatomy, patient, dose_folder) combos.
    Mirrors the CTAnatomyDataset windowing exactly.
    """

    WL, WW = CTAnatomyDataset.WL, CTAnatomyDataset.WW
    DOSE_MAP = dict(CTAnatomyDataset.DOSE_MAP)

    def __init__(self, samples: list[dict], img_size: int = 512):
        self.samples = samples
        self.img_size = img_size

    def _window(self, arr: np.ndarray) -> np.ndarray:
        lo = self.WL - self.WW / 2.0
        hi = self.WL + self.WW / 2.0
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return (arr * 255.0).astype(np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        arr = np.load(s["path"]).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        arr = self._window(arr)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False)
        return {
            "image":         t.squeeze(0),
            "anatomy":       s["anatomy"],
            "patient":       s["patient"],
            "dose_value":    torch.tensor(s["dose_value"], dtype=torch.float32),
            "dose_pct":      s["dose_pct"],
        }


def scan_patients(data_root: str, anatomy: str, patient_ids: list[str],
                  max_slices_per_dose: int = 50) -> list[dict]:
    """Scan .npy slices for the given anatomy + patient list, all dose folders."""
    root = Path(data_root) / anatomy
    samples = []
    dose_map = PatientSliceDataset.DOSE_MAP

    for patient in patient_ids:
        patient_dir = root / patient
        if not patient_dir.is_dir():
            print(f"  WARNING: patient dir not found: {patient_dir}")
            continue
        for dose_folder in sorted(patient_dir.iterdir()):
            if not dose_folder.is_dir():
                continue
            dose_val = dose_map.get(dose_folder.name)
            if dose_val is None:
                continue
            npy_files = sorted(dose_folder.glob("*.npy"))
            # Uniform subsample to keep runtime manageable
            if max_slices_per_dose > 0 and len(npy_files) > max_slices_per_dose:
                indices = np.linspace(0, len(npy_files) - 1,
                                      max_slices_per_dose, dtype=int)
                npy_files = [npy_files[i] for i in indices]
            for path in npy_files:
                samples.append({
                    "path":       str(path),
                    "anatomy":    anatomy,
                    "patient":    patient,
                    "dose_value": float(dose_val),
                    "dose_pct":   int(round(dose_val * 100)),
                })
    return samples


# ════════════════════════════════════════════════════════════════
# MODEL LOADING
# ════════════════════════════════════════════════════════════════

def load_models(pretrain_ckpt: str, medsam_ckpt: str, device: torch.device):
    ckpt = torch.load(pretrain_ckpt, map_location="cpu", weights_only=False)
    print(f"  Checkpoint: epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f}")

    medsam_enc = FrozenMedSAMEncoder(medsam_ckpt, device=str(device))
    medsam_enc.eval()

    attn_pool = MultiHeadSpatialPool(256, 256, 4).to(device)
    raw_state = ckpt["attn_pool"]
    # Remap legacy key names if needed
    remapped = {}
    for k, v in raw_state.items():
        if k == "proj.1.weight":
            remapped["proj.2.weight"] = v
        elif k == "proj.1.bias":
            remapped["proj.2.bias"] = v
        else:
            remapped[k] = v
    missing, unexpected = attn_pool.load_state_dict(remapped, strict=False)
    if missing:
        print(f"  attn_pool missing keys: {missing}")
    attn_pool.eval()

    vit = FrozenViTWithTrainableHeads(device=str(device))
    vit.head1.load_state_dict(ckpt["medclip_head1"], strict=True)
    vit.set_eval()

    return medsam_enc, attn_pool, vit


# ════════════════════════════════════════════════════════════════
# EMBEDDING EXTRACTION
# ════════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_embeddings(samples: list[dict], medsam_enc, attn_pool, vit,
                       device: torch.device, batch_size: int = 8,
                       img_size: int = 512):
    dataset = PatientSliceDataset(samples, img_size=img_size)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=4, pin_memory=(device.type == "cuda"))
    use_amp = device.type == "cuda"

    ea_list, ed_list = [], []
    meta_anatomy, meta_patient, meta_dose_val, meta_dose_pct = [], [], [], []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            medsam_feat = medsam_enc(images)
            e_a, _ = attn_pool(medsam_feat)
            e_d = vit(images)

        ea_list.append(e_a.cpu().float().numpy())
        ed_list.append(e_d.cpu().float().numpy())
        meta_anatomy.extend(batch["anatomy"])
        meta_patient.extend(batch["patient"])
        meta_dose_val.extend(batch["dose_value"].numpy().tolist())
        meta_dose_pct.extend(batch["dose_pct"])

    e_a = l2_normalize(np.concatenate(ea_list, axis=0), norm="l2")
    e_d = l2_normalize(np.concatenate(ed_list, axis=0), norm="l2")
    meta = {
        "anatomy":   np.array(meta_anatomy),
        "patient":   np.array(meta_patient),
        "dose_val":  np.array(meta_dose_val, dtype=np.float32),
        "dose_pct":  np.array(meta_dose_pct, dtype=np.int32),
    }
    return e_a, e_d, meta


# ════════════════════════════════════════════════════════════════
# PCA / t-SNE helpers
# ════════════════════════════════════════════════════════════════

def run_pca(features: np.ndarray, n_components: int = 2):
    pca = PCA(n_components=min(n_components, features.shape[1], len(features)),
              random_state=42)
    coords = pca.fit_transform(features)
    return coords, pca.explained_variance_ratio_


def run_tsne(features: np.ndarray, n_components: int = 2,
             perplexity: float = 30.0, max_iter: int = 1000):
    n = len(features)
    if n < 4:
        return None
    pca_dim = min(50, features.shape[1], n)
    reduced = PCA(n_components=pca_dim, random_state=42).fit_transform(features)
    perp = min(perplexity, (n - 1) / 3.0)
    tsne = TSNE(n_components=n_components, perplexity=perp,
                learning_rate="auto", init="pca",
                max_iter=max_iter, random_state=42)
    return tsne.fit_transform(reduced)


# ════════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ════════════════════════════════════════════════════════════════

# Colour helpers
_ANATOMY_COLORS = {"lungs": "#d62728", "abdomen": "#1f77b4"}
_PATIENT_CMAP   = plt.get_cmap("tab20")
_DOSE_CMAP      = plt.get_cmap("viridis")

_MARKERS = ["o", "^", "s", "D", "P", "X", "v", "<", ">", "*",
            "h", "H", "+", "x", "8", "p", "|", "_", "1", "2"]


def _patient_color_map(patients: list[str]) -> dict[str, object]:
    unique = sorted(set(patients))
    return {p: _PATIENT_CMAP(i % _PATIENT_CMAP.N) for i, p in enumerate(unique)}


def _patient_marker_map(patients: list[str]) -> dict[str, str]:
    unique = sorted(set(patients))
    return {p: _MARKERS[i % len(_MARKERS)] for i, p in enumerate(unique)}


def _save(fig: plt.Figure, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ────────────────────────────────────────────────────────────────
# Plot 1 – e_a colored by anatomy
# ────────────────────────────────────────────────────────────────

def plot_ea_by_anatomy(coords: np.ndarray, meta: dict,
                       proj_name: str, var_exp, out_dir: str):
    anatomies  = meta["anatomy"]
    patients   = meta["patient"]
    p_markers  = _patient_marker_map(patients.tolist())

    fig, ax = plt.subplots(figsize=(11, 8))
    for anatomy_name, color in _ANATOMY_COLORS.items():
        mask = anatomies == anatomy_name
        unique_pts = sorted(set(patients[mask].tolist()))
        for pat in unique_pts:
            m = mask & (patients == pat)
            ax.scatter(coords[m, 0], coords[m, 1],
                       c=color, marker=p_markers[pat],
                       s=18, alpha=0.65, linewidths=0)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=f"{a}",
                   markerfacecolor=c, markersize=9)
        for a, c in _ANATOMY_COLORS.items()
    ]
    ax.legend(handles=handles, loc="best", title="anatomy", fontsize=9)

    xlabel = f"PC1 ({var_exp[0]*100:.1f}%)" if var_exp is not None else "component 1"
    ylabel = f"PC2 ({var_exp[1]*100:.1f}%)" if var_exp is not None else "component 2"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"e_a {proj_name}: 10 chest + 10 abdomen patients — colored by anatomy\n"
                 f"(each marker shape = distinct patient)")
    _save(fig, os.path.join(out_dir, f"ea_{proj_name.lower()}_by_anatomy.png"))


# ────────────────────────────────────────────────────────────────
# Plot 2 – e_a colored by patient
# ────────────────────────────────────────────────────────────────

def plot_ea_by_patient(coords: np.ndarray, meta: dict,
                       proj_name: str, var_exp, out_dir: str):
    anatomies = meta["anatomy"]
    patients  = meta["patient"]
    p_colors  = _patient_color_map(patients.tolist())
    p_markers = _patient_marker_map(patients.tolist())

    fig, ax = plt.subplots(figsize=(13, 9))
    for anatomy_name in ["lungs", "abdomen"]:
        anat_mask = anatomies == anatomy_name
        for pat in sorted(set(patients[anat_mask].tolist())):
            m = anat_mask & (patients == pat)
            ax.scatter(coords[m, 0], coords[m, 1],
                       c=[p_colors[pat]],
                       marker=p_markers[pat],
                       s=18, alpha=0.70, linewidths=0,
                       label=f"{pat} ({anatomy_name})")

    ax.legend(loc="best", fontsize=6.5, ncol=2, title="patient (anatomy)",
              frameon=True, framealpha=0.8)
    xlabel = f"PC1 ({var_exp[0]*100:.1f}%)" if var_exp is not None else "component 1"
    ylabel = f"PC2 ({var_exp[1]*100:.1f}%)" if var_exp is not None else "component 2"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"e_a {proj_name}: colored by patient ID (20 patients, all doses)")
    _save(fig, os.path.join(out_dir, f"ea_{proj_name.lower()}_by_patient.png"))


# ────────────────────────────────────────────────────────────────
# Plot 3 – e_d for one anatomy, colored by dose level + patient marker
# ────────────────────────────────────────────────────────────────

def plot_ed_by_dose(coords: np.ndarray, meta: dict,
                    anatomy_filter: str, proj_name: str,
                    var_exp, out_dir: str):
    mask = meta["anatomy"] == anatomy_filter
    if mask.sum() < 2:
        return

    sub_coords     = coords[mask]
    sub_patients   = meta["patient"][mask]
    sub_dose_val   = meta["dose_val"][mask]
    p_markers      = _patient_marker_map(sub_patients.tolist())

    fig, ax = plt.subplots(figsize=(12, 9))
    scatter = None
    for pat in sorted(set(sub_patients.tolist())):
        pm = sub_patients == pat
        scatter = ax.scatter(
            sub_coords[pm, 0], sub_coords[pm, 1],
            c=sub_dose_val[pm] * 100.0,
            cmap=_DOSE_CMAP, vmin=5, vmax=100,
            marker=p_markers[pat], s=18, alpha=0.70,
            linewidths=0, label=pat,
        )

    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=ax, pad=0.01)
        cbar.set_label("dose level (%)", fontsize=10)
    ax.legend(loc="best", fontsize=7, ncol=2, title="patient",
              frameon=True, framealpha=0.8)

    xlabel = f"PC1 ({var_exp[0]*100:.1f}%)" if var_exp is not None else "component 1"
    ylabel = f"PC2 ({var_exp[1]*100:.1f}%)" if var_exp is not None else "component 2"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"e_d {proj_name}: {anatomy_filter} — 10 patients colored by dose level")
    fname = f"ed_{proj_name.lower()}_{anatomy_filter}_by_dose.png"
    _save(fig, os.path.join(out_dir, fname))


# ────────────────────────────────────────────────────────────────
# Plot 4 – e_d both anatomies, colored by anatomy
# ────────────────────────────────────────────────────────────────

def plot_ed_by_anatomy(coords: np.ndarray, meta: dict,
                       proj_name: str, var_exp, out_dir: str):
    anatomies = meta["anatomy"]
    patients  = meta["patient"]
    p_markers = _patient_marker_map(patients.tolist())

    fig, ax = plt.subplots(figsize=(11, 8))
    for anatomy_name, color in _ANATOMY_COLORS.items():
        mask = anatomies == anatomy_name
        for pat in sorted(set(patients[mask].tolist())):
            m = mask & (patients == pat)
            ax.scatter(coords[m, 0], coords[m, 1],
                       c=color, marker=p_markers[pat],
                       s=18, alpha=0.65, linewidths=0)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=a,
                   markerfacecolor=c, markersize=9)
        for a, c in _ANATOMY_COLORS.items()
    ]
    ax.legend(handles=handles, loc="best", title="anatomy", fontsize=9)
    xlabel = f"PC1 ({var_exp[0]*100:.1f}%)" if var_exp is not None else "component 1"
    ylabel = f"PC2 ({var_exp[1]*100:.1f}%)" if var_exp is not None else "component 2"
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"e_d {proj_name}: 10 chest + 10 abdomen — colored by anatomy")
    _save(fig, os.path.join(out_dir, f"ed_{proj_name.lower()}_by_anatomy.png"))


# ────────────────────────────────────────────────────────────────
# Plot 5 – dose trajectory: mean e_d per dose per anatomy
# ────────────────────────────────────────────────────────────────

def plot_dose_trajectory(coords_pca: np.ndarray, meta: dict, out_dir: str):
    """PCA space mean trajectory: low-dose → high-dose per anatomy."""
    anatomies = meta["anatomy"]
    dose_pct  = meta["dose_pct"]

    dose_levels = sorted(set(dose_pct.tolist()))
    fig, ax = plt.subplots(figsize=(10, 7))

    for anatomy_name, color in _ANATOMY_COLORS.items():
        mask = anatomies == anatomy_name
        means_x, means_y, dlabels = [], [], []
        for d in dose_levels:
            dm = mask & (dose_pct == d)
            if dm.sum() == 0:
                continue
            means_x.append(coords_pca[dm, 0].mean())
            means_y.append(coords_pca[dm, 1].mean())
            dlabels.append(d)

        ax.plot(means_x, means_y, color=color, lw=2, alpha=0.8,
                label=anatomy_name)
        ax.scatter(means_x, means_y,
                   c=dlabels, cmap=_DOSE_CMAP, vmin=5, vmax=100,
                   s=60, zorder=5, edgecolors=color, linewidths=1.2)
        for mx, my, dl in zip(means_x, means_y, dlabels):
            ax.annotate(f"{dl}%", (mx, my), fontsize=5.5,
                        textcoords="offset points", xytext=(3, 3))

    handles = [
        plt.Line2D([0], [0], color=c, lw=2, label=a)
        for a, c in _ANATOMY_COLORS.items()
    ]
    ax.legend(handles=handles, loc="best", fontsize=9, title="anatomy")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("e_d dose trajectory (mean per dose level)\n"
                 "arrow: 5% → 100% dose")
    _save(fig, os.path.join(out_dir, "ed_pca_dose_trajectory.png"))


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",     default="/bio/Denoising_Flow/mayo_dataset_2020_Simulated")
    p.add_argument("--pretrain_ckpt", default="/bio/Denoising_Flow/CT-Low-Dose-Reconstruction-main/pretrain_output_balanced_5more/pretrain_best_ep005.pth")
    p.add_argument("--medsam_ckpt",   default="/bio/Denoising_Flow/medsam_vit_b.pth")
    p.add_argument("--output_dir",    default="/bio/Denoising_Flow/pretrain_output/cluster_viz_10patients")
    p.add_argument("--n_chest",    type=int, default=10, help="Number of chest (lungs) patients")
    p.add_argument("--n_abdomen",  type=int, default=10, help="Number of abdomen patients")
    p.add_argument("--max_slices_per_dose", type=int, default=100,
                   help="Max slices per patient per dose folder (to keep memory manageable)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--img_size",   type=int, default=512)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--tsne_perplexity", type=float, default=30.0)
    p.add_argument("--tsne_max_iter",   type=int,   default=1000)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── select patients ────────────────────────────────────────────
    data_root = Path(args.data_root)
    lung_all    = sorted((data_root / "lungs").iterdir())
    abdomen_all = sorted((data_root / "abdomen").iterdir())
    lung_all    = [p.name for p in lung_all if p.is_dir()]
    abdomen_all = [p.name for p in abdomen_all if p.is_dir()]

    n_chest   = min(args.n_chest,   len(lung_all))
    n_abdomen = min(args.n_abdomen, len(abdomen_all))

    # Use sorted first-N for reproducibility
    chest_patients   = lung_all[:n_chest]
    abdomen_patients = abdomen_all[:n_abdomen]

    print(f"\nChest   patients ({n_chest}): {chest_patients}")
    print(f"Abdomen patients ({n_abdomen}): {abdomen_patients}")

    # ── scan slices ────────────────────────────────────────────────
    print("\nScanning slices...")
    chest_samples   = scan_patients(args.data_root, "lungs",   chest_patients,
                                    args.max_slices_per_dose)
    abdomen_samples = scan_patients(args.data_root, "abdomen", abdomen_patients,
                                    args.max_slices_per_dose)
    all_samples = chest_samples + abdomen_samples
    print(f"  Chest slices: {len(chest_samples)}, Abdomen slices: {len(abdomen_samples)}, "
          f"Total: {len(all_samples)}")

    # ── load models ────────────────────────────────────────────────
    print("\nLoading pretrained models...")
    medsam_enc, attn_pool, vit = load_models(args.pretrain_ckpt, args.medsam_ckpt, device)

    # ── extract embeddings ─────────────────────────────────────────
    print("\nExtracting embeddings (this may take a few minutes)...")
    e_a, e_d, meta = extract_embeddings(
        all_samples, medsam_enc, attn_pool, vit, device,
        batch_size=args.batch_size, img_size=args.img_size,
    )
    print(f"  e_a shape: {e_a.shape}, e_d shape: {e_d.shape}")

    # ── PCA ────────────────────────────────────────────────────────
    print("\nRunning PCA...")
    ea_pca, ea_var   = run_pca(e_a, 2)
    ed_pca, ed_var   = run_pca(e_d, 2)

    # ── t-SNE ──────────────────────────────────────────────────────
    print("Running t-SNE (may take ~1 min)...")
    ea_tsne = run_tsne(e_a, 2, args.tsne_perplexity, args.tsne_max_iter)
    ed_tsne = run_tsne(e_d, 2, args.tsne_perplexity, args.tsne_max_iter)

    # ── e_a plots ──────────────────────────────────────────────────
    ea_dir = os.path.join(args.output_dir, "e_a")
    os.makedirs(ea_dir, exist_ok=True)
    print("\nPlotting e_a (anatomy embedding)...")
    plot_ea_by_anatomy(ea_pca,  meta, "PCA",   ea_var,  ea_dir)
    plot_ea_by_patient(ea_pca,  meta, "PCA",   ea_var,  ea_dir)
    if ea_tsne is not None:
        plot_ea_by_anatomy(ea_tsne, meta, "t-SNE", None, ea_dir)
        plot_ea_by_patient(ea_tsne, meta, "t-SNE", None, ea_dir)

    # ── e_d plots ──────────────────────────────────────────────────
    ed_dir = os.path.join(args.output_dir, "e_d")
    os.makedirs(ed_dir, exist_ok=True)
    print("\nPlotting e_d (dose embedding)...")
    # Per-anatomy dose clusters
    for anat in ["lungs", "abdomen"]:
        anat_mask = meta["anatomy"] == anat
        if anat_mask.sum() < 2:
            continue
        sub_e_d = e_d[anat_mask]
        sub_meta = {k: v[anat_mask] for k, v in meta.items()}

        sub_pca, sub_var = run_pca(sub_e_d, 2)
        plot_ed_by_dose(sub_pca, sub_meta, anat, "PCA", sub_var, ed_dir)

        sub_tsne = run_tsne(sub_e_d, 2, args.tsne_perplexity, args.tsne_max_iter)
        if sub_tsne is not None:
            plot_ed_by_dose(sub_tsne, sub_meta, anat, "t-SNE", None, ed_dir)

    # Combined e_d anatomy comparison (using full PCA)
    plot_ed_by_anatomy(ed_pca,  meta, "PCA",   ed_var,  ed_dir)
    if ed_tsne is not None:
        plot_ed_by_anatomy(ed_tsne, meta, "t-SNE", None, ed_dir)

    # Dose trajectory in full e_d PCA space
    plot_dose_trajectory(ed_pca, meta, ed_dir)

    print(f"\nAll plots saved to: {args.output_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
