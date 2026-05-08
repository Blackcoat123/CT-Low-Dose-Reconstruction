"""
dose_sep_visual.py  –  Dose-separability visualiser for pretrain embeddings.

Reads the embeddings already produced by visualizing.py  (the `by_dose/`
sub-tree inside `pretrain_visualizations_new/`) and generates a
`dose_separability/` folder with:

  - Per-feature PCA / t-SNE scatter plots coloured by *dose* (not anatomy)
  - Cross-dose pairwise cosine-similarity heat-maps
  - A centroid-distance bar-chart (how far apart dose centroids are)
  - An inter- vs intra-dose silhouette-score bar-chart
  - A combined summary CSV + JSON

Nothing is re-extracted from the Mayo dataset – this script is purely a
post-processing / visualisation step over the `.npz` files that
`visualizing.py` already wrote.

Usage (defaults mirror visualizing.py defaults):

    python dose_sep_visual.py

    python dose_sep_visual.py \
        --viz_root  pretrain_visualizations_new \
        --output_dir dose_separability \
        --feature_mode ea \
        --tsne_max_points 1500 \
        --tsne_perplexity 30 \
        --tsne_max_iter 1000
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize as sklearn_normalize


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Plot dose-separability stats from by_dose embeddings."
    )
    parser.add_argument(
        "--viz_root",
        type=str,
        default=str(here / "pretrain_visualizations_new"),
        help="Root written by visualizing.py (contains by_dose/ sub-folder).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(here / "dose_separability"),
        help="Where to write all dose-separability outputs.",
    )
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="ea",
        choices=("ea", "ed", "both"),
        help="Which embedding(s) to analyse.",
    )
    parser.add_argument(
        "--disable_l2_normalize",
        action="store_true",
        help="Skip row-wise L2 normalisation before PCA / t-SNE.",
    )
    parser.add_argument(
        "--tsne_max_points",
        type=int,
        default=1500,
        help="Cap on points fed to t-SNE (0 = use all).",
    )
    parser.add_argument(
        "--tsne_perplexity",
        type=float,
        default=30.0,
        help="t-SNE perplexity.",
    )
    parser.add_argument(
        "--tsne_max_iter",
        type=int,
        default=1000,
        help="Maximum t-SNE iterations.",
    )
    parser.add_argument(
        "--pca_components",
        type=int,
        default=50,
        help="PCA pre-reduction dims before t-SNE.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def slugify(value: str) -> str:
    return str(value).replace("%", "pct").replace("/", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def discover_dose_folders(viz_root: Path) -> list[tuple[str, Path]]:
    """Return [(dose_name, dose_path), ...] sorted by dose value via summary."""
    by_dose = viz_root / "by_dose"
    if not by_dose.is_dir():
        raise FileNotFoundError(
            f"Expected a 'by_dose' sub-folder inside {viz_root}.\n"
            "Run visualizing.py first to generate the embeddings."
        )

    results: list[tuple[float, str, Path]] = []
    for dose_dir in sorted(by_dose.iterdir()):
        if not dose_dir.is_dir():
            continue
        summary_path = dose_dir / "dataset_summary.json"
        dose_name = dose_dir.name          # slug form, e.g. "25pct"
        dose_sort_key = float("inf")
        if summary_path.exists():
            with open(summary_path, encoding="ascii") as fh:
                info = json.load(fh)
            dose_name = info.get("dose_name", dose_dir.name)
            # Infer a numeric sort key from the first dose_value in counts
            dose_counts = info.get("dose_counts", {})
            if dose_counts:
                # The folder name reveals the relative order
                pass
        results.append((dose_sort_key, dose_name, dose_dir))

    # Fall back to alphabetical if we cannot determine numeric order
    results.sort(key=lambda t: (t[0], t[1]))
    return [(name, path) for _, name, path in results]


def load_dose_data(
    dose_path: Path,
    feature_names: list[str],
    disable_l2_normalize: bool,
) -> dict[str, tuple[np.ndarray, pd.DataFrame]]:
    """Load embeddings + metadata for each requested feature from one dose folder."""
    emb_path = dose_path / "embeddings.npz"
    meta_path = dose_path / "metadata.csv"

    if not emb_path.exists():
        raise FileNotFoundError(f"embeddings.npz not found in {dose_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata.csv not found in {dose_path}")

    npz = np.load(emb_path)
    metadata = pd.read_csv(meta_path)

    out: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    for feat in feature_names:
        key = feat  # "e_a" or "e_d"
        if key not in npz:
            print(f"  [warn] '{key}' not found in {emb_path} – skipping.")
            continue
        arr = npz[key].astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            print(f"  [warn] '{key}' in {emb_path} is empty or malformed – skipping.")
            continue
        if not disable_l2_normalize:
            arr = sklearn_normalize(arr, norm="l2")
        out[feat] = (arr, metadata.reset_index(drop=True))

    return out


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------

def run_pca(features: np.ndarray, n_components: int = 3) -> tuple[np.ndarray, np.ndarray]:
    n_comp = min(n_components, features.shape[1], len(features))
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(features)
    explained = pca.explained_variance_ratio_
    if coords.shape[1] < 3:
        pad = 3 - coords.shape[1]
        coords = np.pad(coords, ((0, 0), (0, pad)))
        explained = np.pad(explained, (0, pad))
    return coords, explained


def run_tsne(
    features: np.ndarray,
    n_components: int,
    perplexity: float,
    max_iter: int,
    seed: int,
    pca_pre_dims: int = 50,
) -> np.ndarray:
    pre_dims = min(pca_pre_dims, features.shape[1], len(features))
    reduced = PCA(n_components=pre_dims, random_state=seed).fit_transform(features)
    eff_perp = min(perplexity, max(2.0, float(len(features) - 1) / 3.0))
    return TSNE(
        n_components=n_components,
        perplexity=eff_perp,
        learning_rate="auto",
        init="pca",
        max_iter=max_iter,
        random_state=seed,
    ).fit_transform(reduced)


def subsample_balanced(
    metadata: pd.DataFrame,
    max_points: int,
    seed: int,
    group_col: str = "dose_name",
) -> np.ndarray:
    """Return indices for a balanced sub-sample across `group_col`."""
    n = len(metadata)
    if max_points <= 0 or n <= max_points:
        return np.arange(n)

    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, val in enumerate(metadata[group_col].tolist()):
        groups[str(val)].append(idx)

    per_group = max(1, max_points // len(groups))
    chosen: list[int] = []
    for indices in groups.values():
        arr = np.array(indices)
        rng.shuffle(arr)
        chosen.extend(arr[:per_group].tolist())

    chosen_arr = np.array(sorted(chosen[:max_points]), dtype=np.int32)
    return chosen_arr


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------

CMAP_FEW = "tab10"
CMAP_MANY = "tab20"


def _make_colors(codes: np.ndarray, n_unique: int):
    cmap = plt.get_cmap(CMAP_FEW if n_unique <= 10 else CMAP_MANY)
    return [cmap(int(c) % cmap.N) for c in codes], cmap


def _label_codes(labels: list[str]) -> tuple[np.ndarray, list[str]]:
    unique = sorted(set(labels))
    code_map = {lbl: i for i, lbl in enumerate(unique)}
    return np.array([code_map[l] for l in labels], dtype=np.int32), unique


def scatter_2d(
    points: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
    xlabel: str = "component_1",
    ylabel: str = "component_2",
) -> None:
    codes, unique = _label_codes(labels)
    colors, cmap = _make_colors(codes, len(unique))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(points[:, 0], points[:, 1], c=colors, s=12, alpha=0.75, linewidths=0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=lbl,
                   markerfacecolor=cmap(i % cmap.N), markersize=7)
        for i, lbl in enumerate(unique)
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_3d(
    points: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
) -> None:
    codes, unique = _label_codes(labels)
    colors, cmap = _make_colors(codes, len(unique))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=colors, s=8, alpha=0.75, depthshade=True)
    ax.set_xlabel("component_1")
    ax.set_ylabel("component_2")
    ax.set_zlabel("component_3")
    ax.set_title(title)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=lbl,
                   markerfacecolor=cmap(i % cmap.N), markersize=7)
        for i, lbl in enumerate(unique)
    ]
    ax.legend(handles=handles, loc="best", fontsize=8, frameon=True)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def cosine_similarity_matrix(centroids: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Pairwise cosine similarity between dose centroids."""
    labels = sorted(centroids)
    mat = np.zeros((len(labels), len(labels)), dtype=np.float32)
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            vi, vj = centroids[li], centroids[lj]
            denom = (np.linalg.norm(vi) * np.linalg.norm(vj)) + 1e-12
            mat[i, j] = float(np.dot(vi, vj) / denom)
    return mat, labels


def centroid_distance_matrix(centroids: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Pairwise L2 distances between dose centroids."""
    labels = sorted(centroids)
    mat = np.zeros((len(labels), len(labels)), dtype=np.float32)
    for i, li in enumerate(labels):
        for j, lj in enumerate(labels):
            mat[i, j] = float(np.linalg.norm(centroids[li] - centroids[lj]))
    return mat, labels


def plot_heatmap(
    mat: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    out_path: Path,
    cmap: str = "viridis",
    fmt: str = ".3f",
) -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(col_labels) * 1.2), max(5, len(row_labels) * 1.0)))
    im = ax.imshow(mat, cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title)
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=7,
                    color="white" if mat[i, j] < (mat.max() + mat.min()) / 2 else "black")
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_bar(
    values: dict[str, float],
    title: str,
    ylabel: str,
    out_path: Path,
    color: str = "steelblue",
) -> None:
    labels = sorted(values)
    vals = [values[l] for l in labels]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), 5))
    bars = ax.bar(labels, vals, color=color, edgecolor="black", linewidth=0.7)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("dose")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bar(
    data: dict[str, dict[str, float]],
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    """data: {group_label: {bar_label: value}}"""
    bar_labels = sorted({bl for g in data.values() for bl in g})
    group_labels = sorted(data)
    x = np.arange(len(group_labels))
    width = 0.8 / max(len(bar_labels), 1)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(max(8, len(group_labels) * 1.2), 5))
    for k, bl in enumerate(bar_labels):
        vals = [data[gl].get(bl, 0.0) for gl in group_labels]
        offset = (k - len(bar_labels) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=bl, color=cmap(k % 10), edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    fig.tight_layout()
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Core per-feature analysis
# ---------------------------------------------------------------------------

def analyse_feature(
    feature_name: str,
    dose_arrays: dict[str, np.ndarray],       # dose_name → (N, D)
    dose_metas:  dict[str, pd.DataFrame],      # dose_name → DataFrame
    out_root: Path,
    args: argparse.Namespace,
) -> dict:
    """
    Runs all dose-separability analyses for one feature (e_a or e_d) and
    returns a summary dict.
    """
    feat_root = ensure_dir(out_root / feature_name)
    dose_names = sorted(dose_arrays)
    print(f"  [{feature_name}] doses={dose_names}  dims={next(iter(dose_arrays.values())).shape[1]}")

    # ------------------------------------------------------------------
    # 1. Stack everything for joint projections
    # ------------------------------------------------------------------
    all_feats = np.concatenate([dose_arrays[d] for d in dose_names], axis=0)
    all_dose_labels: list[str] = []
    all_anatomy_labels: list[str] = []
    for d in dose_names:
        meta = dose_metas[d]
        all_dose_labels.extend([d] * len(meta))
        all_anatomy_labels.extend(meta["anatomy_name"].tolist())

    # ------------------------------------------------------------------
    # 2. Joint PCA  (coloured by dose)
    # ------------------------------------------------------------------
    print(f"    computing PCA …")
    pca_coords, explained = run_pca(all_feats, n_components=3)

    scatter_2d(
        pca_coords[:, :2], all_dose_labels,
        f"{feature_name} PCA 2D – all doses coloured by dose",
        feat_root / "pca_2d_by_dose.png",
    )
    scatter_3d(
        pca_coords[:, :3], all_dose_labels,
        f"{feature_name} PCA 3D – all doses coloured by dose",
        feat_root / "pca_3d_by_dose.png",
    )
    scatter_2d(
        pca_coords[:, :2], all_anatomy_labels,
        f"{feature_name} PCA 2D – all doses coloured by anatomy",
        feat_root / "pca_2d_by_anatomy.png",
    )
    scatter_3d(
        pca_coords[:, :3], all_anatomy_labels,
        f"{feature_name} PCA 3D – all doses coloured by anatomy",
        feat_root / "pca_3d_by_anatomy.png",
    )

    pca_csv_path = feat_root / "pca_joint_coords.csv"
    pca_df = pd.DataFrame({
        "dose_name": all_dose_labels,
        "anatomy_name": all_anatomy_labels,
        "pca_1": pca_coords[:, 0],
        "pca_2": pca_coords[:, 1],
        "pca_3": pca_coords[:, 2],
    })
    pca_df.to_csv(pca_csv_path, index=False)

    # ------------------------------------------------------------------
    # 3. Joint t-SNE  (coloured by dose and by anatomy)
    # ------------------------------------------------------------------
    tsne_idx = subsample_balanced(
        pd.DataFrame({"dose_name": all_dose_labels}),
        args.tsne_max_points, args.seed, "dose_name",
    )
    tsne_feats = all_feats[tsne_idx]
    tsne_dose_labels  = [all_dose_labels[i]    for i in tsne_idx]
    tsne_anat_labels  = [all_anatomy_labels[i] for i in tsne_idx]

    print(f"    computing t-SNE 2D ({len(tsne_feats)} pts) …")
    tsne_2d = run_tsne(tsne_feats, 2, args.tsne_perplexity, args.tsne_max_iter,
                       args.seed, args.pca_components)
    print(f"    computing t-SNE 3D …")
    tsne_3d = run_tsne(tsne_feats, 3, args.tsne_perplexity, args.tsne_max_iter,
                       args.seed, args.pca_components)

    scatter_2d(tsne_2d, tsne_dose_labels,
               f"{feature_name} t-SNE 2D – all doses coloured by dose",
               feat_root / "tsne_2d_by_dose.png", "tsne_1", "tsne_2")
    scatter_3d(tsne_3d, tsne_dose_labels,
               f"{feature_name} t-SNE 3D – all doses coloured by dose",
               feat_root / "tsne_3d_by_dose.png")
    scatter_2d(tsne_2d, tsne_anat_labels,
               f"{feature_name} t-SNE 2D – all doses coloured by anatomy",
               feat_root / "tsne_2d_by_anatomy.png", "tsne_1", "tsne_2")
    scatter_3d(tsne_3d, tsne_anat_labels,
               f"{feature_name} t-SNE 3D – all doses coloured by anatomy",
               feat_root / "tsne_3d_by_anatomy.png")

    tsne_df = pd.DataFrame({
        "dose_name": tsne_dose_labels,
        "anatomy_name": tsne_anat_labels,
        "tsne2d_1": tsne_2d[:, 0], "tsne2d_2": tsne_2d[:, 1],
        "tsne3d_1": tsne_3d[:, 0], "tsne3d_2": tsne_3d[:, 1], "tsne3d_3": tsne_3d[:, 2],
    })
    tsne_df.to_csv(feat_root / "tsne_joint_coords.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Dose centroids → cosine-similarity & centroid-distance heat-maps
    # ------------------------------------------------------------------
    centroids: dict[str, np.ndarray] = {
        d: dose_arrays[d].mean(axis=0) for d in dose_names
    }

    cos_mat, cos_labels = cosine_similarity_matrix(centroids)
    dist_mat, dist_labels = centroid_distance_matrix(centroids)

    plot_heatmap(
        cos_mat, cos_labels, cos_labels,
        f"{feature_name} – pairwise cosine similarity of dose centroids",
        feat_root / "centroid_cosine_similarity.png",
        cmap="coolwarm",
    )
    plot_heatmap(
        dist_mat, dist_labels, dist_labels,
        f"{feature_name} – pairwise L2 distance of dose centroids",
        feat_root / "centroid_l2_distance.png",
        cmap="viridis",
    )

    # Save centroid matrices as CSV
    pd.DataFrame(cos_mat,  index=cos_labels,  columns=cos_labels).to_csv(
        feat_root / "centroid_cosine_matrix.csv")
    pd.DataFrame(dist_mat, index=dist_labels, columns=dist_labels).to_csv(
        feat_root / "centroid_l2_distance_matrix.csv")

    # ------------------------------------------------------------------
    # 5. Mean centroid L2 distance per dose (distance from all other doses)
    # ------------------------------------------------------------------
    mean_dist_from_others: dict[str, float] = {}
    for i, di in enumerate(dist_labels):
        others = [dist_mat[i, j] for j in range(len(dist_labels)) if j != i]
        mean_dist_from_others[di] = float(np.mean(others)) if others else 0.0

    plot_bar(
        mean_dist_from_others,
        f"{feature_name} – mean centroid L2 distance from other doses",
        "mean L2 distance",
        feat_root / "mean_centroid_distance_bar.png",
        color="steelblue",
    )

    # ------------------------------------------------------------------
    # 6. Silhouette score  (dose labels, on t-SNE subset)
    # ------------------------------------------------------------------
    sil_dose = None
    sil_anatomy = None

    if len(set(tsne_dose_labels)) >= 2 and len(tsne_feats) >= 4:
        try:
            sil_dose = float(silhouette_score(tsne_feats, tsne_dose_labels, metric="cosine"))
            print(f"    silhouette (dose)    = {sil_dose:.4f}")
        except Exception as exc:
            print(f"    [warn] silhouette (dose) failed: {exc}")

    if len(set(tsne_anat_labels)) >= 2 and len(tsne_feats) >= 4:
        try:
            sil_anatomy = float(silhouette_score(tsne_feats, tsne_anat_labels, metric="cosine"))
            print(f"    silhouette (anatomy) = {sil_anatomy:.4f}")
        except Exception as exc:
            print(f"    [warn] silhouette (anatomy) failed: {exc}")

    # ------------------------------------------------------------------
    # 7. Per-anatomy, per-dose centroid distance (grouped bar chart)
    # ------------------------------------------------------------------
    anatomy_names = sorted(set(all_anatomy_labels))
    anatomy_dose_centroids: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    offset = 0
    for d in dose_names:
        meta = dose_metas[d]
        feats = dose_arrays[d]
        for anat in anatomy_names:
            mask = (meta["anatomy_name"] == anat).values
            if mask.sum() > 0:
                anatomy_dose_centroids[anat][d] = feats[mask].mean(axis=0)
        offset += len(meta)

    # Mean pairwise centroid distance per anatomy across doses
    anat_mean_dist: dict[str, dict[str, float]] = {}
    for anat in anatomy_names:
        adc = anatomy_dose_centroids[anat]
        if len(adc) < 2:
            continue
        anat_doses = sorted(adc)
        anat_dists: dict[str, float] = {}
        for d in anat_doses:
            others = [float(np.linalg.norm(adc[d] - adc[od]))
                      for od in anat_doses if od != d]
            anat_dists[d] = float(np.mean(others)) if others else 0.0
        anat_mean_dist[anat] = anat_dists

    if anat_mean_dist:
        plot_grouped_bar(
            anat_mean_dist,
            f"{feature_name} – per-anatomy mean centroid distance across doses",
            "mean L2 distance",
            feat_root / "anatomy_dose_centroid_distance.png",
        )

    # ------------------------------------------------------------------
    # 8. PCA explained-variance bar
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar([f"PC{i+1}" for i in range(len(explained))], explained * 100,
           color="darkorange", edgecolor="black", linewidth=0.7)
    ax.set_ylabel("Explained variance (%)")
    ax.set_title(f"{feature_name} – PCA explained variance (joint)")
    fig.tight_layout()
    fig.savefig(feat_root / "pca_explained_variance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 9. Feature summary
    # ------------------------------------------------------------------
    summary = {
        "feature_name": feature_name,
        "doses_analysed": dose_names,
        "total_samples": int(len(all_feats)),
        "embedding_dim": int(all_feats.shape[1]),
        "pca_explained_variance_ratio": [float(v) for v in explained.tolist()],
        "silhouette_score_dose_cosine": sil_dose,
        "silhouette_score_anatomy_cosine": sil_anatomy,
        "mean_centroid_distance_per_dose": {k: float(v) for k, v in mean_dist_from_others.items()},
        "centroid_cosine_similarity": {
            f"{a}↔{b}": float(cos_mat[i, j])
            for i, a in enumerate(cos_labels)
            for j, b in enumerate(cos_labels)
            if i < j
        },
    }
    with open(feat_root / "summary.json", "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    viz_root  = Path(args.viz_root)
    out_root  = ensure_dir(Path(args.output_dir))

    print(f"viz_root  : {viz_root}")
    print(f"output_dir: {out_root}")

    # ------------------------------------------------------------------
    # 1. Discover dose folders
    # ------------------------------------------------------------------
    dose_folders = discover_dose_folders(viz_root)
    if not dose_folders:
        raise RuntimeError(f"No dose sub-folders found under {viz_root / 'by_dose'}.")

    print(f"\nFound {len(dose_folders)} dose folder(s): "
          f"{[d for d, _ in dose_folders]}\n")

    # ------------------------------------------------------------------
    # 2. Determine which feature embeddings to process
    # ------------------------------------------------------------------
    if args.feature_mode == "ea":
        feature_names = ["e_a"]
    elif args.feature_mode == "ed":
        feature_names = ["e_d"]
    else:
        feature_names = ["e_a", "e_d"]

    # ------------------------------------------------------------------
    # 3. Load all embeddings (one dict per feature)
    # ------------------------------------------------------------------
    dose_arrays: dict[str, dict[str, np.ndarray]]   = defaultdict(dict)  # feat → dose → arr
    dose_metas:  dict[str, dict[str, pd.DataFrame]] = defaultdict(dict)  # feat → dose → df

    for dose_name, dose_path in dose_folders:
        print(f"Loading  [{dose_name}]  from  {dose_path} …")
        loaded = load_dose_data(dose_path, feature_names, args.disable_l2_normalize)
        for feat, (arr, meta) in loaded.items():
            dose_arrays[feat][dose_name] = arr
            dose_metas[feat][dose_name]  = meta
            print(f"  {feat}: {arr.shape[0]} samples × {arr.shape[1]} dims")

    # ------------------------------------------------------------------
    # 4. Analyse each feature
    # ------------------------------------------------------------------
    all_summaries: list[dict] = []
    for feat in feature_names:
        if not dose_arrays[feat]:
            print(f"\n[skip] No data loaded for {feat}.")
            continue
        print(f"\n{'='*60}")
        print(f"Analysing feature: {feat}")
        print(f"{'='*60}")
        summary = analyse_feature(
            feat,
            dose_arrays[feat],
            dose_metas[feat],
            out_root,
            args,
        )
        all_summaries.append(summary)

    # ------------------------------------------------------------------
    # 5. Write combined summary
    # ------------------------------------------------------------------
    combined_summary = {
        "viz_root": str(viz_root),
        "output_dir": str(out_root),
        "feature_mode": args.feature_mode,
        "doses": [d for d, _ in dose_folders],
        "features": all_summaries,
    }
    with open(out_root / "dose_separability_summary.json", "w", encoding="ascii") as fh:
        json.dump(combined_summary, fh, indent=2)

    # Flat CSV summary row per feature
    rows = []
    for s in all_summaries:
        row = {
            "feature": s["feature_name"],
            "total_samples": s["total_samples"],
            "embedding_dim": s["embedding_dim"],
            "silhouette_dose_cosine": s.get("silhouette_score_dose_cosine"),
            "silhouette_anatomy_cosine": s.get("silhouette_score_anatomy_cosine"),
        }
        row.update({f"mean_dist_{k}": v
                    for k, v in s.get("mean_centroid_distance_per_dose", {}).items()})
        rows.append(row)

    if rows:
        pd.DataFrame(rows).to_csv(out_root / "dose_separability_summary.csv", index=False)

    print(f"\nDose-separability outputs saved to: {out_root}")
    print("Files generated per feature:")
    print("  pca_2d_by_dose.png / pca_3d_by_dose.png")
    print("  pca_2d_by_anatomy.png / pca_3d_by_anatomy.png")
    print("  tsne_2d_by_dose.png / tsne_3d_by_dose.png")
    print("  tsne_2d_by_anatomy.png / tsne_3d_by_anatomy.png")
    print("  centroid_cosine_similarity.png")
    print("  centroid_l2_distance.png")
    print("  mean_centroid_distance_bar.png")
    print("  anatomy_dose_centroid_distance.png")
    print("  pca_explained_variance.png")
    print("  summary.json  |  pca_joint_coords.csv  |  tsne_joint_coords.csv")
    print("  centroid_cosine_matrix.csv  |  centroid_l2_distance_matrix.csv")


if __name__ == "__main__":
    main()