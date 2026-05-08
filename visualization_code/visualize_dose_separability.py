#!/usr/bin/env python3
"""
Visualize dose separability from saved pretrain embeddings.

This script consumes the dose-wise artifacts produced by `visualizing.py`:
  by_dose/<dose_slug>/metadata.csv
  by_dose/<dose_slug>/embeddings.npz

It generates plots that compare dose buckets directly, which the existing
per-dose PCA/t-SNE plots cannot do because each saved plot only contains one
dose bucket at a time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Visualize dose separability from precomputed pretrain embeddings."
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=root / "pretrain_visualizations" / "by_dose",
        help="Directory that contains one subdirectory per dose bucket.",
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=root / "pretrain_visualizations" / "dose_separability",
        help="Directory where dose-separability plots and summaries will be saved.",
    )
    parser.add_argument(
        "--feature_mode",
        type=str,
        default="both",
        choices=("ea", "ed", "both"),
        help="Which embedding family to visualize.",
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
    parser.add_argument(
        "--disable_l2_normalize",
        action="store_true",
        help="Disable row-wise L2 normalization before plotting and metrics.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subsampling.")
    parser.add_argument("--dpi", type=int, default=200, help="Saved figure DPI.")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_metadata(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def slugify_name(value: str) -> str:
    return str(value).replace("%", "pct").replace("/", "_").replace(" ", "_")


def l2_normalize(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-12, None)


def subsample_indices(num_points: int, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if max_points <= 0 or num_points <= max_points:
        return np.arange(num_points, dtype=np.int32)
    chosen = rng.choice(num_points, size=max_points, replace=False)
    return np.sort(chosen.astype(np.int32))


def compute_pca(points: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(points) < 2:
        raise ValueError("Need at least 2 points for PCA.")

    mean = points.mean(axis=0, keepdims=True)
    centered = points - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    coords = centered @ components.T

    variances = singular_values ** 2
    total = float(np.sum(variances))
    explained = variances[:n_components] / total if total > 0 else np.zeros(n_components, dtype=np.float32)
    return coords, explained, mean[0], components


def project_with_pca(points: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (points - mean) @ components.T


def ordered_dose_infos(input_root: Path) -> list[dict[str, object]]:
    dose_infos = []
    for dose_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        metadata_path = dose_dir / "metadata.csv"
        embeddings_path = dose_dir / "embeddings.npz"
        if not metadata_path.exists() or not embeddings_path.exists():
            continue

        rows = read_metadata(metadata_path)
        if not rows:
            continue

        dose_name = rows[0]["dose_name"]
        dose_value = float(rows[0]["dose_value"])
        anatomies = sorted({row["anatomy_name"] for row in rows})
        counts = {anatomy: sum(row["anatomy_name"] == anatomy for row in rows) for anatomy in anatomies}
        dose_infos.append(
            {
                "dose_dir": dose_dir,
                "dose_name": dose_name,
                "dose_value": dose_value,
                "counts": counts,
                "anatomies": anatomies,
            }
        )

    dose_infos.sort(key=lambda item: (item["dose_value"], item["dose_name"]))
    return dose_infos


def load_feature_groups(
    dose_infos: list[dict[str, object]],
    feature_name: str,
    l2_normalize_rows: bool,
) -> dict[str, dict[str, object]]:
    grouped: dict[str, dict[str, object]] = {}
    for info in dose_infos:
        dose_dir = Path(info["dose_dir"])
        rows = read_metadata(dose_dir / "metadata.csv")
        embeddings = np.load(dose_dir / "embeddings.npz")[feature_name].astype(np.float32, copy=False)
        if len(rows) != len(embeddings):
            raise ValueError(
                f"Row mismatch for {dose_dir}: metadata has {len(rows)} rows, embeddings has {len(embeddings)} rows."
            )

        if l2_normalize_rows:
            embeddings = l2_normalize(embeddings)

        anatomy_names = np.array([row["anatomy_name"] for row in rows])
        grouped[str(info["dose_name"])] = {
            "dose_value": float(info["dose_value"]),
            "by_anatomy": {},
        }
        for anatomy_name in sorted(set(anatomy_names.tolist())):
            mask = anatomy_names == anatomy_name
            grouped[str(info["dose_name"])]["by_anatomy"][anatomy_name] = embeddings[mask]
    return grouped


def build_dose_palette(dose_names: list[str]) -> dict[str, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("viridis")
    if len(dose_names) == 1:
        return {dose_names[0]: cmap(0.7)}
    return {dose: cmap(idx / (len(dose_names) - 1)) for idx, dose in enumerate(dose_names)}


def anatomy_marker_map(anatomies: list[str]) -> dict[str, str]:
    markers = ["o", "^", "s", "D", "P", "X", "v", "<", ">"]
    return {anatomy: markers[idx % len(markers)] for idx, anatomy in enumerate(anatomies)}


def save_combined_scatter(
    feature_name: str,
    feature_groups: dict[str, dict[str, object]],
    output_dir: Path,
    dose_colors: dict[str, tuple[float, float, float, float]],
    markers: dict[str, str],
    max_points_per_group: int,
    rng: np.random.Generator,
    dpi: int,
) -> dict[str, object]:
    sampled_points = []
    sampled_doses = []
    sampled_anatomies = []

    for dose_name, payload in feature_groups.items():
        for anatomy_name, points in payload["by_anatomy"].items():
            keep = subsample_indices(len(points), max_points_per_group, rng)
            sampled_points.append(points[keep])
            sampled_doses.extend([dose_name] * len(keep))
            sampled_anatomies.extend([anatomy_name] * len(keep))

    if not sampled_points:
        return {}

    points = np.concatenate(sampled_points, axis=0)
    coords, explained, mean, components = compute_pca(points, 2)
    sampled_doses_arr = np.array(sampled_doses)
    sampled_anatomies_arr = np.array(sampled_anatomies)
    
    full_doses = list(feature_groups.keys())
    full_centroids = []
    for d in full_doses:
        all_d_pts = []
        for a, pts in feature_groups[d]["by_anatomy"].items():
            if len(pts) > 0:
                all_d_pts.append(pts)
        if all_d_pts:
            full_centroids.append(np.concatenate(all_d_pts, axis=0).mean(axis=0))
    centroid_coords = np.stack([project_with_pca(center[None, :], mean, components)[0] for center in full_centroids], axis=0)

    fig, ax = plt.subplots(figsize=(10, 8))
    for anatomy_name in sorted(markers):
        anatomy_mask = sampled_anatomies_arr == anatomy_name
        for dose_name in feature_groups:
            mask = anatomy_mask & (sampled_doses_arr == dose_name)
            if not np.any(mask):
                continue
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=12,
                alpha=0.45,
                c=[dose_colors[dose_name]],
                marker=markers[anatomy_name],
                linewidths=0,
            )

    # Plot Centroids and trajectory
    ax.plot(centroid_coords[:, 0], centroid_coords[:, 1], color="black", linewidth=1.5, alpha=0.85, zorder=4)
    for idx, dose_name in enumerate(full_doses):
        ax.scatter(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            s=120,
            c=[dose_colors[dose_name]],
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
            marker='X'
        )
        ax.text(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            f" {dose_name}",
            fontsize=8,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
            zorder=6
        )

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    ax.set_title(f"{feature_name} combined PCA: color=dose, marker=anatomy")

    dose_handles = [
        Line2D([0], [0], marker="o", color="w", label=dose, markerfacecolor=dose_colors[dose], markersize=7)
        for dose in feature_groups
    ]
    anatomy_handles = [
        Line2D([0], [0], marker=markers[name], color="black", label=name, linestyle="", markersize=7)
        for name in sorted(markers)
    ]
    legend1 = ax.legend(handles=dose_handles, title="Dose", loc="upper right", frameon=True, fontsize=8)
    ax.add_artist(legend1)
    ax.legend(handles=anatomy_handles, title="Anatomy", loc="lower right", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "combined_pca_2d_by_dose.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "combined_pca_explained_variance_ratio": [float(x) for x in explained.tolist()],
        "num_points_in_combined_scatter": int(len(points)),
    }


def anatomy_dose_metrics(
    anatomy_name: str,
    dose_sequence: list[str],
    feature_groups: dict[str, dict[str, object]],
) -> dict[str, object]:
    doses = []
    centroids = []
    spreads = []
    counts = []

    for dose_name in dose_sequence:
        points = feature_groups[dose_name]["by_anatomy"].get(anatomy_name)
        if points is None or len(points) == 0:
            continue
        centroid = points.mean(axis=0)
        spread = float(np.linalg.norm(points - centroid, axis=1).mean())
        doses.append(dose_name)
        centroids.append(centroid)
        spreads.append(spread)
        counts.append(int(len(points)))

    if not doses:
        return {}

    centroids_arr = np.stack(centroids, axis=0)
    dose_values = np.array([float(feature_groups[dose]["dose_value"]) for dose in doses], dtype=np.float32)
    weights = np.array(counts, dtype=np.float32)
    overall_centroid = np.average(centroids_arr, axis=0, weights=weights)

    within_ss = 0.0
    between_ss = 0.0
    for dose_name, centroid, count in zip(doses, centroids, counts):
        points = feature_groups[dose_name]["by_anatomy"][anatomy_name]
        within_ss += float(((points - centroid) ** 2).sum())
        between_ss += count * float(((centroid - overall_centroid) ** 2).sum())

    fisher = between_ss / max(within_ss, 1e-12)

    pairwise = np.zeros((len(doses), len(doses)), dtype=np.float32)
    pairwise_gaps = []
    pairwise_distances = []
    for i in range(len(doses)):
        for j in range(i + 1, len(doses)):
            distance = float(np.linalg.norm(centroids_arr[i] - centroids_arr[j]))
            pairwise[i, j] = pairwise[j, i] = distance
            pairwise_distances.append(distance)
            pairwise_gaps.append(abs(float(dose_values[i] - dose_values[j])))

    corr = float("nan")
    if len(pairwise_distances) >= 2 and np.std(pairwise_distances) > 0 and np.std(pairwise_gaps) > 0:
        corr = float(np.corrcoef(pairwise_distances, pairwise_gaps)[0, 1])

    centroid_gap_over_spread = float(np.mean(pairwise_distances) / max(np.mean(spreads), 1e-12)) if pairwise_distances else 0.0

    axis = centroids_arr[-1] - centroids_arr[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        centered = centroids_arr - centroids_arr.mean(axis=0, keepdims=True)
        _, _, _, components = compute_pca(centered, 1)
        axis = components[0]
        axis_norm = float(np.linalg.norm(axis))
    axis = axis / max(axis_norm, 1e-12)
    baseline = centroids_arr[0]
    centroid_projections = [float(np.dot(centroid - baseline, axis)) for centroid in centroids_arr]

    return {
        "doses": doses,
        "dose_values": [float(x) for x in dose_values.tolist()],
        "counts": counts,
        "mean_within_spreads": [float(x) for x in spreads],
        "centroid_gap_over_spread": centroid_gap_over_spread,
        "fisher_ratio": float(fisher),
        "pair_distance_vs_dose_gap_corr": corr,
        "pairwise_centroid_distances": [[float(x) for x in row] for row in pairwise.tolist()],
        "centroid_axis_projections": {dose: projection for dose, projection in zip(doses, centroid_projections)},
    }


def save_anatomy_scatter_and_trajectory(
    feature_name: str,
    anatomy_name: str,
    dose_sequence: list[str],
    feature_groups: dict[str, dict[str, object]],
    output_dir: Path,
    dose_colors: dict[str, tuple[float, float, float, float]],
    max_points_per_group: int,
    rng: np.random.Generator,
    dpi: int,
) -> dict[str, object]:
    sampled_points = []
    sampled_doses = []
    full_centroids = []
    full_doses = []

    for dose_name in dose_sequence:
        points = feature_groups[dose_name]["by_anatomy"].get(anatomy_name)
        if points is None or len(points) == 0:
            continue
        keep = subsample_indices(len(points), max_points_per_group, rng)
        sampled_points.append(points[keep])
        sampled_doses.extend([dose_name] * len(keep))
        full_centroids.append(points.mean(axis=0))
        full_doses.append(dose_name)

    if not sampled_points:
        return {}

    sample_matrix = np.concatenate(sampled_points, axis=0)
    coords, explained, mean, components = compute_pca(sample_matrix, 2)
    centroid_coords = np.stack([project_with_pca(center[None, :], mean, components)[0] for center in full_centroids], axis=0)

    fig, ax = plt.subplots(figsize=(10, 8))
    sampled_doses_arr = np.array(sampled_doses)
    start = 0
    for points, dose_name in zip(sampled_points, full_doses):
        end = start + len(points)
        mask = sampled_doses_arr[start:end] == dose_name
        ax.scatter(
            coords[start:end][mask, 0],
            coords[start:end][mask, 1],
            s=12,
            alpha=0.35,
            c=[dose_colors[dose_name]],
            linewidths=0,
            label=dose_name,
        )
        start = end

    ax.plot(centroid_coords[:, 0], centroid_coords[:, 1], color="black", linewidth=1.5, alpha=0.85)
    for idx, dose_name in enumerate(full_doses):
        ax.scatter(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            s=90,
            c=[dose_colors[dose_name]],
            edgecolors="black",
            linewidths=0.8,
            zorder=3,
        )
        ax.text(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            f" {dose_name}",
            fontsize=8,
            ha="left",
            va="center",
        )

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    ax.set_title(f"{feature_name} dose PCA within {anatomy_name}")

    handles = [
        Line2D([0], [0], marker="o", color="w", label=dose, markerfacecolor=dose_colors[dose], markersize=7)
        for dose in full_doses
    ]
    ax.legend(handles=handles, title="Dose", loc="best", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "pca_2d_by_dose.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "anatomy_pca_explained_variance_ratio": [float(x) for x in explained.tolist()],
        "num_points_in_anatomy_scatter": int(len(sample_matrix)),
    }


def save_anatomy_scatter_and_trajectory_3d(
    feature_name: str,
    anatomy_name: str,
    dose_sequence: list[str],
    feature_groups: dict[str, dict[str, object]],
    output_dir: Path,
    dose_colors: dict[str, tuple[float, float, float, float]],
    max_points_per_group: int,
    rng: np.random.Generator,
    dpi: int,
) -> dict[str, object]:
    sampled_points = []
    full_centroids = []
    full_doses = []

    for dose_name in dose_sequence:
        points = feature_groups[dose_name]["by_anatomy"].get(anatomy_name)
        if points is None or len(points) == 0:
            continue
        keep = subsample_indices(len(points), max_points_per_group, rng)
        sampled_points.append(points[keep])
        full_centroids.append(points.mean(axis=0))
        full_doses.append(dose_name)

    if not sampled_points:
        return {}

    sample_matrix = np.concatenate(sampled_points, axis=0)
    coords, explained, mean, components = compute_pca(sample_matrix, 3)
    centroid_coords = np.stack([project_with_pca(center[None, :], mean, components)[0] for center in full_centroids], axis=0)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    start = 0
    for points, dose_name in zip(sampled_points, full_doses):
        end = start + len(points)
        ax.scatter(
            coords[start:end, 0],
            coords[start:end, 1],
            coords[start:end, 2],
            s=10,
            alpha=0.28,
            c=[dose_colors[dose_name]],
            linewidths=0,
            depthshade=True,
        )
        start = end

    ax.plot(
        centroid_coords[:, 0],
        centroid_coords[:, 1],
        centroid_coords[:, 2],
        color="black",
        linewidth=1.5,
        alpha=0.9,
    )
    for idx, dose_name in enumerate(full_doses):
        ax.scatter(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            centroid_coords[idx, 2],
            s=90,
            c=[dose_colors[dose_name]],
            edgecolors="black",
            linewidths=0.8,
            depthshade=False,
            zorder=3,
        )
        ax.text(
            centroid_coords[idx, 0],
            centroid_coords[idx, 1],
            centroid_coords[idx, 2],
            f" {dose_name}",
            fontsize=8,
        )

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    ax.set_zlabel(f"PC3 ({explained[2] * 100:.1f}% var)")
    ax.set_title(f"{feature_name} dose PCA 3D within {anatomy_name}")

    handles = [
        Line2D([0], [0], marker="o", color="w", label=dose, markerfacecolor=dose_colors[dose], markersize=7)
        for dose in full_doses
    ]
    ax.legend(handles=handles, title="Dose", loc="best", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "pca_3d_by_dose.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "anatomy_pca_3d_explained_variance_ratio": [float(x) for x in explained.tolist()],
    }


def save_axis_boxplot(
    feature_name: str,
    anatomy_name: str,
    dose_sequence: list[str],
    feature_groups: dict[str, dict[str, object]],
    output_dir: Path,
    dose_colors: dict[str, tuple[float, float, float, float]],
    max_points_per_dose: int,
    rng: np.random.Generator,
    dpi: int,
) -> dict[str, object]:
    available_doses = []
    centroids = []
    for dose_name in dose_sequence:
        points = feature_groups[dose_name]["by_anatomy"].get(anatomy_name)
        if points is None or len(points) == 0:
            continue
        available_doses.append(dose_name)
        centroids.append(points.mean(axis=0))

    if not available_doses:
        return {}

    centroids_arr = np.stack(centroids, axis=0)
    axis = centroids_arr[-1] - centroids_arr[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        centered = centroids_arr - centroids_arr.mean(axis=0, keepdims=True)
        _, _, _, components = compute_pca(centered, 1)
        axis = components[0]
        axis_norm = float(np.linalg.norm(axis))
    axis = axis / max(axis_norm, 1e-12)
    baseline = centroids_arr[0]

    sampled_projections = []
    centroid_means = []
    for dose_name in available_doses:
        points = feature_groups[dose_name]["by_anatomy"][anatomy_name]
        projections = (points - baseline) @ axis
        centroid_means.append(float(projections.mean()))
        keep = subsample_indices(len(points), max_points_per_dose, rng)
        sampled_projections.append(projections[keep])

    fig, ax = plt.subplots(figsize=(11, 6))
    box = ax.boxplot(sampled_projections, patch_artist=True, widths=0.6, showfliers=False)
    for patch, dose_name in zip(box["boxes"], available_doses):
        patch.set_facecolor(dose_colors[dose_name])
        patch.set_alpha(0.6)
        patch.set_edgecolor("black")
    for median in box["medians"]:
        median.set_color("black")
        median.set_linewidth(1.2)

    x_positions = np.arange(1, len(available_doses) + 1)
    ax.plot(x_positions, centroid_means, color="black", marker="o", linewidth=1.5, label="Centroid mean")
    ax.set_xticks(x_positions, available_doses)
    ax.set_ylabel("Projection on low-dose -> high-dose centroid axis")
    ax.set_title(f"{feature_name} dose-axis projection within {anatomy_name}")
    ax.legend(loc="best", frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "dose_axis_boxplot.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "centroid_mean_projections": {dose: value for dose, value in zip(available_doses, centroid_means)},
    }


def save_centroid_heatmap(
    feature_name: str,
    anatomy_name: str,
    metrics: dict[str, object],
    output_dir: Path,
    dpi: int,
) -> None:
    doses = metrics["doses"]
    matrix = np.array(metrics["pairwise_centroid_distances"], dtype=np.float32)

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="magma")
    ax.set_xticks(np.arange(len(doses)), doses, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(doses)), doses)
    ax.set_title(f"{feature_name} centroid distances across dose ({anatomy_name})")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=7, color="white")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "centroid_distance_heatmap.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_summary_json(path: Path, payload: dict[str, object]) -> None:
    with open(path, "w", encoding="ascii") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_root)

    dose_infos = ordered_dose_infos(args.input_root)
    if not dose_infos:
        raise RuntimeError(f"No valid dose directories were found under {args.input_root}")

    dose_sequence = [str(info["dose_name"]) for info in dose_infos]
    dose_colors = build_dose_palette(dose_sequence)
    rng = np.random.default_rng(args.seed)

    feature_names = []
    if args.feature_mode in {"ea", "both"}:
        feature_names.append("e_a")
    if args.feature_mode in {"ed", "both"}:
        feature_names.append("e_d")

    run_summary = {
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "dose_sequence": dose_sequence,
        "feature_summaries": {},
    }

    for feature_name in feature_names:
        feature_output_dir = args.output_root / feature_name
        ensure_dir(feature_output_dir)

        feature_groups = load_feature_groups(
            dose_infos=dose_infos,
            feature_name=feature_name,
            l2_normalize_rows=not args.disable_l2_normalize,
        )
        anatomies = sorted(
            {
                anatomy_name
                for payload in feature_groups.values()
                for anatomy_name in payload["by_anatomy"].keys()
            }
        )
        markers = anatomy_marker_map(anatomies)

        feature_summary = {
            "feature_name": feature_name,
            "combined": save_combined_scatter(
                feature_name=feature_name,
                feature_groups=feature_groups,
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
            anatomy_output_dir = feature_output_dir / slugify_name(anatomy_name)
            ensure_dir(anatomy_output_dir)

            metrics = anatomy_dose_metrics(anatomy_name, dose_sequence, feature_groups)
            scatter_summary = save_anatomy_scatter_and_trajectory(
                feature_name=feature_name,
                anatomy_name=anatomy_name,
                dose_sequence=dose_sequence,
                feature_groups=feature_groups,
                output_dir=anatomy_output_dir,
                dose_colors=dose_colors,
                max_points_per_group=args.max_points_per_group,
                rng=rng,
                dpi=args.dpi,
            )
            scatter_3d_summary = {}
            if feature_name == "e_d":
                scatter_3d_summary = save_anatomy_scatter_and_trajectory_3d(
                    feature_name=feature_name,
                    anatomy_name=anatomy_name,
                    dose_sequence=dose_sequence,
                    feature_groups=feature_groups,
                    output_dir=anatomy_output_dir,
                    dose_colors=dose_colors,
                    max_points_per_group=args.max_points_per_group,
                    rng=rng,
                    dpi=args.dpi,
                )
            projection_summary = save_axis_boxplot(
                feature_name=feature_name,
                anatomy_name=anatomy_name,
                dose_sequence=dose_sequence,
                feature_groups=feature_groups,
                output_dir=anatomy_output_dir,
                dose_colors=dose_colors,
                max_points_per_dose=args.max_boxplot_points_per_dose,
                rng=rng,
                dpi=args.dpi,
            )
            save_centroid_heatmap(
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
            save_summary_json(anatomy_output_dir / "summary.json", anatomy_summary)

        run_summary["feature_summaries"][feature_name] = feature_summary
        save_summary_json(feature_output_dir / "summary.json", feature_summary)

    save_summary_json(args.output_root / "summary.json", run_summary)
    print(f"Saved dose-separability outputs to: {args.output_root}")


if __name__ == "__main__":
    main()
