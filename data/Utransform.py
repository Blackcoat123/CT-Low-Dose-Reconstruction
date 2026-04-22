#!/usr/bin/env python3
"""
Utransform.py

CT/Npy preprocessing debugger.

This script helps diagnose whether your .npy volumes/slices are:
- already normalized,
- true HU values,
- being over-clamped,
- being scaled twice,
- or being visualized with the wrong window.

It produces:
1) numeric stats
2) a multi-panel image comparison
3) histograms
4) a compact textual diagnosis

Usage:
  python Utransform.py --npy /path/to/slice.npy --out_dir ./debug_out
  python Utransform.py --npy input.npy --ref target.npy --out_dir ./debug_out

Optional:
  --min_hu -1000 --max_hu 2000
  --percentile_low 0.5 --percentile_high 99.5
"""

import argparse
import os
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


@dataclass
class Stats:
    name: str
    shape: tuple
    dtype: str
    min: float
    max: float
    mean: float
    std: float
    p01: float
    p05: float
    p50: float
    p95: float
    p99: float
    below_min_pct: float
    above_max_pct: float


def ensure_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim > 3:
        # Try to reduce to a displayable slice if the file is a volume/batch
        arr = arr.reshape(arr.shape[-2], arr.shape[-1])
    return arr.astype(np.float32, copy=False)


def load_npy(path: str) -> np.ndarray:
    arr = np.load(path)
    return ensure_2d(arr)


def compute_stats(arr: np.ndarray, name: str, min_hu: float, max_hu: float) -> Stats:
    arr = np.asarray(arr, dtype=np.float32)
    flat = arr.reshape(-1)
    return Stats(
        name=name,
        shape=arr.shape,
        dtype=str(arr.dtype),
        min=float(np.min(flat)),
        max=float(np.max(flat)),
        mean=float(np.mean(flat)),
        std=float(np.std(flat)),
        p01=float(np.percentile(flat, 1)),
        p05=float(np.percentile(flat, 5)),
        p50=float(np.percentile(flat, 50)),
        p95=float(np.percentile(flat, 95)),
        p99=float(np.percentile(flat, 99)),
        below_min_pct=float(np.mean(flat < min_hu) * 100.0),
        above_max_pct=float(np.mean(flat > max_hu) * 100.0),
    )


def clamp_hu(arr: np.ndarray, min_hu: float, max_hu: float) -> np.ndarray:
    return np.clip(arr, min_hu, max_hu).astype(np.float32, copy=False)


def minmax_norm(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if abs(mx - mn) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def window_norm(arr: np.ndarray, min_hu: float, max_hu: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    return (arr - min_hu) / (max_hu - min_hu)


def percentile_norm(arr: np.ndarray, low: float, high: float, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(arr, low))
    hi = float(np.percentile(arr, high))
    if abs(hi - lo) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def zscore_norm(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr))
    if sigma < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mu) / sigma


def to_display(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if abs(mx - mn) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mn) / (mx - mn), 0.0, 1.0)


def diagnose(arr: np.ndarray, min_hu: float, max_hu: float) -> str:
    flat = arr.reshape(-1).astype(np.float32)
    mn = float(flat.min())
    mx = float(flat.max())
    p01 = float(np.percentile(flat, 1))
    p99 = float(np.percentile(flat, 99))

    msg = []
    msg.append(f"min={mn:.3f}, max={mx:.3f}, p01={p01:.3f}, p99={p99:.3f}")
    msg.append(f"window=[{min_hu}, {max_hu}]")

    # Heuristic checks
    if 0.0 <= mn and mx <= 1.5:
        msg.append("LIKELY ALREADY NORMALIZED (0..1-ish). Do NOT clamp as HU again.")
    elif -1.5 <= mn and mx <= 1.5:
        msg.append("LIKELY CENTERED / NORMALIZED (about -1..1). Verify transform order.")
    elif mx <= 255 and mn >= 0:
        msg.append("LIKELY IMAGE BYTE RANGE, not HU. Check whether npy stores display values.")
    else:
        out_low = np.mean(flat < min_hu) * 100.0
        out_high = np.mean(flat > max_hu) * 100.0
        msg.append(f"HU-like data. Outside window: below={out_low:.2f}%, above={out_high:.2f}%")

        # If most values fall in a much narrower band, dynamic range may be poor
        spread = p99 - p01
        if spread < 150:
            msg.append("VERY NARROW HU SPREAD. Image will look dark/flat after windowing.")
        elif spread < 500:
            msg.append("MODERATE HU SPREAD. Window choice may be too wide for display.")

    return "\n".join(msg)


def plot_grid(arrays, titles, out_path, cmap="gray"):
    n = len(arrays)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for i, (arr, title) in enumerate(zip(arrays, titles)):
        ax = axes[0, i]
        ax.imshow(arr, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

        ax2 = axes[1, i]
        flat = arr.reshape(-1)
        ax2.hist(flat, bins=128)
        ax2.set_title(f"{title} hist")
        ax2.set_xlim(-0.2, 1.2)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_single_comparison(arr, out_path, min_hu, max_hu, percentile_low, percentile_high):
    variants = [
        ("raw_to_display", to_display(arr)),
        (f"clamp[{min_hu},{max_hu}]_display", to_display(clamp_hu(arr, min_hu, max_hu))),
        (f"window_norm[{min_hu},{max_hu}]", to_display(window_norm(arr, min_hu, max_hu))),
        (f"percentile_{percentile_low}_{percentile_high}", to_display(percentile_norm(arr, percentile_low, percentile_high))),
        ("minmax_over_array", to_display(minmax_norm(arr))),
        ("zscore_display", to_display(zscore_norm(arr))),
    ]
    arrays = [v[1] for v in variants]
    titles = [v[0] for v in variants]
    plot_grid(arrays, titles, out_path)


def compare_two(arr_a, arr_b, out_path, min_hu, max_hu, percentile_low, percentile_high):
    variants = [
        ("A raw_to_display", to_display(arr_a)),
        ("A clamp_display", to_display(clamp_hu(arr_a, min_hu, max_hu))),
        ("A window_norm", to_display(window_norm(arr_a, min_hu, max_hu))),
        ("B raw_to_display", to_display(arr_b)),
        ("B clamp_display", to_display(clamp_hu(arr_b, min_hu, max_hu))),
        ("B window_norm", to_display(window_norm(arr_b, min_hu, max_hu))),
    ]
    arrays = [v[1] for v in variants]
    titles = [v[0] for v in variants]
    plot_grid(arrays, titles, out_path)


def write_report(path, arr, min_hu, max_hu, percentile_low, percentile_high):
    stats = compute_stats(arr, "input", min_hu, max_hu)
    with open(path, "w", encoding="utf-8") as f:
        f.write("=== CT / NPY DEBUG REPORT ===\n\n")
        f.write(f"shape: {stats.shape}\n")
        f.write(f"dtype: {stats.dtype}\n")
        f.write(f"min: {stats.min:.6f}\n")
        f.write(f"max: {stats.max:.6f}\n")
        f.write(f"mean: {stats.mean:.6f}\n")
        f.write(f"std: {stats.std:.6f}\n")
        f.write(f"p01: {stats.p01:.6f}\n")
        f.write(f"p05: {stats.p05:.6f}\n")
        f.write(f"p50: {stats.p50:.6f}\n")
        f.write(f"p95: {stats.p95:.6f}\n")
        f.write(f"p99: {stats.p99:.6f}\n")
        f.write(f"below_min_pct({min_hu}): {stats.below_min_pct:.4f}%\n")
        f.write(f"above_max_pct({max_hu}): {stats.above_max_pct:.4f}%\n\n")
        f.write("=== DIAGNOSIS ===\n")
        f.write(diagnose(arr, min_hu, max_hu))
        f.write("\n\n")
        f.write("=== PREPROCESSING VARIANTS TO TRY ===\n")
        f.write(f"1) raw -> display\n")
        f.write(f"2) clamp [{min_hu},{max_hu}] -> display\n")
        f.write(f"3) window_norm [{min_hu},{max_hu}]\n")
        f.write(f"4) percentile_norm [{percentile_low},{percentile_high}]\n")
        f.write("5) minmax over whole array\n")
        f.write("6) zscore -> display\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npy", required=True, help="Path to input .npy file")
    parser.add_argument("--ref", default=None, help="Optional second .npy file for comparison")
    parser.add_argument("--out_dir", default="./utransform_debug", help="Output directory")
    parser.add_argument("--min_hu", type=float, default=-1000.0)
    parser.add_argument("--max_hu", type=float, default=2000.0)
    parser.add_argument("--percentile_low", type=float, default=0.5)
    parser.add_argument("--percentile_high", type=float, default=99.5)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    arr = load_npy(args.npy)
    report_path = os.path.join(args.out_dir, "report.txt")
    fig_path = os.path.join(args.out_dir, "variants.png")

    print(diagnose(arr, args.min_hu, args.max_hu))
    write_report(report_path, arr, args.min_hu, args.max_hu, args.percentile_low, args.percentile_high)
    save_single_comparison(
        arr,
        fig_path,
        args.min_hu,
        args.max_hu,
        args.percentile_low,
        args.percentile_high,
    )

    if args.ref is not None:
        ref = load_npy(args.ref)
        ref_fig_path = os.path.join(args.out_dir, "compare_ref.png")
        compare_two(
            arr,
            ref,
            ref_fig_path,
            args.min_hu,
            args.max_hu,
            args.percentile_low,
            args.percentile_high,
        )
        print(f"Reference comparison saved to: {ref_fig_path}")

    print(f"Report saved to: {report_path}")
    print(f"Variant visualization saved to: {fig_path}")


if __name__ == "__main__":
    main()