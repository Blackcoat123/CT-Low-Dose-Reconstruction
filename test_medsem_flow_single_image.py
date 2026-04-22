from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
os.chdir(SCRIPT_DIR)

from data.pdf_dataset_adapter import PDFDatasetAdapter
from src.da_backbone import ConditionedUnetRes
from src.da_conditioning import build_conditioner
from src.daflow import RectifiedFlowPipeline
from src.pipeline_trainer import (
    PipelineTrainer,
    compute_psnr,
    compute_rmse,
    compute_ssim,
    get_pyplot,
    make_dir,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate one MedSEM flow sample and save detailed plots and arrays."
    )
    parser.add_argument("--name", type=str, required=True, help="Checkpoint/output folder name under checkpoints/.")
    parser.add_argument("--epoch", type=int, required=True, help="Checkpoint step to load, e.g. 90000.")
    parser.add_argument("--dataset", type=str, default="mayo_local", help="Dataset label used by PDFDatasetAdapter.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=os.path.abspath(os.path.join(SCRIPT_DIR, "mayo_dataset")),
        help="Root directory for the local Mayo dataset wrapper.",
    )
    parser.add_argument("--phase", type=str, default="test", help="Dataset split used when resolving sample indices.")
    parser.add_argument("--sample_index", type=int, default=0, help="Dataset sample index used when no path/name is given.")
    parser.add_argument("--sample_name", type=str, default=None, help="Exact sample name, e.g. abdomen_L004_50%%_slice_0000.")
    parser.add_argument("--ldct_path", type=str, default="/DATA/grp9/models/model1/FoundDiff/mayo_dataset/lungs/C002/5%/slice_0001.npy", help="Optional LDCT .npy path for a direct single-image test.")
    parser.add_argument("--hdct_path", type=str, default="/DATA/grp9/models/model1/FoundDiff/mayo_dataset/lungs/C002/HDCT_npy/slice_0001.npy", help="Optional HDCT .npy path. If omitted, it is inferred when possible.")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--trajectory_panels", type=int, default=9, help="How many trajectory frames to show in the summary plot.")
    parser.add_argument(
        "--pretrain_ckpt",
        type=str,
        default="/DATA/grp9/models/model1/FoundDiff/pretrain_output/pretrain_best_ep025.pth",
        help="Path to the MedSEM pretraining checkpoint.",
    )
    parser.add_argument(
        "--medsam_ckpt",
        type=str,
        default="/DATA/grp9/models/FoundDiff/medsam_vit_b.pth",
        help="Path to the MedSAM ViT-B checkpoint.",
    )
    parser.add_argument("--flow_sampling_steps", type=int, default=32, help="Euler steps for rectified-flow sampling.")
    parser.add_argument("--image_size", type=int, default=512, help="Target image size.")
    parser.add_argument("--sum_scale", type=float, default=0.01, help="Noise scale for residual flow initialization.")
    parser.add_argument("--train_lr", type=float, default=2e-4, help="Optimizer LR required by PipelineTrainer init.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    args.is_train = False
    args.train_batch_size = 1
    args.resume_epoch = None
    args.save_and_sample_every = 0
    args.test_every = 0
    args.test_after_step = 0
    args.test_max_items = 1
    args.test_plot_limit = 1
    args.test_log_every = 1
    args.max_grad_norm = 0.0
    args.log_every = 1000
    return args


def to_numpy_image(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().float().numpy()

    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    return array


def ensure_batch_tensor(value: Any) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.from_numpy(np.asarray(value))
    tensor = tensor.float()

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 4:
        raise ValueError(f"Expected 2D/3D/4D image tensor, got shape {tuple(tensor.shape)}")

    return tensor


def to_vis_uint8(array: np.ndarray) -> np.ndarray:
    x = np.asarray(array, dtype=np.float32)
    x_min = float(x.min())
    x_max = float(x.max())
    if abs(x_max - x_min) < 1e-6:
        return np.zeros_like(x, dtype=np.uint8)
    x = (x - x_min) / (x_max - x_min)
    return (x * 255).astype(np.uint8)


def save_array(path: str, array: np.ndarray) -> None:
    np.save(path, np.asarray(array, dtype=np.float32))


def save_png(path: str, array: np.ndarray) -> None:
    Image.fromarray(to_vis_uint8(array)).save(path)


def save_array_and_png(arrays_dir: str, images_dir: str, name: str, array: np.ndarray) -> None:
    save_array(os.path.join(arrays_dir, f"{name}.npy"), array)
    save_png(os.path.join(images_dir, f"{name}.png"), array)


def dataset_sample_name(dataset: PDFDatasetAdapter, index: int) -> str:
    sample_name = dataset.base.load_name(index, sub_dir=1)
    if sample_name.endswith(".npy"):
        sample_name = sample_name[:-4]
    return sample_name


def derive_sample_name(ldct_path: str) -> str:
    slice_name = os.path.splitext(os.path.basename(ldct_path))[0]
    dose_dir = os.path.basename(os.path.dirname(ldct_path))
    patient_id = os.path.basename(os.path.dirname(os.path.dirname(ldct_path)))
    body_part = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ldct_path))))
    return "_".join([body_part, patient_id, dose_dir, slice_name])


def infer_hdct_path(ldct_path: str) -> str:
    patient_dir = os.path.dirname(os.path.dirname(ldct_path))
    candidate = os.path.join(patient_dir, "HDCT_npy", os.path.basename(ldct_path))
    if not os.path.isfile(candidate):
        raise FileNotFoundError(f"Could not infer HDCT path for {ldct_path}")
    return candidate


def find_dataset_index(dataset: PDFDatasetAdapter, args) -> int | None:
    if args.ldct_path:
        expected_ldct = os.path.abspath(args.ldct_path)
        for index, sample_pair in enumerate(dataset.sample_pairs):
            if os.path.abspath(sample_pair["ldct_path"]) == expected_ldct:
                return index
        return None

    if args.sample_name:
        for index in range(len(dataset)):
            if dataset_sample_name(dataset, index) == args.sample_name:
                return index
        raise ValueError(f"Sample name not found in {args.phase}: {args.sample_name}")

    if args.sample_index < 0 or args.sample_index >= len(dataset):
        raise IndexError(f"sample_index {args.sample_index} out of range for dataset of size {len(dataset)}")
    return args.sample_index


def load_sample_from_paths(dataset: PDFDatasetAdapter, ldct_path: str, hdct_path: str):
    raw_input = np.load(ldct_path).astype(np.float32)
    raw_target = np.load(hdct_path).astype(np.float32)

    input_image = raw_input[None, ...] if raw_input.ndim == 2 else raw_input
    target = raw_target[None, ...] if raw_target.ndim == 2 else raw_target

    if dataset.transforms is not None:
        input_image = dataset.transforms[0](input_image)
        target = dataset.transforms[1](target)

    dose_label = float(dataset.base.define_label(ldct_path))
    dose_dir = os.path.basename(os.path.dirname(ldct_path))
    patient_id = os.path.basename(os.path.dirname(os.path.dirname(ldct_path)))
    body_part = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ldct_path))))

    sample = {
        "target": target,
        "input": input_image,
        "dose_label": torch.tensor(dose_label, dtype=torch.float32),
        "dose_value": torch.tensor(1.0 / dose_label, dtype=torch.float32),
        "body_part": body_part,
        "patient_id": patient_id,
        "dose_dir": dose_dir,
        "sample_name": derive_sample_name(ldct_path),
        "ldct_path": ldct_path,
        "hdct_path": hdct_path,
    }
    return sample, to_numpy_image(raw_input), to_numpy_image(raw_target), None, "direct_path"


def resolve_single_sample(dataset: PDFDatasetAdapter, args):
    dataset_index = find_dataset_index(dataset, args)
    if dataset_index is not None:
        sample = dataset[dataset_index]
        raw_target, raw_input, _ = dataset.base.load_raw_pair(dataset_index)
        return sample, to_numpy_image(raw_input), to_numpy_image(raw_target), dataset_index, "dataset"

    if not args.ldct_path:
        raise RuntimeError("Expected ldct_path when dataset lookup does not resolve a sample.")

    ldct_path = os.path.abspath(args.ldct_path)
    hdct_path = os.path.abspath(args.hdct_path) if args.hdct_path else infer_hdct_path(ldct_path)
    return load_sample_from_paths(dataset, ldct_path, hdct_path)


def prepare_batch(sample: dict[str, Any]) -> dict[str, Any]:
    batch = dict(sample)
    batch["target"] = ensure_batch_tensor(sample["target"])
    batch["input"] = ensure_batch_tensor(sample["input"])
    if torch.is_tensor(sample["dose_label"]):
        batch["dose_label"] = sample["dose_label"].reshape(1)
    if torch.is_tensor(sample["dose_value"]):
        batch["dose_value"] = sample["dose_value"].reshape(1)
    return batch


def render_panel(ax, title: str, image: np.ndarray, cmap: str) -> None:
    if cmap == "coolwarm":
        vmax = max(float(np.abs(image).max()), 1e-6)
        ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
    elif cmap == "gray":
        ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
    else:
        ax.imshow(image, cmap=cmap)
    ax.set_title(f"{title}\nmin={float(image.min()):.4f} max={float(image.max()):.4f}", fontsize=10)
    ax.axis("off")


def save_summary_plot(plots_dir: str, sample_name: str, sample_index: int | None, arrays: dict[str, np.ndarray], metrics: dict[str, float]) -> None:
    plt = get_pyplot()
    figure, axes = plt.subplots(2, 4, figsize=(18, 10))

    panels = [
        ("target", arrays["target"], "gray"),
        ("input", arrays["input"], "gray"),
        ("init", arrays["init"], "gray"),
        ("pred", arrays["pred"], "gray"),
        ("abs_error", arrays["abs_error"], "inferno"),
        ("signed_error", arrays["signed_error"], "coolwarm"),
        ("pred_residual", arrays["pred_residual"], "coolwarm"),
        ("true_residual", arrays["true_residual"], "coolwarm"),
    ]

    for ax, (title, image, cmap) in zip(axes.flat, panels):
        render_panel(ax, title, image, cmap)

    index_text = "direct_path" if sample_index is None else str(sample_index)
    figure.suptitle(
        f"{sample_name} | sample_index={index_text} | PSNR={metrics['psnr']:.4f} SSIM={metrics['ssim']:.4f} RMSE={metrics['rmse']:.4f}",
        fontsize=13,
    )
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    figure.savefig(os.path.join(plots_dir, "summary.png"), dpi=150, bbox_inches="tight")
    plt.close(figure)


def pick_trajectory_indices(num_frames: int, num_panels: int) -> list[int]:
    panel_count = max(1, min(num_frames, int(num_panels)))
    raw = np.linspace(0, num_frames - 1, num=panel_count)
    picked = []
    seen = set()
    for value in raw:
        index = int(round(float(value)))
        if index not in seen:
            picked.append(index)
            seen.add(index)
    if (num_frames - 1) not in seen:
        picked.append(num_frames - 1)
    return picked


def save_trajectory_plot(plots_dir: str, sample_name: str, trajectory: np.ndarray, num_panels: int) -> None:
    plt = get_pyplot()
    indices = pick_trajectory_indices(len(trajectory), num_panels)
    cols = min(3, len(indices))
    rows = int(math.ceil(len(indices) / cols))
    figure, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    for ax in axes.flat:
        ax.axis("off")

    last_index = len(trajectory) - 1
    for axis, frame_index in zip(axes.flat, indices):
        image = trajectory[frame_index]
        title = "init" if frame_index == 0 else ("pred" if frame_index == last_index else f"frame_{frame_index:03d}")
        render_panel(axis, title, image, "gray")

    figure.suptitle(f"{sample_name} | flow trajectory", fontsize=13)
    figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    figure.savefig(os.path.join(plots_dir, "trajectory.png"), dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_meta(results_root: str, sample: dict[str, Any], sample_index: int | None, source: str, metrics: dict[str, float], trajectory: np.ndarray, args) -> None:
    meta_path = os.path.join(results_root, "meta.txt")
    lines = [
        f"name={args.name}",
        f"epoch={args.epoch}",
        f"source={source}",
        f"phase={args.phase}",
        f"dataset={args.dataset}",
        f"sample_index={'none' if sample_index is None else sample_index}",
        f"sample_name={sample['sample_name']}",
        f"body_part={sample['body_part']}",
        f"patient_id={sample['patient_id']}",
        f"dose_dir={sample['dose_dir']}",
        f"ldct_path={sample['ldct_path']}",
        f"hdct_path={sample['hdct_path']}",
        f"flow_sampling_steps={args.flow_sampling_steps}",
        f"trajectory_frames={trajectory.shape[0]}",
        f"psnr={metrics['psnr']:.6f}",
        f"ssim={metrics['ssim']:.6f}",
        f"rmse={metrics['rmse']:.6f}",
    ]
    with open(meta_path, "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    set_seed(args.seed)

    conditioner = build_conditioner(
        "medsem",
        pretrain_ckpt=args.pretrain_ckpt,
        medsam_ckpt=args.medsam_ckpt,
    )
    model = ConditionedUnetRes(
        conditioner=conditioner,
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=1,
    )
    pipeline = RectifiedFlowPipeline(
        model,
        image_size=args.image_size,
        sampling_steps=args.flow_sampling_steps,
        sum_scale=args.sum_scale,
    )
    trainer = PipelineTrainer(args, pipeline, pipeline_name="medsem_flow")
    trainer.load(args.epoch)

    dataset = PDFDatasetAdapter(
        phase=args.phase,
        mode=args.dataset,
        data_root=args.data_root,
    )
    sample, raw_input, raw_target, sample_index, source = resolve_single_sample(dataset, args)
    batch = trainer._to_device(prepare_batch(sample))

    with torch.no_grad():
        trajectory_tensors = trainer.pipeline.sample([batch["input"]], batch_size=1, last=False)

    target = batch["target"]
    input_image = batch["input"]
    init = trajectory_tensors[0]
    predicted = trajectory_tensors[-1]

    abs_error = torch.abs(predicted - target)
    signed_error = predicted - target
    pred_residual = input_image - predicted
    true_residual = input_image - target

    metrics = {
        "psnr": float(compute_psnr(predicted, target)),
        "ssim": float(compute_ssim(predicted, target)),
        "rmse": float(compute_rmse(predicted, target)),
    }

    sample_name = sample["sample_name"]
    results_root = os.path.join(
        trainer.checkpoint_root,
        f"single_{trainer.pipeline_name}_{args.epoch}",
        sample_name,
    )
    arrays_dir = os.path.join(results_root, "arrays")
    images_dir = os.path.join(results_root, "images")
    plots_dir = os.path.join(results_root, "plots")
    trajectory_arrays_dir = os.path.join(arrays_dir, "trajectory")
    trajectory_images_dir = os.path.join(images_dir, "trajectory")

    for path in [results_root, arrays_dir, images_dir, plots_dir, trajectory_arrays_dir, trajectory_images_dir]:
        make_dir(path)

    arrays = {
        "raw_input": to_numpy_image(raw_input),
        "raw_target": to_numpy_image(raw_target),
        "input": to_numpy_image(input_image),
        "target": to_numpy_image(target),
        "init": to_numpy_image(init),
        "pred": to_numpy_image(predicted),
        "abs_error": to_numpy_image(abs_error),
        "signed_error": to_numpy_image(signed_error),
        "pred_residual": to_numpy_image(pred_residual),
        "true_residual": to_numpy_image(true_residual),
    }

    for name, array in arrays.items():
        save_array_and_png(arrays_dir, images_dir, name, array)

    trajectory = np.stack([to_numpy_image(frame) for frame in trajectory_tensors], axis=0)
    save_array(os.path.join(arrays_dir, "trajectory.npy"), trajectory)
    for frame_index, frame in enumerate(trajectory):
        save_array(os.path.join(trajectory_arrays_dir, f"frame_{frame_index:03d}.npy"), frame)
        save_png(os.path.join(trajectory_images_dir, f"frame_{frame_index:03d}.png"), frame)

    save_summary_plot(plots_dir, sample_name, sample_index, arrays, metrics)
    save_trajectory_plot(plots_dir, sample_name, trajectory, args.trajectory_panels)
    save_meta(results_root, sample, sample_index, source, metrics, trajectory, args)

    print("Single-image evaluation complete")
    print(f"name={args.name}")
    print(f"epoch={args.epoch}")
    print(f"sample_name={sample_name}")
    print(f"source={source}")
    if sample_index is not None:
        print(f"sample_index={sample_index}")
    print(f"ldct_path={sample['ldct_path']}")
    print(f"hdct_path={sample['hdct_path']}")
    print(f"psnr={metrics['psnr']:.6f}")
    print(f"ssim={metrics['ssim']:.6f}")
    print(f"rmse={metrics['rmse']:.6f}")
    print(f"saved_results={results_root}")


if __name__ == "__main__":
    main()
