import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from ema_pytorch import EMA
from PIL import Image

from src.DADiff import ResidualDiffusion, UnetRes, set_seed
from src.util import compute_psnr, compute_rmse, compute_ssim


# Legacy checkpoint diagnostic script.
# This script is intentionally honest about old checkpoints trained before the
# PDFDataset B-target fix. It does not try to "repair" them.

HDCT_PATH = "/DATA/grp9/models/model1/FoundDiff/mayo_dataset/abdomen/L170/HDCT_npy/slice_0004.npy"
LDCT_PATH = "/DATA/grp9/models/model1/FoundDiff/mayo_dataset/abdomen/L170/5%/slice_0004.npy"
CHECKPOINT_PATH = "/DATA/grp9/models/model1/FoundDiff/checkpoints/FoundDiff/sample/model-60.pt"
OUTPUT_ROOT = "/DATA/grp9/models/model1/FoundDiff/checkpoints/FoundDiff/manual_test_legacy_diagnostic"
LEGACY_BROKEN_TARGET_CHECKPOINT = True
LEGACY_INPUT_FORMULA = "clip((x_raw - 24.0) / 3000.0, 0.0, 1.0)"


def make_dir(path):
    os.makedirs(path, exist_ok=True)


def make_dirs(paths):
    for path in paths:
        make_dir(path)


def derive_sample_name(ldct_path):
    slice_name = os.path.splitext(os.path.basename(ldct_path))[0]
    dose_dir = os.path.basename(os.path.dirname(ldct_path))
    patient_id = os.path.basename(os.path.dirname(os.path.dirname(ldct_path)))
    body_part = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ldct_path))))
    return "_".join([body_part, patient_id, dose_dir, slice_name])


def to_vis_uint8(array):
    x = np.asarray(array, dtype=np.float32)
    x_min = float(x.min())
    x_max = float(x.max())
    if abs(x_max - x_min) < 1e-6:
        return np.zeros_like(x, dtype=np.uint8)
    x = (x - x_min) / (x_max - x_min)
    return (x * 255).astype(np.uint8)


def legacy_normalize_ldct(x_raw):
    return np.clip((x_raw - 24.0) / 3000.0, 0.0, 1.0).astype(np.float32)


def save_array_and_png(root, folder_name, sample_name, array):
    folder = os.path.join(root, folder_name)
    make_dir(folder)
    np.save(os.path.join(folder, sample_name + ".npy"), array)
    Image.fromarray(to_vis_uint8(array)).save(os.path.join(folder, sample_name + ".png"))


def build_model():
    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=1,
        condition=True,
        objective="pred_res",
        test_res_or_noise="res",
    )

    diffusion = ResidualDiffusion(
        model,
        image_size=512,
        timesteps=1000,
        sampling_timesteps=2,
        objective="pred_res",
        loss_type="l2",
        condition=True,
        sum_scale=0.01,
    )
    return diffusion


def save_meta(root, sample_name, meta_lines):
    meta_dir = os.path.join(root, "meta")
    make_dir(meta_dir)
    meta_path = os.path.join(meta_dir, sample_name + ".txt")
    with open(meta_path, "w", encoding="ascii") as handle:
        handle.write("\n".join(meta_lines) + "\n")


def save_diagnostic_plot(root, sample_name, x_raw, x_model_input, y_true_raw, y_pred, res_pred):
    plot_dir = os.path.join(root, "plots")
    make_dir(plot_dir)

    abs_error = np.abs(y_pred - y_true_raw)
    signed_error = y_pred - y_true_raw
    true_residual = x_model_input - y_true_raw

    figure, axes = plt.subplots(2, 4, figsize=(18, 10))
    figure.suptitle("Legacy Diagnostic Only: pre-fix checkpoint trained with broken B targets", fontsize=14)

    first_row = [
        ("x_raw", x_raw, "gray"),
        ("x_model_input", x_model_input, "gray"),
        ("y_true_raw", y_true_raw, "gray"),
        ("y_pred", y_pred, "gray"),
    ]
    second_row = [
        ("abs_error |y_pred - y_true_raw|", abs_error, "inferno"),
        ("signed_error y_pred - y_true_raw", signed_error, "bwr"),
        ("res_pred x_model_input - y_pred", res_pred, "bwr"),
        ("true_residual x_model_input - y_true_raw", true_residual, "bwr"),
    ]

    for col_index, (title, image, cmap) in enumerate(first_row):
        ax = axes[0, col_index]
        ax.imshow(image, cmap=cmap)
        ax.set_title(f"{title}\nmin={image.min():.4f}, max={image.max():.4f}")
        ax.axis("off")

    for col_index, (title, image, cmap) in enumerate(second_row):
        ax = axes[1, col_index]
        if cmap == "bwr":
            vmax = float(np.max(np.abs(image)))
            if vmax < 1e-6:
                vmax = 1e-6
            ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            ax.imshow(image, cmap=cmap)
        ax.set_title(f"{title}\nmin={image.min():.4f}, max={image.max():.4f}")
        ax.axis("off")

    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(os.path.join(plot_dir, sample_name + "_legacy_diagnostic.png"), dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    set_seed(10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folders = [
        os.path.join(OUTPUT_ROOT, "x_raw"),
        os.path.join(OUTPUT_ROOT, "x_model_input"),
        os.path.join(OUTPUT_ROOT, "y_true_raw"),
        os.path.join(OUTPUT_ROOT, "y_pred"),
        os.path.join(OUTPUT_ROOT, "res_pred"),
        os.path.join(OUTPUT_ROOT, "meta"),
        os.path.join(OUTPUT_ROOT, "plots"),
    ]
    make_dirs([OUTPUT_ROOT] + folders)

    sample_name = derive_sample_name(LDCT_PATH)

    print("=" * 80)
    print("LEGACY CHECKPOINT DIAGNOSTIC MODE")
    print("This checkpoint was trained before the PDFDataset B-target fix.")
    print("Results are diagnostic only.")
    print("No short test-time conversion can make this a trustworthy clean-CT model.")
    print("Retraining from scratch with the fixed dataset is required for final use.")
    print("=" * 80)

    x_raw = np.load(LDCT_PATH).astype(np.float32)
    y_true_raw = np.load(HDCT_PATH).astype(np.float32)
    x_model_input = legacy_normalize_ldct(x_raw)

    x_tensor = torch.from_numpy(x_model_input)[None, None].to(device)
    y_true_tensor = torch.from_numpy(y_true_raw)[None, None].to(device)

    diffusion = build_model().to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    diffusion.load_state_dict(checkpoint["model"])

    ema = EMA(diffusion, beta=0.995)
    ema.load_state_dict(checkpoint["ema"])
    ema.ema_model.init()
    ema.to(device)
    ema.ema_model.to(device)
    ema.ema_model.eval()

    with torch.no_grad():
        y_pred_tensor = list(ema.ema_model.sample([x_tensor], batch_size=1, last=True))[-1]

    res_pred_tensor = x_tensor - y_pred_tensor

    legacy_diagnostic_psnr = compute_psnr(y_pred_tensor, y_true_tensor).item()
    legacy_diagnostic_ssim = compute_ssim(y_pred_tensor, y_true_tensor).item()
    legacy_diagnostic_rmse = compute_rmse(y_pred_tensor, y_true_tensor).item()

    y_pred = y_pred_tensor.squeeze(0).squeeze(0).detach().cpu().numpy()
    res_pred = res_pred_tensor.squeeze(0).squeeze(0).detach().cpu().numpy()

    save_array_and_png(OUTPUT_ROOT, "x_raw", sample_name, x_raw)
    save_array_and_png(OUTPUT_ROOT, "x_model_input", sample_name, x_model_input)
    save_array_and_png(OUTPUT_ROOT, "y_true_raw", sample_name, y_true_raw)
    save_array_and_png(OUTPUT_ROOT, "y_pred", sample_name, y_pred)
    save_array_and_png(OUTPUT_ROOT, "res_pred", sample_name, res_pred)
    save_diagnostic_plot(OUTPUT_ROOT, sample_name, x_raw, x_model_input, y_true_raw, y_pred, res_pred)

    meta_lines = [
        f"checkpoint_path={CHECKPOINT_PATH}",
        f"legacy_broken_target_checkpoint={LEGACY_BROKEN_TARGET_CHECKPOINT}",
        f"ldct_path={LDCT_PATH}",
        f"hdct_path={HDCT_PATH}",
        f"legacy_input_formula={LEGACY_INPUT_FORMULA}",
        "warning=this checkpoint is invalid for final denoising claims because it was trained with broken B targets",
        f"x_raw_min={float(x_raw.min())}",
        f"x_raw_max={float(x_raw.max())}",
        f"x_model_input_min={float(x_model_input.min())}",
        f"x_model_input_max={float(x_model_input.max())}",
        f"y_true_raw_min={float(y_true_raw.min())}",
        f"y_true_raw_max={float(y_true_raw.max())}",
        f"y_pred_min={float(y_pred.min())}",
        f"y_pred_max={float(y_pred.max())}",
        f"res_pred_min={float(res_pred.min())}",
        f"res_pred_max={float(res_pred.max())}",
        f"legacy_diagnostic_psnr={legacy_diagnostic_psnr}",
        f"legacy_diagnostic_ssim={legacy_diagnostic_ssim}",
        f"legacy_diagnostic_rmse={legacy_diagnostic_rmse}",
    ]
    save_meta(OUTPUT_ROOT, sample_name, meta_lines)

    print(f"hdct_path: {HDCT_PATH}")
    print(f"ldct_path: {LDCT_PATH}")
    print(f"checkpoint_path: {CHECKPOINT_PATH}")
    print(f"device: {device}")
    print(f"x_raw min/max: {float(x_raw.min()):.6f} / {float(x_raw.max()):.6f}")
    print(f"x_model_input min/max: {float(x_model_input.min()):.6f} / {float(x_model_input.max()):.6f}")
    print(f"y_true_raw min/max: {float(y_true_raw.min()):.6f} / {float(y_true_raw.max()):.6f}")
    print(f"y_pred min/max: {float(y_pred.min()):.6f} / {float(y_pred.max()):.6f}")
    print(f"res_pred min/max: {float(res_pred.min()):.6f} / {float(res_pred.max()):.6f}")
    print(f"legacy_diagnostic_psnr: {legacy_diagnostic_psnr:.6f}")
    print(f"legacy_diagnostic_ssim: {legacy_diagnostic_ssim:.6f}")
    print(f"legacy_diagnostic_rmse: {legacy_diagnostic_rmse:.6f}")
    print(f"saved outputs under: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
