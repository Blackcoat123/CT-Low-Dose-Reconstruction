import argparse
import os

import numpy as np
from tqdm.auto import tqdm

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
        description="Evaluate a specific MedSEM flow checkpoint without using trainer.test()."
    )
    parser.add_argument("--name", type=str, required=True, help="Checkpoint/output folder name under checkpoints/.")
    parser.add_argument("--epoch", type=int, required=True, help="Checkpoint step to load, e.g. 90000.")
    parser.add_argument("--dataset", type=str, default="mayo_local", help="Dataset label used by PDFDatasetAdapter.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "mayo_dataset")),
        help="Root directory for the local Mayo dataset wrapper.",
    )
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--test_max_items", type=int, default=128, help="Optional cap on evaluated test samples.")
    parser.add_argument("--test_plot_limit", type=int, default=8, help="Number of plots to save.")
    parser.add_argument("--test_log_every", type=int, default=16, help="Progress logging interval during evaluation.")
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
    args.max_grad_norm = 0.0
    args.log_every = 1000
    return args


def evaluate_and_save_outputs(trainer, milestone):
    loader = trainer._build_test_loader()
    trainer.pipeline.eval()
    plt = get_pyplot()

    results_root = os.path.join(trainer.checkpoint_root, f"test_{trainer.pipeline_name}_{milestone}")
    plot_dir = os.path.join(results_root, "plots")
    arrays_root = os.path.join(results_root, "arrays")
    make_dir(results_root)
    make_dir(plot_dir)
    make_dir(arrays_root)

    trainer.logger.info(
        "Evaluation started @ %s | max_items=%s plot_limit=%d sampling=%s",
        milestone,
        trainer.test_max_items if trainer.test_max_items is not None else "all",
        trainer.test_plot_limit,
        getattr(trainer.args, "flow_sampling_steps", "default"),
    )
    trainer.logger.info("Saving per-sample arrays under %s", arrays_root)

    psnr_values = []
    ssim_values = []
    rmse_values = []
    total_items = len(loader)
    if trainer.test_max_items is not None:
        total_items = min(total_items, trainer.test_max_items)

    for index, batch in enumerate(tqdm(loader, total=total_items, desc=f"eval:{trainer.pipeline_name}@{milestone}")):
        batch = trainer._to_device(batch)
        predicted = trainer.pipeline.sample([batch["input"]], batch_size=1, last=True)[-1]
        target = batch["target"]
        input_image = batch["input"]
        sample_name = batch["sample_name"][0]

        psnr = float(compute_psnr(predicted, target))
        ssim = float(compute_ssim(predicted, target))
        rmse = float(compute_rmse(predicted, target))

        psnr_values.append(psnr)
        ssim_values.append(ssim)
        rmse_values.append(rmse)

        input_np = input_image.detach().cpu().float().squeeze().numpy()
        target_np = target.detach().cpu().float().squeeze().numpy()
        predicted_np = predicted.detach().cpu().float().squeeze().numpy()

        sample_dir = os.path.join(arrays_root, sample_name)
        make_dir(sample_dir)
        np.save(os.path.join(sample_dir, "input.npy"), input_np)
        np.save(os.path.join(sample_dir, "target.npy"), target_np)
        np.save(os.path.join(sample_dir, "pred.npy"), predicted_np)

        with open(os.path.join(sample_dir, "metrics.txt"), "w", encoding="ascii") as handle:
            handle.write(f"sample_name={sample_name}\n")
            handle.write(f"psnr={psnr:.6f}\n")
            handle.write(f"ssim={ssim:.6f}\n")
            handle.write(f"rmse={rmse:.6f}\n")

        if index < trainer.test_plot_limit:
            residual = input_image - predicted
            figure, axes = plt.subplots(1, 4, figsize=(14, 4))
            panels = [
                ("target", target_np, "gray"),
                ("input", input_np, "gray"),
                ("pred", predicted_np, "gray"),
                ("res", residual.detach().cpu().float().squeeze().numpy(), "coolwarm"),
            ]
            for ax, (title, image, cmap) in zip(axes, panels):
                if cmap == "coolwarm":
                    vmax = max(float(np.abs(image).max()), 1e-6)
                    ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
                else:
                    ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
                ax.set_title(title)
                ax.axis("off")
            figure.suptitle(f"{sample_name} | PSNR={psnr:.4f} SSIM={ssim:.4f} RMSE={rmse:.4f}")
            figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
            figure.savefig(os.path.join(plot_dir, f"{sample_name}.png"), dpi=150, bbox_inches="tight")
            plt.close(figure)

        if (index + 1) % trainer.test_log_every == 0 or (index + 1) == total_items:
            trainer.logger.info(
                "Evaluation progress @ %s | processed=%d/%d running_psnr=%.4f running_ssim=%.4f running_rmse=%.4f",
                milestone,
                index + 1,
                total_items,
                float(np.mean(psnr_values)),
                float(np.mean(ssim_values)),
                float(np.mean(rmse_values)),
            )

        if trainer.test_max_items is not None and (index + 1) >= trainer.test_max_items:
            break

    metrics = {
        "psnr": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "ssim": float(np.mean(ssim_values)) if ssim_values else float("nan"),
        "rmse": float(np.mean(rmse_values)) if rmse_values else float("nan"),
    }
    trainer.logger.info("Evaluation @ %s | metrics=%s", milestone, metrics)
    trainer.logger.info("Saved per-sample arrays to %s", arrays_root)
    return metrics, arrays_root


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
    metrics, arrays_root = evaluate_and_save_outputs(trainer, milestone=args.epoch)

    print("Evaluation complete")
    print(f"name={args.name}")
    print(f"epoch={args.epoch}")
    print(f"psnr={metrics['psnr']:.6f}")
    print(f"ssim={metrics['ssim']:.6f}")
    print(f"rmse={metrics['rmse']:.6f}")
    print(f"saved_arrays={arrays_root}")


if __name__ == "__main__":
    main()
