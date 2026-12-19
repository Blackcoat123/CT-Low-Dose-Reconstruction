from __future__ import annotations

import logging
import os
import random
from typing import Dict, Iterable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.pdf_dataset_adapter import PDFDatasetAdapter
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def build_logger(log_path: str, name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def make_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_rmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(F.mse_loss(prediction, target, reduction="mean"))


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    mse = F.mse_loss(prediction, target, reduction="mean").clamp(min=1e-12)
    return 10.0 * torch.log10(torch.tensor(max_val, device=prediction.device, dtype=prediction.dtype) ** 2 / mse)


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    pred_mean = prediction.mean()
    target_mean = target.mean()
    pred_var = prediction.var(unbiased=False)
    target_var = target.var(unbiased=False)
    covariance = ((prediction - pred_mean) * (target - target_mean)).mean()

    numerator = (2 * pred_mean * target_mean + c1) * (2 * covariance + c2)
    denominator = (pred_mean.pow(2) + target_mean.pow(2) + c1) * (pred_var + target_var + c2)
    return numerator / denominator.clamp(min=1e-12)


class PipelineTrainer:
    def __init__(self, args, pipeline: torch.nn.Module, pipeline_name: str) -> None:
        self.args = args
        self.pipeline = pipeline
        self.pipeline_name = pipeline_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline.to(self.device)
        self.test_every = max(0, int(getattr(self.args, "test_every", 0)))
        test_max_items = getattr(self.args, "test_max_items", None)
        self.test_max_items = int(test_max_items) if test_max_items and int(test_max_items) > 0 else None
        self.test_plot_limit = max(0, int(getattr(self.args, "test_plot_limit", 0)))
        self.test_log_every = max(1, int(getattr(self.args, "test_log_every", 50)))

        self.checkpoint_root = os.path.join("checkpoints", self.args.name)
        self.sample_dir = os.path.join(self.checkpoint_root, "sample")
        make_dir(self.sample_dir)
        make_dir(self.checkpoint_root)

        log_name = "train.log" if self.args.is_train else "test.log"
        self.logger = build_logger(
            os.path.join(self.checkpoint_root, log_name),
            name=f"{self.args.name}_{self.pipeline_name}",
        )
        self.step = 0

        self.optimizer = Adam(
            [parameter for parameter in self.pipeline.parameters() if parameter.requires_grad],
            lr=self.args.train_lr,
            betas=(0.9, 0.99),
        )

        self.train_loader = None
        self.test_loader = None
        if self.args.is_train:
            train_dataset = PDFDatasetAdapter(
                phase="train512",
                mode=self.args.dataset,
                data_root=self.args.data_root,
            )
            self.train_loader = cycle(
                DataLoader(
                    train_dataset,
                    batch_size=self.args.train_batch_size,
                    shuffle=True,
                    num_workers=self.args.num_workers,
                    pin_memory=torch.cuda.is_available(),
                )
            )

    def _build_test_loader(self):
        if self.test_loader is None:
            dataset = PDFDatasetAdapter(
                phase="test",
                mode=self.args.dataset,
                data_root=self.args.data_root,
            )
            self.test_loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
        return self.test_loader

    def _to_device(self, batch: Dict[str, object]) -> Dict[str, object]:
        moved = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                tensor = value.to(self.device)
                if key in {"target", "input"} and tensor.ndim == 4 and tensor.shape[-1] != self.args.image_size:
                    tensor = F.interpolate(
                        tensor,
                        size=(self.args.image_size, self.args.image_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                moved[key] = tensor
            else:
                moved[key] = value
        return moved

    def save(self, milestone: int) -> None:
        path = os.path.join(self.sample_dir, f"model-{milestone}.pt")
        torch.save(
            {
                "step": self.step,
                "model": self.pipeline.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "pipeline_name": self.pipeline_name,
            },
            path,
        )
        self.logger.info("Saved checkpoint to %s", path)

    def load(self, milestone: int) -> None:
        path = os.path.join(self.sample_dir, f"model-{milestone}.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        data = torch.load(path, map_location=self.device)
        self.pipeline.load_state_dict(data["model"], strict=True)
        self.optimizer.load_state_dict(data["optimizer"])
        self.step = int(data.get("step", 0))
        self.logger.info("Loaded checkpoint from %s", path)

    @torch.no_grad()
    def _save_preview(self, batch: Dict[str, object], milestone: int) -> None:
        plt = get_pyplot()
        self.pipeline.eval()
        target = batch["target"]
        input_image = batch["input"]
        predicted = self.pipeline.sample([input_image], batch_size=input_image.shape[0], last=True)[-1]
        residual = (input_image - predicted)[0, 0].detach().cpu().float().numpy()

        target_np = target[0, 0].detach().cpu().float().numpy()
        input_np = input_image[0, 0].detach().cpu().float().numpy()
        predicted_np = predicted[0, 0].detach().cpu().float().numpy()

        figure, axes = plt.subplots(1, 4, figsize=(14, 4))
        panels = [
            ("target", target_np, "gray"),
            ("input", input_np, "gray"),
            ("pred", predicted_np, "gray"),
            ("res", residual, "coolwarm"),
        ]
        for ax, (title, image, cmap) in zip(axes, panels):
            if cmap == "coolwarm":
                vmax = max(float(np.abs(image).max()), 1e-6)
                ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
            else:
                ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_title(title)
            ax.axis("off")
        figure.tight_layout()
        output_path = os.path.join(self.sample_dir, f"sample-{milestone}.png")
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        self.logger.info("Saved preview to %s", output_path)

    def train(self) -> None:
        if self.train_loader is None:
            raise RuntimeError("Training loader is not initialized")

        if self.args.resume_epoch is not None:
            self.load(self.args.resume_epoch)

        progress = tqdm(total=self.args.train_num_steps, initial=self.step, desc=self.pipeline_name)
        while self.step < self.args.train_num_steps:
            batch = self._to_device(next(self.train_loader))
            self.pipeline.train()
            losses = self.pipeline([batch["target"], batch["input"]])
            total_loss = sum(losses)

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if self.args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.pipeline.parameters(), self.args.max_grad_norm)
            self.optimizer.step()

            self.step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{float(total_loss.detach().item()):.6f}")

            if self.step % self.args.log_every == 0 or self.step == 1:
                loss_values = [float(loss.detach().item()) for loss in losses]
                self.logger.info("step=%d total_loss=%.6f losses=%s", self.step, float(total_loss.detach().item()), loss_values)

            sample_due = (
                self.args.save_and_sample_every > 0
                and self.step % self.args.save_and_sample_every == 0
            )
            if sample_due:
                self.save(self.step)
                self._save_preview(batch, self.step)

            test_due = (
                self.test_every > 0
                and self.step > self.args.test_after_step
                and self.step % self.test_every == 0
            )
            if test_due:
                self.evaluate(milestone=self.step)

        progress.close()
        self.save(self.step)

    @torch.no_grad()
    def evaluate(self, milestone: Optional[int] = None) -> Dict[str, float]:
        loader = self._build_test_loader()
        self.pipeline.eval()
        plt = get_pyplot()

        if milestone is None:
            milestone = self.args.epoch

        results_root = os.path.join(self.checkpoint_root, f"test_{self.pipeline_name}_{milestone}")
        plot_dir = os.path.join(results_root, "plots")
        make_dir(plot_dir)
        self.logger.info(
            "Evaluation started @ %s | max_items=%s plot_limit=%d sampling=%s",
            milestone,
            self.test_max_items if self.test_max_items is not None else "all",
            self.test_plot_limit,
            getattr(self.args, "flow_sampling_steps", getattr(self.args, "sampling_timesteps", "default")),
        )

        psnr_values = []
        ssim_values = []
        rmse_values = []
        total_items = len(loader)
        if self.test_max_items is not None:
            total_items = min(total_items, self.test_max_items)

        for index, batch in enumerate(tqdm(loader, total=total_items, desc=f"eval:{self.pipeline_name}@{milestone}")):
            batch = self._to_device(batch)
            predicted = self.pipeline.sample([batch["input"]], batch_size=1, last=True)[-1]
            target = batch["target"]
            input_image = batch["input"]

            psnr = float(compute_psnr(predicted, target))
            ssim = float(compute_ssim(predicted, target))
            rmse = float(compute_rmse(predicted, target))

            psnr_values.append(psnr)
            ssim_values.append(ssim)
            rmse_values.append(rmse)

            if index < self.test_plot_limit:
                sample_name = batch["sample_name"][0]
                residual = input_image - predicted
                figure, axes = plt.subplots(1, 4, figsize=(14, 4))
                panels = [
                    ("target", target[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("input", input_image[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("pred", predicted[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("res", residual[0].detach().cpu().float().squeeze().numpy(), "coolwarm"),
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

            if (index + 1) % self.test_log_every == 0 or (index + 1) == total_items:
                self.logger.info(
                    "Evaluation progress @ %s | processed=%d/%d running_psnr=%.4f running_ssim=%.4f running_rmse=%.4f",
                    milestone,
                    index + 1,
                    total_items,
                    float(np.mean(psnr_values)),
                    float(np.mean(ssim_values)),
                    float(np.mean(rmse_values)),
                )

            if self.test_max_items is not None and (index + 1) >= self.test_max_items:
                break

        metrics = {
            "psnr": float(np.mean(psnr_values)) if psnr_values else float("nan"),
            "ssim": float(np.mean(ssim_values)) if ssim_values else float("nan"),
            "rmse": float(np.mean(rmse_values)) if rmse_values else float("nan"),
        }
        self.logger.info("Evaluation @ %s | metrics=%s", milestone, metrics)
        return metrics

    def test(self) -> Dict[str, float]:
        if self.args.epoch is None:
            raise ValueError("--epoch is required for evaluation mode")
        self.load(self.args.epoch)
        return self.evaluate(milestone=self.args.epoch)
