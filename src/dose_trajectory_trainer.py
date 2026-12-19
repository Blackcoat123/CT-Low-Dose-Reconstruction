from __future__ import annotations

import math
import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import amp
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from data.dose_trajectory_dataset import DoseTrajectoryDataset
from .dose_flow_pipeline import adapt_state_dict

from .pipeline_trainer import (
    build_logger,
    compute_psnr,
    compute_rmse,
    compute_ssim,
    cycle,
    get_pyplot,
    make_dir,
)
from torch.cuda.amp import GradScaler

class DoseTrajectoryTrainer:
    def __init__(self, args, pipeline: torch.nn.Module, pipeline_name: str = "dose_trajectory") -> None:
        self.args = args
        self.pipeline = pipeline
        self.pipeline_name = pipeline_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.device_count() > 1:
            self.pipeline = torch.nn.DataParallel(self.pipeline)
        self.pipeline.to(self.device)
        self.use_amp = self.device.type == "cuda" and not bool(getattr(self.args, "disable_amp", False))
        # fp16's exponent range is the binding constraint, not its mantissa.  A
        # difficulty-equalising loss such as --lambda_psnr differentiates to a
        # 1/MSE factor that reaches ~5e5 on a clean slice, which overflows fp16
        # and makes the scaler skip the step; bf16 carries fp32's exponent range
        # and does not.  GradScaler is only meaningful for fp16, so it is
        # disabled under bf16 where there is nothing to rescale.
        self.amp_dtype = (
            torch.bfloat16
            if str(getattr(self.args, "amp_dtype", "bf16")).lower() in ("bf16", "bfloat16")
            else torch.float16
        )
        self.scaler = GradScaler(
            enabled=self.use_amp and self.amp_dtype is torch.float16)

        self.checkpoint_root = os.path.join("checkpoints", self.args.name)
        self.sample_dir = os.path.join(self.checkpoint_root, "sample")
        make_dir(self.checkpoint_root)
        make_dir(self.sample_dir)

        log_name = "train.log" if self.args.is_train else "test.log"
        self.logger = build_logger(
            os.path.join(self.checkpoint_root, log_name),
            name=f"{self.args.name}_{self.pipeline_name}",
        )
        self.step = 0
        self.test_every = max(0, int(getattr(self.args, "test_every", 0)))
        self.test_max_items = getattr(self.args, "test_max_items", None)
        self.test_max_items = int(self.test_max_items) if self.test_max_items and int(self.test_max_items) > 0 else None
        self.test_plot_limit = max(0, int(getattr(self.args, "test_plot_limit", 0)))
        self.test_log_every = max(1, int(getattr(self.args, "test_log_every", 50)))

        # Learning-rate schedule.  The run previously held train_lr constant for
        # every step, and the v4 evaluation shows what that costs: between step
        # 10k and 40k the held-out gain over the identity baseline fell from
        # +3.848 dB to +3.761 dB AND the training-probe gain fell from +3.488 dB
        # to +3.385 dB.  Both splits degrading rules out overfitting -- a
        # memorising model improves on the data it has seen.  It is the optimiser
        # unable to settle: at a fixed 2e-4 it keeps taking steps too large to
        # converge into the minimum it has already found.
        #
        # Cosine decay to a small floor, after a short warmup to avoid a large
        # first step into a randomly initialised network.
        self.optimizer = Adam(
            [parameter for parameter in self.pipeline.parameters() if parameter.requires_grad],
            lr=self.args.train_lr,
            betas=(0.9, 0.99),
        )

        # Exponential moving average of the trainable weights.
        #
        # Motivated by the same measurement as the LR schedule: between step 10k
        # and 40k the v4 run lost ground on BOTH the held-out set (+3.848 ->
        # +3.761 dB) and the training probe (+3.488 -> +3.385 dB).  Both splits
        # degrading is not overfitting -- it is the optimiser oscillating around
        # a minimum it had already found.  Decaying the rate stops it taking
        # steps that large; averaging the weights cancels whatever oscillation
        # remains.  The two are complementary, not alternatives.
        #
        # Only trainable parameters are tracked; the conditioner is frozen and
        # copying it would waste memory for no effect.
        self.ema_decay = float(getattr(self.args, "ema_decay", 0.999))
        self.ema_state = None
        if self.ema_decay > 0:
            module = (self.pipeline.module
                      if isinstance(self.pipeline, torch.nn.DataParallel)
                      else self.pipeline)
            self.ema_state = {
                name: parameter.detach().clone().float()
                for name, parameter in module.named_parameters()
                if parameter.requires_grad
            }

        warmup = int(getattr(self.args, "lr_warmup_steps", 500))
        total = max(int(self.args.train_num_steps), warmup + 1)
        floor = float(getattr(self.args, "lr_min_factor", 0.05))

        def lr_factor(step: int) -> float:
            if step < warmup:
                return (step + 1) / warmup
            progress = (step - warmup) / max(total - warmup, 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return floor + (1.0 - floor) * cosine

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_factor)

        self.train_loader = None
        self.test_loader = None
        if self.args.is_train:
            train_dataset = self._build_train_dataset()
            self.train_loader = cycle(
                DataLoader(
                    train_dataset,
                    batch_size=self.args.train_batch_size,
                    shuffle=True,
                    num_workers=self.args.num_workers,
                    pin_memory=torch.cuda.is_available(),
                    drop_last=True,
                )
            )
            self.logger.info("Training aligned dose groups=%d", len(train_dataset))

    def _build_train_dataset(self):
        """Pick the training source: the stored 20-dose grid, or synthesis.

        `continuous` reads only HDCT_npy and the real 25% column and rebuilds
        every other dose at load time.  That buys two things the stored archive
        cannot give: dose becomes continuous instead of a 20-point grid, and the
        noise realization stops being shared across the doses of a slice, which
        in the stored archive makes dose transfer a deterministic shrinkage
        toward the HDCT rather than a denoising problem.
        """
        mode = getattr(self.args, "dataset_mode", "archive")
        if mode == "archive":
            return DoseTrajectoryDataset(
                phase="train512",
                data_root=self.args.data_root,
                available_doses=self.args.available_doses,
                include_midpoint=not self.args.disable_midpoint,
                slice_stride=self.args.slice_stride,
                max_items=self.args.train_max_items,
            )
        if mode == "continuous":
            from data.dose_noise_dataset import ContinuousDoseDataset

            return ContinuousDoseDataset(
                phase="train512",
                data_root=self.args.data_root,
                exclude_patients=str(getattr(self.args, "exclude_patients", "")).split(","),
                min_dose=float(getattr(self.args, "min_dose", 0.05)),
                target_full_probability=float(
                    getattr(self.args, "target_full_probability", 0.6)),
                matched_probability=float(
                    getattr(self.args, "matched_probability", 0.5)),
                render_mode=str(getattr(self.args, "render_mode", "synthesize")),
                downward_probability=float(
                    getattr(self.args, "downward_probability", 0.25)),
                low_dose_probability=float(
                    getattr(self.args, "low_dose_probability", 0.5)),
                low_dose_threshold=float(
                    getattr(self.args, "low_dose_threshold", 0.5)),
                include_midpoint=not self.args.disable_midpoint,
                slice_stride=self.args.slice_stride,
                max_items=self.args.train_max_items,
                seed=self.args.seed,
            )
        raise ValueError(f"Unknown dataset_mode {mode!r}")

    def _build_test_loader(self):
        if self.test_loader is None:
            dataset = DoseTrajectoryDataset(
                phase="test",
                data_root=self.args.data_root,
                available_doses=self.args.available_doses,
                fixed_pairs=self.args.eval_pairs,
                include_midpoint=not self.args.disable_midpoint,
                slice_stride=self.args.slice_stride,
                max_items=self.args.test_dataset_max_items,
            )
            self.test_loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            self.logger.info("Evaluation items=%d fixed_pairs=%s", len(dataset), self.args.eval_pairs)
        return self.test_loader

    def _to_device(self, batch: Dict[str, object]) -> Dict[str, object]:
        moved: Dict[str, object] = {}
        # Every image in the batch, not just the endpoints.  The interiors are
        # rendered at the archive's native size like the rest, so if this set
        # misses one it stays 512 while its endpoints are resized and the
        # pipeline gets tensors of two different shapes in the same expression.
        image_keys = {"source", "target", "mid",
                      "interior_direct", "interior_low", "interior_high"}
        for key, value in batch.items():
            if torch.is_tensor(value):
                tensor = value.to(self.device)
                if key in image_keys and tensor.ndim == 4 and tensor.shape[-1] != self.args.image_size:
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
        pipeline_state = self.pipeline.module.state_dict() if isinstance(self.pipeline, torch.nn.DataParallel) else self.pipeline.state_dict()
        torch.save(
            {
                "step": self.step,
                "model": pipeline_state,
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict() if self.use_amp else None,
                "scheduler": self.scheduler.state_dict(),
                # Saved alongside the raw weights rather than replacing them, so
                # a checkpoint can be evaluated either way and the two compared.
                "ema": self.ema_state,
                "pipeline_name": self.pipeline_name,
                # The run's own configuration, so a checkpoint can be rebuilt
                # from itself.  Without this the architecture has to be guessed
                # from tensor shapes at load time, which is how a `base_d_state`
                # that had silently drifted turned into a load_state_dict size
                # mismatch rather than an obvious misconfiguration.
                "args": {key: value for key, value in vars(self.args).items()
                         if isinstance(value, (int, float, str, bool, type(None)))},
            },
            path,
        )
        self.logger.info("Saved checkpoint to %s", path)

    def load(self, milestone: int) -> None:
        path = os.path.join(self.sample_dir, f"model-{milestone}.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        data = torch.load(path, map_location=self.device)
        module = (self.pipeline.module
                  if isinstance(self.pipeline, torch.nn.DataParallel)
                  else self.pipeline)
        # Checkpoints written before the manifold bank was removed still carry
        # its buffers.  Drop those by name so a resume works, while staying
        # strict about every tensor the pipeline does still define.
        state = adapt_state_dict(data["model"], module)
        dropped = len(data["model"]) - len(state)
        if dropped:
            self.logger.info("dropped %d retired tensors (manifold bank) from %s",
                             dropped, path)
        module.load_state_dict(state, strict=True)
        self.optimizer.load_state_dict(data["optimizer"])
        if self.use_amp and data.get("scaler") is not None:
            self.scaler.load_state_dict(data["scaler"])
        if data.get("scheduler") is not None:
            self.scheduler.load_state_dict(data["scheduler"])
        if data.get("ema") is not None and self.ema_state is not None:
            self.ema_state = {k: v.clone() for k, v in data["ema"].items()}
        self.step = int(data.get("step", 0))
        self.logger.info("Loaded checkpoint from %s", path)

    @torch.no_grad()
    def _predict_with_target_embedding(self, batch: Dict[str, object]) -> torch.Tensor:
        with amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            pipeline_module = self.pipeline.module if isinstance(self.pipeline, torch.nn.DataParallel) else self.pipeline
            target_condition = pipeline_module._encode_no_grad(batch["target"])
            return pipeline_module.predict(
                batch["source"],
                batch["source_dose"],
                batch["target_dose"],
                target_ed=target_condition.ed,
                anatomy_label=batch["anatomy_label"],
            )

    @torch.no_grad()
    def _save_preview(self, batch: Dict[str, object], milestone: int) -> None:
        plt = get_pyplot()
        self.pipeline.eval()
        prediction = self._predict_with_target_embedding(batch)
        source = batch["source"]
        target = batch["target"]
        residual = prediction - source
        sample_name = batch["sample_name"][0] if isinstance(batch["sample_name"], list) else str(batch["sample_name"])

        figure, axes = plt.subplots(1, 4, figsize=(14, 4))
        panels = [
            ("source", source[0].detach().cpu().float().squeeze().numpy(), "gray"),
            ("target", target[0].detach().cpu().float().squeeze().numpy(), "gray"),
            ("pred", prediction[0].detach().cpu().float().squeeze().numpy(), "gray"),
            ("pred-source", residual[0].detach().cpu().float().squeeze().numpy(), "coolwarm"),
        ]
        for ax, (title, image, cmap) in zip(axes, panels):
            if cmap == "coolwarm":
                vmax = max(float(np.abs(image).max()), 1e-6)
                ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
            else:
                ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
            ax.set_title(title)
            ax.axis("off")
        source_pct = float(batch["source_dose"].flatten()[0].detach().cpu().item()) * 100.0
        target_pct = float(batch["target_dose"].flatten()[0].detach().cpu().item()) * 100.0
        figure.suptitle(f"{sample_name} | {source_pct:.0f}% -> {target_pct:.0f}%")
        figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        figure.savefig(os.path.join(self.sample_dir, f"sample-{milestone}.png"), dpi=150, bbox_inches="tight")
        plt.close(figure)
        self.pipeline.train()

    def train(self) -> None:
        if self.train_loader is None:
            raise RuntimeError("Training loader is not initialized")
        # `--resume_epoch` defaults to a real step number, so a fresh run would
        # otherwise die trying to load a checkpoint that does not exist yet.
        if self.args.resume_epoch is not None and int(self.args.resume_epoch) > 0:
            self.load(self.args.resume_epoch)

        progress = tqdm(total=self.args.train_num_steps, initial=self.step, desc=self.pipeline_name)
        while self.step < self.args.train_num_steps:
            batch = self._to_device(next(self.train_loader))
            self.pipeline.train()
            with amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.pipeline(batch)
                total_loss = outputs["total"]

            self.optimizer.zero_grad(set_to_none=True)

            if not torch.isfinite(total_loss):
                self.logger.warning(
                    "step=%d skipped: non-finite total_loss=%s (sample=%s)",
                    self.step + 1, float(total_loss.detach().item()), batch.get("sample_name"),
                )
                self.step += 1
                progress.update(1)
                continue

            self.scaler.scale(total_loss).backward()
            if self.args.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.pipeline.parameters(), self.args.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    # scaler.step() below will see the non-finite grads recorded by unscale_
                    # and silently skip the optimizer.step() call itself; this just makes
                    # that skip visible in the log instead of passing unnoticed.
                    self.logger.warning("step=%d non-finite grad_norm=%s, scaler will skip this step", self.step + 1, float(grad_norm))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            if self.ema_state is not None:
                # Ramp the decay in over early training.  A fixed 0.999 from
                # step 0 would hold the random initialisation for ~1000 steps,
                # so the average would lag badly exactly while the weights are
                # moving fastest.
                decay = min(self.ema_decay, (1.0 + self.step) / (10.0 + self.step))
                module = (self.pipeline.module
                          if isinstance(self.pipeline, torch.nn.DataParallel)
                          else self.pipeline)
                with torch.no_grad():
                    for name, parameter in module.named_parameters():
                        if name in self.ema_state:
                            self.ema_state[name].mul_(decay).add_(
                                parameter.detach().float(), alpha=1.0 - decay)

            self.step += 1
            progress.update(1)
            progress.set_postfix(loss=f"{float(total_loss.detach().item()):.6f}")

            if self.step % self.args.log_every == 0 or self.step == 1:
                scalar_losses = {
                    key: float(value.detach().item())
                    for key, value in outputs.items()
                    if key != "prediction" and torch.is_tensor(value)
                }
                prediction = outputs.get("prediction")
                if torch.is_tensor(prediction):
                    pred_detached = prediction.detach().float()
                    scalar_losses.update(
                        {
                            "pred_min": float(pred_detached.min().item()),
                            "pred_mean": float(pred_detached.mean().item()),
                            "pred_max": float(pred_detached.max().item()),
                            "pred_frac_black": float((pred_detached <= 1e-4).float().mean().item()),
                            "pred_frac_white": float((pred_detached >= 1.0 - 1e-4).float().mean().item()),
                        }
                    )
                self.logger.info("step=%d losses=%s", self.step, scalar_losses)

            sample_due = self.args.save_and_sample_every > 0 and self.step % self.args.save_and_sample_every == 0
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

        psnr_values = []
        ssim_values = []
        rmse_values = []
        l1_values = []
        dose_cos_values = []
        anatomy_cos_values = []
        order_cos_values = []
        pair_metrics: Dict[str, list] = {}

        total_items = len(loader)
        if self.test_max_items is not None:
            total_items = min(total_items, self.test_max_items)

        for index, batch in enumerate(tqdm(loader, total=total_items, desc=f"eval:{self.pipeline_name}@{milestone}")):
            batch = self._to_device(batch)
            prediction = self._predict_with_target_embedding(batch)
            source = batch["source"]
            target = batch["target"]

            psnr = float(compute_psnr(prediction, target))
            ssim = float(compute_ssim(prediction, target))
            rmse = float(compute_rmse(prediction, target))
            l1 = float(F.l1_loss(prediction, target))

            pipeline_module = self.pipeline.module if isinstance(self.pipeline, torch.nn.DataParallel) else self.pipeline
            source_condition = pipeline_module._encode_no_grad(source)
            target_condition = pipeline_module._encode_no_grad(target)
            pred_condition = pipeline_module._encode_no_grad(prediction)
            dose_cos = float(F.cosine_similarity(pred_condition.ed, target_condition.ed, dim=1, eps=1e-8).mean())
            anatomy_cos = float(F.cosine_similarity(pred_condition.ea, source_condition.ea, dim=1, eps=1e-8).mean())
            order_cos = float(
                F.cosine_similarity(
                    pred_condition.ed - source_condition.ed,
                    target_condition.ed - source_condition.ed,
                    dim=1,
                    eps=1e-8,
                ).mean()
            )

            psnr_values.append(psnr)
            ssim_values.append(ssim)
            rmse_values.append(rmse)
            l1_values.append(l1)
            dose_cos_values.append(dose_cos)
            anatomy_cos_values.append(anatomy_cos)
            order_cos_values.append(order_cos)

            source_pct = int(round(float(batch["source_dose"].flatten()[0].detach().cpu().item()) * 100.0))
            target_pct = int(round(float(batch["target_dose"].flatten()[0].detach().cpu().item()) * 100.0))
            pair_key = f"{source_pct}->{target_pct}"
            pair_metrics.setdefault(pair_key, []).append((psnr, ssim, rmse, l1, dose_cos, anatomy_cos, order_cos))

            if index < self.test_plot_limit:
                sample_name = batch["sample_name"][0] if isinstance(batch["sample_name"], list) else str(batch["sample_name"])
                residual = prediction - source
                figure, axes = plt.subplots(1, 4, figsize=(14, 4))
                panels = [
                    ("source", source[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("target", target[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("pred", prediction[0].detach().cpu().float().squeeze().numpy(), "gray"),
                    ("pred-source", residual[0].detach().cpu().float().squeeze().numpy(), "coolwarm"),
                ]
                for ax, (title, image, cmap) in zip(axes, panels):
                    if cmap == "coolwarm":
                        vmax = max(float(np.abs(image).max()), 1e-6)
                        ax.imshow(image, cmap=cmap, vmin=-vmax, vmax=vmax)
                    else:
                        ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
                    ax.set_title(title)
                    ax.axis("off")
                figure.suptitle(
                    f"{sample_name} | {pair_key} | PSNR={psnr:.3f} SSIM={ssim:.3f} dose_cos={dose_cos:.3f}"
                )
                figure.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
                figure.savefig(os.path.join(plot_dir, f"{sample_name}.png"), dpi=150, bbox_inches="tight")
                plt.close(figure)

            if (index + 1) % self.test_log_every == 0 or (index + 1) == total_items:
                self.logger.info(
                    "Evaluation progress @ %s | processed=%d/%d psnr=%.4f ssim=%.4f rmse=%.4f dose_cos=%.4f",
                    milestone,
                    index + 1,
                    total_items,
                    float(np.mean(psnr_values)),
                    float(np.mean(ssim_values)),
                    float(np.mean(rmse_values)),
                    float(np.mean(dose_cos_values)),
                )

            if self.test_max_items is not None and (index + 1) >= self.test_max_items:
                break

        metrics = {
            "psnr": float(np.mean(psnr_values)) if psnr_values else float("nan"),
            "ssim": float(np.mean(ssim_values)) if ssim_values else float("nan"),
            "rmse": float(np.mean(rmse_values)) if rmse_values else float("nan"),
            "l1": float(np.mean(l1_values)) if l1_values else float("nan"),
            "dose_cos": float(np.mean(dose_cos_values)) if dose_cos_values else float("nan"),
            "anatomy_cos": float(np.mean(anatomy_cos_values)) if anatomy_cos_values else float("nan"),
            "order_cos": float(np.mean(order_cos_values)) if order_cos_values else float("nan"),
        }
        for pair_key, values in sorted(pair_metrics.items()):
            pair_array = np.asarray(values, dtype=np.float32)
            self.logger.info(
                "Pair %s | psnr=%.4f ssim=%.4f rmse=%.4f l1=%.4f dose_cos=%.4f anatomy_cos=%.4f order_cos=%.4f n=%d",
                pair_key,
                float(pair_array[:, 0].mean()),
                float(pair_array[:, 1].mean()),
                float(pair_array[:, 2].mean()),
                float(pair_array[:, 3].mean()),
                float(pair_array[:, 4].mean()),
                float(pair_array[:, 5].mean()),
                float(pair_array[:, 6].mean()),
                len(values),
            )
        self.logger.info("Evaluation @ %s | metrics=%s", milestone, metrics)
        return metrics

    def test(self) -> Dict[str, float]:
        if self.args.epoch is None:
            raise ValueError("--epoch is required for evaluation mode")
        self.load(self.args.epoch)
        return self.evaluate(milestone=self.args.epoch)
