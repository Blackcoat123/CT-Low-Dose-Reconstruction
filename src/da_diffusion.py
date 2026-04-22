from __future__ import annotations

import math
from functools import partial
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


def default(value, default_value):
    if value is not None:
        return value
    return default_value() if callable(default_value) else default_value


def normalize_to_neg_one_to_one(img: torch.Tensor) -> torch.Tensor:
    return img * 2 - 1


def unnormalize_to_zero_to_one(img: torch.Tensor) -> torch.Tensor:
    return (img + 1) * 0.5


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: Iterable[int]) -> torch.Tensor:
    batch_size, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(tuple(x_shape)) - 1)))


class ResidualDiffusionPipeline(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        image_size: int,
        timesteps: int = 1000,
        sampling_timesteps: int = 10,
        loss_type: str = "l2",
        sum_scale: float = 0.01,
        ddim_sampling_eta: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.channels = self.model.channels
        self.image_size = image_size
        self.sum_scale = sum_scale
        self.loss_type = loss_type
        self.ddim_sampling_eta = ddim_sampling_eta

        beta_start = 0.0001
        beta_end = 0.02
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumsum = 1 - alphas_cumprod.sqrt()
        betas2_cumsum = 1 - alphas_cumprod

        alphas_cumsum_prev = F.pad(alphas_cumsum[:-1], (1, 0), value=1.0)
        betas2_cumsum_prev = F.pad(betas2_cumsum[:-1], (1, 0), value=1.0)
        alphas = alphas_cumsum - alphas_cumsum_prev
        alphas[0] = 0
        betas2 = betas2_cumsum - betas2_cumsum_prev
        betas2[0] = 0

        timesteps_tensor, = alphas.shape
        self.num_timesteps = int(timesteps_tensor)
        self.sampling_timesteps = int(min(sampling_timesteps, self.num_timesteps))
        self.is_ddim_sampling = self.sampling_timesteps < self.num_timesteps

        def register_buffer(name: str, val: torch.Tensor) -> None:
            self.register_buffer(name, val.to(torch.float32))

        register_buffer("alphas", alphas)
        register_buffer("alphas_cumsum", alphas_cumsum)
        register_buffer("one_minus_alphas_cumsum", 1 - alphas_cumsum)
        register_buffer("betas2", betas2)
        register_buffer("betas2_cumsum", betas2_cumsum)
        register_buffer("betas_cumsum", torch.sqrt(betas2_cumsum))

    @property
    def loss_fn(self):
        if self.loss_type == "l1":
            return F.l1_loss
        return F.mse_loss

    def q_sample(self, x_start: torch.Tensor, x_res: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            x_start
            + extract(self.alphas_cumsum, t, x_start.shape) * x_res
            + extract(self.betas_cumsum, t, x_start.shape) * noise
        )

    def model_predictions(
        self,
        x_input: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat((x, x_input), dim=1)
        model_output = self.model(
            x_in,
            self.alphas_cumsum[t] * self.num_timesteps,
            x_input,
        )
        pred_res = model_output[0] if isinstance(model_output, (list, tuple)) else model_output
        if clip_denoised:
            pred_res = pred_res.clamp(min=-1.0, max=1.0)
        pred_x_start = (x_input - pred_res).clamp(min=-1.0, max=1.0)
        return pred_res, pred_x_start

    def forward(self, imgs) -> list[torch.Tensor]:
        x_start = normalize_to_neg_one_to_one(imgs[0])
        x_input = normalize_to_neg_one_to_one(imgs[1])
        noise = torch.randn_like(x_start)
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=x_start.device).long()
        x_res = x_input - x_start
        x = self.q_sample(x_start, x_res, t, noise)
        pred_res, _ = self.model_predictions(x_input, x, t, clip_denoised=False)
        loss = self.loss_fn(pred_res, x_res, reduction="none")
        loss = loss.reshape(batch_size, -1).mean(dim=1).mean()
        return [loss]

    @torch.no_grad()
    def ddim_sample(self, x_input: torch.Tensor, shape, last: bool = True):
        del shape
        batch_size = x_input.shape[0]
        device = x_input.device
        times = torch.linspace(-1, self.num_timesteps - 1, steps=self.sampling_timesteps + 1, device=device)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        img = x_input + math.sqrt(self.sum_scale) * torch.randn_like(x_input)
        input_add_noise = img.clone()
        img_list = [] if not last else None

        for time, time_next in time_pairs:
            time_cond = torch.full((batch_size,), time, device=device, dtype=torch.long)
            pred_res, x_start = self.model_predictions(x_input, img, time_cond)

            if time_next < 0:
                img = x_start
                if img_list is not None:
                    img_list.append(img)
                continue

            alpha_cumsum = self.alphas_cumsum[time]
            alpha_cumsum_next = self.alphas_cumsum[time_next]
            alpha = alpha_cumsum - alpha_cumsum_next

            betas2_cumsum = self.betas2_cumsum[time]
            betas2_cumsum_next = self.betas2_cumsum[time_next]
            betas2 = betas2_cumsum - betas2_cumsum_next
            sigma2 = self.ddim_sampling_eta * (betas2 * betas2_cumsum_next / betas2_cumsum)
            noise = 0.0 if self.ddim_sampling_eta == 0 else torch.randn_like(img)

            img = img - alpha * pred_res + math.sqrt(max(float(sigma2), 0.0)) * noise
            if img_list is not None:
                img_list.append(img)

        if img_list is not None:
            return [unnormalize_to_zero_to_one(input_add_noise), *[unnormalize_to_zero_to_one(item) for item in img_list]]
        return [unnormalize_to_zero_to_one(input_add_noise), unnormalize_to_zero_to_one(img)]

    @torch.no_grad()
    def p_sample_loop(self, x_input: torch.Tensor, shape, last: bool = True):
        del shape
        img = x_input + math.sqrt(self.sum_scale) * torch.randn_like(x_input)
        input_add_noise = img.clone()
        x_start = None
        img_list = [] if not last else None
        for time in reversed(range(0, self.num_timesteps)):
            time_cond = torch.full((x_input.shape[0],), time, device=x_input.device, dtype=torch.long)
            pred_res, x_start = self.model_predictions(x_input, img, time_cond)
            if time > 0:
                img = img - extract(self.alphas, time_cond, img.shape) * pred_res
            else:
                img = x_start
            if img_list is not None:
                img_list.append(img)

        if img_list is not None:
            return [unnormalize_to_zero_to_one(input_add_noise), *[unnormalize_to_zero_to_one(item) for item in img_list]]
        return [unnormalize_to_zero_to_one(input_add_noise), unnormalize_to_zero_to_one(img)]

    @torch.no_grad()
    def sample(self, x_input, batch_size: int = 16, last: bool = True):
        if isinstance(x_input, (list, tuple)):
            x_input = x_input[0]
        x_input = normalize_to_neg_one_to_one(x_input)
        batch_size, channels, height, width = x_input.shape
        size = (batch_size, channels, height, width)
        sample_fn = self.p_sample_loop if not self.is_ddim_sampling else self.ddim_sample
        return sample_fn(x_input, size, last=last)
