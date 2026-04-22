from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def normalize_to_neg_one_to_one(img: torch.Tensor) -> torch.Tensor:
    return img * 2 - 1


def unnormalize_to_zero_to_one(img: torch.Tensor) -> torch.Tensor:
    return (img + 1) * 0.5


class RectifiedFlowPipeline(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        *,
        image_size: int,
        sampling_steps: int = 32,
        sum_scale: float = 0.01,
        loss_type: str = "l2",
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.channels = self.model.channels
        self.image_size = image_size
        self.sampling_steps = int(max(1, sampling_steps))
        self.sum_scale = float(sum_scale)
        self.loss_type = loss_type
        self.time_scale = float(time_scale)

    @property
    def loss_fn(self):
        if self.loss_type == "l1":
            return F.l1_loss
        return F.mse_loss

    def _predict_velocity(
        self,
        xt: torch.Tensor,
        x_input: torch.Tensor,
        t: torch.Tensor,
        conditioning=None,
    ) -> torch.Tensor:
        x_in = torch.cat((xt, x_input), dim=1)
        model_output = self.model(x_in, t * self.time_scale, x_input, conditioning=conditioning)
        return model_output[0] if isinstance(model_output, (list, tuple)) else model_output

    def forward(self, imgs) -> list[torch.Tensor]:
        x1 = normalize_to_neg_one_to_one(imgs[0])
        x_input = normalize_to_neg_one_to_one(imgs[1])
        eps = torch.randn_like(x1)
        x0 = x_input + math.sqrt(self.sum_scale) * eps

        batch_size = x1.shape[0]
        t = torch.rand(batch_size, device=x1.device, dtype=x1.dtype)
        t_broadcast = t.view(batch_size, 1, 1, 1)
        xt = (1.0 - t_broadcast) * x0 + t_broadcast * x1
        target_velocity = x1 - x0

        pred_velocity = self._predict_velocity(xt, x_input, t)
        loss = self.loss_fn(pred_velocity, target_velocity, reduction="none")
        loss = loss.reshape(batch_size, -1).mean(dim=1).mean()
        return [loss]

    @torch.no_grad()
    def sample(self, x_input, batch_size: int = 16, last: bool = True):
        del batch_size
        if isinstance(x_input, (list, tuple)):
            x_input = x_input[0]
        x_input = normalize_to_neg_one_to_one(x_input)
        x0 = x_input + math.sqrt(self.sum_scale) * torch.randn_like(x_input)
        current = x0.clone()
        dt = 1.0 / float(self.sampling_steps)
        conditioning = self.model.encode_conditioning(x_input)

        trajectory = [] if not last else None
        for step in range(self.sampling_steps):
            t_value = step / float(self.sampling_steps)
            t = torch.full((current.shape[0],), t_value, device=current.device, dtype=current.dtype)
            velocity = self._predict_velocity(current, x_input, t, conditioning=conditioning)
            current = current + velocity * dt
            current = current.clamp(min=-1.0, max=1.0)
            if trajectory is not None:
                trajectory.append(current.clone())

        if trajectory is not None:
            return [unnormalize_to_zero_to_one(x0), *[unnormalize_to_zero_to_one(item) for item in trajectory]]
        return [unnormalize_to_zero_to_one(x0), unnormalize_to_zero_to_one(current)]
