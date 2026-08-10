from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .da_conditioning import ConditioningOutput


def compute_ssim(prediction: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    # Forced fp32: under AMP, the 1e-12 denominator clamp is below fp16's representable
    # range, so a near-constant prediction can silently divide by zero and produce inf/nan.
    prediction = prediction.float()
    target = target.float()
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


@dataclass(frozen=True)
class DoseFlowLossWeights:
    velocity: float = 1.0
    l1: float = 1.0
    ssim: float = 1.0
    dose: float = 0.0
    consistency: float = 0.3
    anatomy: float = 0.0
    manifold: float = 0.0
    order: float = 0.0
    smooth: float = 0.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> "DoseFlowLossWeights":
        return cls(**{field: float(values.get(field, getattr(cls(), field))) for field in cls.__dataclass_fields__})


class OnlineDoseManifoldBank(nn.Module):
    def __init__(
        self,
        available_doses: Iterable[float],
        *,
        ed_dim: int = 1024,
        num_anatomies: int = 3,
        momentum: float = 0.05,
    ) -> None:
        super().__init__()
        doses = torch.tensor(sorted({round(float(value), 6) for value in available_doses}), dtype=torch.float32)
        self.momentum = float(momentum)
        self.register_buffer("dose_values", doses)
        self.register_buffer("centroids", torch.zeros(num_anatomies, len(doses), ed_dim))
        self.register_buffer("counts", torch.zeros(num_anatomies, len(doses), dtype=torch.long))

    def _dose_indices(self, doses: torch.Tensor) -> torch.Tensor:
        diff = (doses.float().view(-1, 1) - self.dose_values.view(1, -1)).abs()
        return diff.argmin(dim=1)

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, doses: torch.Tensor, anatomy_labels: torch.Tensor) -> None:
        embeddings = embeddings.detach()
        dose_indices = self._dose_indices(doses.detach().to(self.dose_values.device))
        anatomy_labels = anatomy_labels.detach().long().view(-1).clamp(min=0, max=self.centroids.shape[0] - 1)
        for idx in range(embeddings.shape[0]):
            anatomy_index = int(anatomy_labels[idx].item())
            dose_index = int(dose_indices[idx].item())
            embedding = embeddings[idx].to(self.centroids.device)
            if int(self.counts[anatomy_index, dose_index].item()) == 0:
                self.centroids[anatomy_index, dose_index].copy_(embedding)
            else:
                self.centroids[anatomy_index, dose_index].mul_(1.0 - self.momentum).add_(embedding, alpha=self.momentum)
            self.counts[anatomy_index, dose_index] += 1

    def manifold_loss(self, embeddings: torch.Tensor, anatomy_labels: torch.Tensor) -> torch.Tensor:
        if int((self.counts > 0).sum().item()) == 0:
            return embeddings.sum() * 0.0

        losses = []
        anatomy_labels = anatomy_labels.long().view(-1).clamp(min=0, max=self.centroids.shape[0] - 1)
        for idx in range(embeddings.shape[0]):
            anatomy_index = int(anatomy_labels[idx].item())
            valid = self.counts[anatomy_index] > 0
            anchors = self.centroids[anatomy_index, valid]
            if anchors.numel() == 0:
                anchors = self.centroids[self.counts > 0].view(-1, embeddings.shape[-1])
            distances = torch.linalg.norm(embeddings[idx].unsqueeze(0) - anchors.to(embeddings.device), dim=1)
            losses.append(distances.min())
        return torch.stack(losses).mean()

    def _anchor(self, dose_index: int, anatomy_label: Optional[int], device: torch.device) -> torch.Tensor:
        if anatomy_label is not None:
            anatomy_index = max(0, min(int(anatomy_label), self.centroids.shape[0] - 1))
            if int(self.counts[anatomy_index, dose_index].item()) > 0:
                return self.centroids[anatomy_index, dose_index].to(device)

        valid = self.counts[:, dose_index] > 0
        if bool(valid.any().item()):
            return self.centroids[valid, dose_index].mean(dim=0).to(device)
        raise RuntimeError(f"No manifold embedding anchor is available for dose {float(self.dose_values[dose_index].item()):.3f}.")

    def interpolate(self, target_dose: torch.Tensor, anatomy_label: Optional[torch.Tensor] = None) -> torch.Tensor:
        target_dose = target_dose.float().view(-1).to(self.dose_values.device)
        anatomy_values = None if anatomy_label is None else anatomy_label.long().view(-1).cpu()
        outputs = []
        for idx, dose in enumerate(target_dose):
            dose_value = float(dose.item())
            lower_candidates = torch.where(self.dose_values <= dose_value + 1e-6)[0]
            upper_candidates = torch.where(self.dose_values >= dose_value - 1e-6)[0]
            if len(lower_candidates) == 0 or len(upper_candidates) == 0:
                raise ValueError(f"Target dose {dose_value:.4f} is outside the available dose range.")
            low_index = int(lower_candidates[-1].item())
            high_index = int(upper_candidates[0].item())
            anatomy = None if anatomy_values is None else int(anatomy_values[min(idx, len(anatomy_values) - 1)].item())
            low_embedding = self._anchor(low_index, anatomy, device=target_dose.device)
            high_embedding = self._anchor(high_index, anatomy, device=target_dose.device)
            low_value = float(self.dose_values[low_index].item())
            high_value = float(self.dose_values[high_index].item())
            alpha = 0.0 if abs(high_value - low_value) < 1e-8 else (dose_value - low_value) / (high_value - low_value)
            
            if alpha <= 0.0:
                outputs.append(low_embedding)
            elif alpha >= 1.0:
                outputs.append(high_embedding)
            else:
                l_norm = low_embedding / torch.linalg.norm(low_embedding).clamp(min=1e-8)
                h_norm = high_embedding / torch.linalg.norm(high_embedding).clamp(min=1e-8)
                dot = (l_norm * h_norm).sum().clamp(-1.0 + 1e-8, 1.0 - 1e-8)
                theta = torch.acos(dot)
                sin_theta = torch.sin(theta)
                if sin_theta < 1e-3:
                    outputs.append((1.0 - alpha) * low_embedding + alpha * high_embedding)
                else:
                    w1 = torch.sin((1.0 - alpha) * theta) / sin_theta
                    w2 = torch.sin(alpha * theta) / sin_theta
                    mag = (1.0 - alpha) * torch.linalg.norm(low_embedding) + alpha * torch.linalg.norm(high_embedding)
                    outputs.append((w1 * l_norm + w2 * h_norm) * mag)
        return torch.stack(outputs, dim=0)


class DoseFlowPipeline(nn.Module):
    """Continuous dose-flow matching over the learned MedSEM dose manifold.

    During training, dose replaces generic rectified-flow time: a continuous
    dose d is sampled inside a real source-target dose interval, an intermediate
    state x_d is built on the source-target line, and the model predicts
    dx / d(dose). During prediction, images are advanced with Euler updates.
    """

    def __init__(
        self,
        model: nn.Module,
        conditioner: nn.Module,
        *,
        available_doses: Iterable[float],
        loss_weights: DoseFlowLossWeights | Mapping[str, float] | None = None,
        manifold_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.model = model
        self.conditioner = conditioner
        self.loss_weights = (
            loss_weights
            if isinstance(loss_weights, DoseFlowLossWeights)
            else DoseFlowLossWeights.from_mapping(loss_weights or {})
        )
        self.manifold_bank = OnlineDoseManifoldBank(
            available_doses,
            ed_dim=getattr(conditioner, "expected_ed_dim", 1024),
            momentum=manifold_momentum,
        )

    @staticmethod
    def _zero(reference: torch.Tensor) -> torch.Tensor:
        return reference.sum() * 0.0

    @staticmethod
    def _cosine_loss(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(left.float(), right.float(), dim=1, eps=1e-8).mean()

    @staticmethod
    def _as_dose_tensor(value: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
        if isinstance(value, float):
            return torch.full((reference.shape[0],), value, device=reference.device, dtype=reference.dtype)
        return value.to(reference.device).float().view(-1)

    def _encode_no_grad(self, images: torch.Tensor) -> ConditioningOutput:
        return self.conditioner(images)

    def _encode_with_input_grad(self, images: torch.Tensor) -> ConditioningOutput:
        if hasattr(self.conditioner, "forward_with_input_grad"):
            return self.conditioner.forward_with_input_grad(images)
        return self.conditioner(images)

    def _predict_velocity(
        self,
        current_image: torch.Tensor,
        current_dose: torch.Tensor,
        next_dose: torch.Tensor,
        e_a: torch.Tensor,
        current_ed: torch.Tensor,
        next_ed: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            current_image,
            current_dose,
            next_dose,
            e_a,
            current_ed,
            next_ed,
        )

    def _euler_step(
        self,
        current_image: torch.Tensor,
        current_dose: torch.Tensor,
        next_dose: torch.Tensor,
        e_a: torch.Tensor,
        current_ed: torch.Tensor,
        next_ed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        velocity = self._predict_velocity(current_image, current_dose, next_dose, e_a, current_ed, next_ed)
        delta = (next_dose.float().view(-1, 1, 1, 1) - current_dose.float().view(-1, 1, 1, 1)).clamp(min=1e-6)
        return current_image + velocity * delta, velocity

    def _interval_supervision(
        self,
        current_image: torch.Tensor,
        next_image: torch.Tensor,
        current_dose: torch.Tensor,
        next_dose: torch.Tensor,
        e_a: torch.Tensor,
        current_ed: torch.Tensor,
        next_ed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred_next, pred_velocity = self._euler_step(current_image, current_dose, next_dose, e_a, current_ed, next_ed)
        delta = (next_dose.float().view(-1, 1, 1, 1) - current_dose.float().view(-1, 1, 1, 1)).clamp(min=1e-6)
        target_velocity = (next_image - current_image) / delta
        velocity_loss = (pred_velocity - target_velocity).pow(2).flatten(1).mean(dim=1)
        return pred_next, pred_velocity, velocity_loss

    @staticmethod
    def _interpolate_with_alpha(
        start: torch.Tensor,
        end: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        while alpha.ndim < start.ndim:
            alpha = alpha.unsqueeze(-1)
        return start + alpha * (end - start)

    def _continuous_flow_supervision(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        start_dose: torch.Tensor,
        end_dose: torch.Tensor,
        e_a: torch.Tensor,
        start_ed: torch.Tensor,
        end_ed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a continuous dose state and supervise velocity at that state."""
        start_dose = start_dose.float().view(-1)
        end_dose = end_dose.float().view(-1)
        # Real dose folders are spaced >=0.05 apart, so a degenerate near-zero gap here
        # only happens from a data bug; a 1e-3 floor avoids amplifying target_velocity
        # into an extreme value while still being far below any legitimate dose spacing.
        full_delta = (end_dose - start_dose).clamp(min=1e-3)

        alpha = torch.rand_like(start_dose).clamp(1e-4, 1.0 - 1e-4)
        sampled_dose = start_dose + alpha * full_delta
        sampled_image = self._interpolate_with_alpha(start_image, end_image, alpha)
        sampled_ed = self._interpolate_with_alpha(start_ed, end_ed, alpha)

        pred_velocity = self._predict_velocity(
            sampled_image,
            sampled_dose,
            end_dose,
            e_a,
            sampled_ed,
            end_ed,
        )
        remaining_delta = (end_dose - sampled_dose).view(-1, 1, 1, 1).clamp(min=1e-6)
        pred_end = sampled_image + pred_velocity * remaining_delta

        target_velocity = (end_image - start_image) / full_delta.view(-1, 1, 1, 1)
        velocity_loss = (pred_velocity - target_velocity).pow(2).flatten(1).mean(dim=1)
        return pred_end, pred_velocity, velocity_loss

    def _dose_schedule(self, source_dose: float, target_dose: float) -> list[float]:
        dose_values = [float(value.item()) for value in self.manifold_bank.dose_values]
        schedule = [source_dose]
        schedule.extend(value for value in dose_values if source_dose < value < target_dose)
        if abs(schedule[-1] - target_dose) > 1e-6:
            schedule.append(target_dose)
        return schedule

    def _manifold_ed_or_fallback(
        self,
        dose: torch.Tensor,
        anatomy_label: Optional[torch.Tensor],
        fallback_ed: torch.Tensor,
    ) -> torch.Tensor:
        try:
            return self.manifold_bank.interpolate(dose, anatomy_label).to(fallback_ed.device)
        except (RuntimeError, ValueError):
            return fallback_ed

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        source = batch["source"]
        target = batch["target"]
        mid = batch["mid"]
        source_dose = batch["source_dose"].float().view(-1)
        target_dose = batch["target_dose"].float().view(-1)
        mid_dose = batch["mid_dose"].float().view(-1)
        has_mid = batch["has_mid"].bool().view(-1)
        anatomy_label = batch["anatomy_label"]

        source_condition = self._encode_no_grad(source)
        target_condition = self._encode_no_grad(target)

        self.manifold_bank.update(source_condition.ed, source_dose, anatomy_label)
        self.manifold_bank.update(target_condition.ed, target_dose, anatomy_label)

        direct_pred, _, direct_velocity_loss = self._continuous_flow_supervision(
            source,
            target,
            source_dose,
            target_dose,
            source_condition.ea,
            source_condition.ed,
            target_condition.ed,
        )
        prediction = direct_pred
        velocity_loss_per_sample = direct_velocity_loss

        losses: Dict[str, torch.Tensor] = {}
        losses["consistency"] = self._zero(direct_pred)
        losses["smooth"] = self._zero(direct_pred)

        if bool(has_mid.any().item()):
            mid_condition = self._encode_no_grad(mid)
            self.manifold_bank.update(mid_condition.ed, mid_dose, anatomy_label)

            _, _, velocity_1 = self._continuous_flow_supervision(
                source,
                mid,
                source_dose,
                mid_dose,
                source_condition.ea,
                source_condition.ed,
                mid_condition.ed,
            )
            _, _, velocity_2 = self._continuous_flow_supervision(
                mid,
                target,
                mid_dose,
                target_dose,
                source_condition.ea,
                mid_condition.ed,
                target_condition.ed,
            )
            direct_endpoint, _ = self._euler_step(
                source,
                source_dose,
                target_dose,
                source_condition.ea,
                source_condition.ed,
                target_condition.ed,
            )
            pred_mid, _ = self._euler_step(
                source,
                source_dose,
                mid_dose,
                source_condition.ea,
                source_condition.ed,
                mid_condition.ed,
            )
            pred_two_step, _ = self._euler_step(
                pred_mid,
                mid_dose,
                target_dose,
                source_condition.ea,
                mid_condition.ed,
                target_condition.ed,
            )

            mask = has_mid.float()
            local_velocity_loss = 0.5 * (velocity_1 + velocity_2)
            velocity_loss_per_sample = torch.where(has_mid, local_velocity_loss, direct_velocity_loss)

            consistency_per_sample = (pred_two_step - direct_endpoint).abs().flatten(1).mean(dim=1)
            losses["consistency"] = (consistency_per_sample * mask).sum() / mask.sum().clamp(min=1.0)

            if self.loss_weights.smooth > 0.0:
                pred_mid_condition = self._encode_with_input_grad(pred_mid.clamp(0.0, 1.0))
                pred_final_condition_for_smooth = self._encode_with_input_grad(pred_two_step.clamp(0.0, 1.0))
                dt1 = (mid_dose.float().view(-1, 1) - source_dose.float().view(-1, 1)).clamp(min=1e-3)
                dt2 = (target_dose.float().view(-1, 1) - mid_dose.float().view(-1, 1)).clamp(min=1e-3)
                source_ed = F.normalize(source_condition.ed.float(), dim=1, eps=1e-8)
                mid_ed = F.normalize(pred_mid_condition.ed.float(), dim=1, eps=1e-8)
                final_ed = F.normalize(pred_final_condition_for_smooth.ed.float(), dim=1, eps=1e-8)
                dose_velocity_1 = (mid_ed - source_ed) / dt1
                dose_velocity_2 = (final_ed - mid_ed) / dt2
                smooth_per_sample = (dose_velocity_2 - dose_velocity_1).abs().mean(dim=1)
                losses["smooth"] = (smooth_per_sample * mask).sum() / mask.sum().clamp(min=1.0)

        weights = self.loss_weights
        losses["velocity"] = velocity_loss_per_sample.mean()
        losses["l1"] = F.l1_loss(prediction, target)
        losses["ssim"] = 1.0 - compute_ssim(prediction.clamp(0.0, 1.0), target.clamp(0.0, 1.0))

        needs_prediction_embedding = any(
            value > 0.0
            for value in (weights.dose, weights.anatomy, weights.manifold, weights.order)
        )
        if needs_prediction_embedding:
            prediction_condition = self._encode_with_input_grad(prediction.clamp(0.0, 1.0))
        else:
            prediction_condition = target_condition

        losses["dose"] = self._cosine_loss(prediction_condition.ed, target_condition.ed)
        losses["anatomy"] = self._cosine_loss(prediction_condition.ea, source_condition.ea)
        losses["manifold"] = self.manifold_bank.manifold_loss(prediction_condition.ed, anatomy_label)
        losses["order"] = -F.cosine_similarity(
            prediction_condition.ed.float() - source_condition.ed.float(),
            target_condition.ed.float() - source_condition.ed.float(),
            dim=1,
            eps=1e-8,
        ).mean()

        total = (
            weights.velocity * losses["velocity"]
            + weights.l1 * losses["l1"]
            + weights.ssim * losses["ssim"]
            + weights.dose * losses["dose"]
            + weights.consistency * losses["consistency"]
            + weights.anatomy * losses["anatomy"]
            + weights.manifold * losses["manifold"]
            + weights.order * losses["order"]
            + weights.smooth * losses["smooth"]
        )
        losses["total"] = total
        losses["prediction"] = prediction.clamp(0.0, 1.0)
        return losses

    @torch.no_grad()
    def predict(
        self,
        source_image: torch.Tensor,
        source_dose: torch.Tensor | float,
        target_dose: torch.Tensor | float,
        *,
        target_ed: Optional[torch.Tensor] = None,
        anatomy_label: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        source_dose = self._as_dose_tensor(source_dose, source_image)
        target_dose = self._as_dose_tensor(target_dose, source_image)
        source_condition = self._encode_no_grad(source_image)

        outputs = []
        for index in range(source_image.shape[0]):
            current = source_image[index : index + 1]
            current_dose = source_dose[index : index + 1]
            final_dose = target_dose[index : index + 1]
            e_a = source_condition.ea[index : index + 1]
            current_ed = source_condition.ed[index : index + 1]
            final_ed = target_ed[index : index + 1] if target_ed is not None else current_ed
            anatomy = anatomy_label[index : index + 1] if anatomy_label is not None else None

            schedule = self._dose_schedule(float(current_dose.item()), float(final_dose.item()))
            for step_index, next_value in enumerate(schedule[1:], start=1):
                next_dose = torch.full_like(current_dose, next_value)
                is_final = step_index == len(schedule) - 1
                if is_final and target_ed is not None:
                    next_ed = final_ed
                else:
                    next_ed = self._manifold_ed_or_fallback(next_dose, anatomy, final_ed if target_ed is not None else current_ed)
                current, _ = self._euler_step(current, current_dose, next_dose, e_a, current_ed, next_ed)
                current = current.clamp(0.0, 1.0)
                current_dose = next_dose
                current_ed = next_ed
            outputs.append(current)

        return torch.cat(outputs, dim=0)
