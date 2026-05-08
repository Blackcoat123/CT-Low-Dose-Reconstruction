from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .da_conditioning import ConditioningOutput
from .util import compute_ssim


@dataclass(frozen=True)
class DoseTrajectoryLossWeights:
    l1: float = 1.0
    ssim: float = 0.5
    dose: float = 0.3
    consistency: float = 0.3
    anatomy: float = 0.1
    manifold: float = 0.1
    order: float = 0.05
    smooth: float = 0.05

    @classmethod
    def from_mapping(cls, values: Mapping[str, float]) -> "DoseTrajectoryLossWeights":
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
        raise RuntimeError(
            f"No manifold embedding anchor is available for dose {float(self.dose_values[dose_index].item()):.3f}."
        )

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
            outputs.append((1.0 - alpha) * low_embedding + alpha * high_embedding)
        return torch.stack(outputs, dim=0)


class DoseTrajectoryPipeline(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        conditioner: nn.Module,
        *,
        available_doses: Iterable[float],
        loss_weights: DoseTrajectoryLossWeights | Mapping[str, float] | None = None,
        manifold_momentum: float = 0.05,
    ) -> None:
        super().__init__()
        self.model = model
        self.conditioner = conditioner
        self.loss_weights = (
            loss_weights
            if isinstance(loss_weights, DoseTrajectoryLossWeights)
            else DoseTrajectoryLossWeights.from_mapping(loss_weights or {})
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

    def _encode_no_grad(self, images: torch.Tensor) -> ConditioningOutput:
        return self.conditioner(images)

    def _encode_with_input_grad(self, images: torch.Tensor) -> ConditioningOutput:
        if hasattr(self.conditioner, "forward_with_input_grad"):
            return self.conditioner.forward_with_input_grad(images)
        return self.conditioner(images)

    def _predict(
        self,
        source: torch.Tensor,
        source_dose: torch.Tensor,
        target_dose: torch.Tensor,
        source_condition: ConditioningOutput,
        target_ed: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(
            source,
            source_dose,
            target_dose,
            source_condition.ea,
            source_condition.ed,
            target_ed,
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        source = batch["source"]
        target = batch["target"]
        source_dose = batch["source_dose"]
        target_dose = batch["target_dose"]
        anatomy_label = batch["anatomy_label"]

        source_condition = self._encode_no_grad(source)
        target_condition = self._encode_no_grad(target)
        prediction = self._predict(source, source_dose, target_dose, source_condition, target_condition.ed)

        self.manifold_bank.update(source_condition.ed, source_dose, anatomy_label)
        self.manifold_bank.update(target_condition.ed, target_dose, anatomy_label)

        weights = self.loss_weights
        losses: Dict[str, torch.Tensor] = {}
        losses["l1"] = F.l1_loss(prediction, target)
        losses["ssim"] = 1.0 - compute_ssim(prediction.clamp(0.0, 1.0), target.clamp(0.0, 1.0))

        needs_prediction_embedding = any(
            value > 0.0
            for value in (weights.dose, weights.anatomy, weights.manifold, weights.order, weights.smooth)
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

        losses["consistency"] = self._zero(prediction)
        losses["smooth"] = self._zero(prediction)
        has_mid = batch["has_mid"].bool().view(-1)
        if bool(has_mid.any().item()) and (weights.consistency > 0.0 or weights.smooth > 0.0):
            mid = batch["mid"]
            mid_dose = batch["mid_dose"]
            mid_condition = self._encode_no_grad(mid)
            self.manifold_bank.update(mid_condition.ed, mid_dose, anatomy_label)

            pred_mid = self._predict(source, source_dose, mid_dose, source_condition, mid_condition.ed)
            pred_two_step = self.model(
                pred_mid,
                mid_dose,
                target_dose,
                source_condition.ea,
                mid_condition.ed,
                target_condition.ed,
            )
            consistency_per_sample = (pred_two_step - prediction).abs().flatten(1).mean(dim=1)
            mask = has_mid.float()
            losses["consistency"] = (consistency_per_sample * mask).sum() / mask.sum().clamp(min=1.0)

            if weights.smooth > 0.0:
                pred_mid_condition = self._encode_with_input_grad(pred_mid.clamp(0.0, 1.0))
                dt1 = (mid_dose.float().view(-1, 1) - source_dose.float().view(-1, 1)).clamp(min=1e-6)
                dt2 = (target_dose.float().view(-1, 1) - mid_dose.float().view(-1, 1)).clamp(min=1e-6)
                source_ed = F.normalize(source_condition.ed.float(), dim=1, eps=1e-8)
                mid_ed = F.normalize(pred_mid_condition.ed.float(), dim=1, eps=1e-8)
                pred_ed = F.normalize(prediction_condition.ed.float(), dim=1, eps=1e-8)
                velocity_1 = (mid_ed - source_ed) / dt1
                velocity_2 = (pred_ed - mid_ed) / dt2
                smooth_per_sample = (velocity_2 - velocity_1).abs().mean(dim=1)
                losses["smooth"] = (smooth_per_sample * mask).sum() / mask.sum().clamp(min=1.0)

        total = (
            weights.l1 * losses["l1"]
            + weights.ssim * losses["ssim"]
            + weights.dose * losses["dose"]
            + weights.consistency * losses["consistency"]
            + weights.anatomy * losses["anatomy"]
            + weights.manifold * losses["manifold"]
            + weights.order * losses["order"]
            + weights.smooth * losses["smooth"]
        )
        losses["total"] = total
        losses["prediction"] = prediction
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
        if isinstance(source_dose, float):
            source_dose = torch.full((source_image.shape[0],), source_dose, device=source_image.device)
        if isinstance(target_dose, float):
            target_dose = torch.full((source_image.shape[0],), target_dose, device=source_image.device)
        source_dose = source_dose.to(source_image.device).float().view(-1)
        target_dose = target_dose.to(source_image.device).float().view(-1)
        source_condition = self._encode_no_grad(source_image)
        if target_ed is None:
            target_ed = self.manifold_bank.interpolate(target_dose, anatomy_label).to(source_image.device)
        prediction = self._predict(source_image, source_dose, target_dose, source_condition, target_ed)
        return prediction.clamp(0.0, 1.0)
