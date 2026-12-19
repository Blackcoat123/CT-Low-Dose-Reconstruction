from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import nn


def _init_projection(layer: nn.Linear) -> None:
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)


def build_projection(in_dim: int, out_dim: int) -> tuple[nn.Module, bool]:
    if in_dim == out_dim:
        return nn.Identity(), False

    layer = nn.Linear(in_dim, out_dim)
    _init_projection(layer)
    return layer, True


@dataclass
class ConditioningOutput:
    score: Optional[torch.Tensor]
    # None when the caller asked for the dose embedding only.  Producing `ea`
    # means running the MedSAM encoder at 1024x1024, roughly 40x the cost of the
    # 224x224 pass that produces `ed`, so it is skipped where it is not read.
    ea: Optional[torch.Tensor]
    ed: torch.Tensor


class BaseConditioner(nn.Module):
    def __init__(
        self,
        *,
        raw_ea_dim: int,
        raw_ed_dim: int,
        expected_ea_dim: int = 256,
        expected_ed_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.raw_ea_dim = int(raw_ea_dim)
        self.raw_ed_dim = int(raw_ed_dim)
        self.expected_ea_dim = int(expected_ea_dim)
        self.expected_ed_dim = int(expected_ed_dim)

        self.ea_projector, self.ea_projection_active = build_projection(
            self.raw_ea_dim, self.expected_ea_dim
        )
        self.ed_projector, self.ed_projection_active = build_projection(
            self.raw_ed_dim, self.expected_ed_dim
        )

    @property
    def projection_active(self) -> bool:
        return self.ea_projection_active or self.ed_projection_active

    @property
    def alignment_summary(self) -> str:
        if not self.projection_active:
            return "identity"
        return "projection"

    def _format_output(
        self,
        *,
        score: Optional[torch.Tensor],
        raw_ea: Optional[torch.Tensor],
        raw_ed: torch.Tensor,
    ) -> ConditioningOutput:
        # `raw_ea` is optional because the anatomy embedding is produced by a
        # far more expensive encoder than the dose embedding, and most call
        # sites need only the latter.  Callers that skip it get `ea=None` and
        # must not read it.
        ea = None if raw_ea is None else self.ea_projector(raw_ea)
        ed = self.ed_projector(raw_ed)
        return ConditioningOutput(score=score, ea=ea, ed=ed)


def build_conditioner(
    kind: Literal["clip", "medsem"],
    **kwargs,
) -> BaseConditioner:
    if kind == "clip":
        from .da_clip import DAClipConditioner

        return DAClipConditioner(**kwargs)

    if kind == "medsem":
        from .da_pretrained import DAPretrainedConditioner

        return DAPretrainedConditioner(**kwargs)

    raise ValueError(f"Unsupported conditioner kind: {kind}")
