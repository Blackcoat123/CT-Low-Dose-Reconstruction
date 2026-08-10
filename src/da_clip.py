from __future__ import annotations

import os
from typing import Optional

import torch
from torch import nn

from .DACLIP import CLIPIQA
from .da_conditioning import BaseConditioner, ConditioningOutput


DEFAULT_DACLIP_CKPT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "checkpoints", "daclip_clip_train", "best_model.pth")
)
DEFAULT_CLIP_BACKBONE = "/home/teaching/.cache/clip/RN50.pt"


def _load_torch_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class DAClipConditioner(BaseConditioner):
    def __init__(
        self,
        *,
        daclip_ckpt: Optional[str] = None,
        clip_backbone_path: Optional[str] = None,
        model_type: str = "clipiqa+",
        expected_ea_dim: int = 256,
        expected_ed_dim: int = 1024,
    ) -> None:
        self.daclip_ckpt = os.path.abspath(
            daclip_ckpt or os.environ.get("FOUNDDIFF_DACLIP_CKPT", DEFAULT_DACLIP_CKPT)
        )
        self.clip_backbone_path = clip_backbone_path or os.environ.get(
            "FOUNDDIFF_CLIP_BACKBONE", DEFAULT_CLIP_BACKBONE
        )
        self.model_type = model_type

        if not os.path.isfile(self.daclip_ckpt):
            raise FileNotFoundError(
                f"DA-CLIP checkpoint not found at {self.daclip_ckpt}. "
                "Pass --daclip_ckpt or set FOUNDDIFF_DACLIP_CKPT."
            )

        super().__init__(
            raw_ea_dim=256,
            raw_ed_dim=1024,
            expected_ea_dim=expected_ea_dim,
            expected_ed_dim=expected_ed_dim,
        )

        self.clip_model = CLIPIQA(
            model_type=self.model_type,
            backbone=self.clip_backbone_path,
            pretrained=False,
        )
        state_dict = _load_torch_checkpoint(self.daclip_ckpt)
        self.clip_model.load_state_dict(state_dict, strict=True)
        self.clip_model.eval()
        for parameter in self.clip_model.parameters():
            parameter.requires_grad = False

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected BCHW images, got shape {tuple(images.shape)}")

        if images.shape[1] == 1:
            return images.repeat(1, 3, 1, 1)
        if images.shape[1] == 3:
            return images
        raise ValueError(f"Expected 1 or 3 channels, got {images.shape[1]}")

    def forward(self, images: torch.Tensor) -> ConditioningOutput:
        images = self._prepare_images(images)
        score, raw_ed, raw_ea = self.clip_model(images)
        return self._format_output(score=score, raw_ea=raw_ea, raw_ed=raw_ed)
