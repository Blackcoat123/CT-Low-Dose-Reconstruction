from __future__ import annotations

import importlib.util
import os
from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from pretrain import FrozenViTWithTrainableHeads, MultiHeadSpatialPool

from .da_conditioning import BaseConditioner, ConditioningOutput


DEFAULT_PRETRAIN_CKPT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "pretrain_output", "pretrain_best_ep007.pth")
)
DEFAULT_MEDSAM_CKPT = "/DATA/grp9/models/FoundDiff/medsam_vit_b.pth"


def _load_torch_checkpoint(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


class CpuSafeMedSAMEncoder(nn.Module):
    PIXEL_MEAN = [123.675, 116.280, 103.530]
    PIXEL_STD = [58.395, 57.120, 57.375]

    def __init__(self, checkpoint_path: str) -> None:
        super().__init__()

        from segment_anything.modeling import ImageEncoderViT

        self.encoder = ImageEncoderViT(
            depth=12,
            embed_dim=768,
            img_size=1024,
            mlp_ratio=4,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_heads=12,
            patch_size=16,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=[2, 5, 8, 11],
            window_size=14,
            out_chans=256,
        )

        state_dict = _load_torch_checkpoint(checkpoint_path)
        if isinstance(state_dict, dict) and "model" in state_dict and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]

        encoder_state = {
            key[len("image_encoder."):]: value
            for key, value in state_dict.items()
            if key.startswith("image_encoder.")
        }
        if not encoder_state:
            raise KeyError(
                f"No image_encoder.* weights were found in the MedSAM checkpoint: {checkpoint_path}"
            )

        self.encoder.load_state_dict(encoder_state, strict=True)
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x3 = x.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(1024, 1024), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.PIXEL_MEAN, device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.PIXEL_STD, device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        return (x3 - mean) / std

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.preprocess(x))

    def forward_with_input_grad(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.preprocess(x))


class DAPretrainedConditioner(BaseConditioner):
    def __init__(
        self,
        *,
        pretrain_ckpt: Optional[str] = None,
        medsam_ckpt: Optional[str] = None,
        expected_ea_dim: int = 256,
        expected_ed_dim: int = 1024,
        rewindow_to_encoder: bool = True,
    ) -> None:
        self.rewindow_to_encoder = bool(rewindow_to_encoder)
        self.pretrain_ckpt = os.path.abspath(
            pretrain_ckpt or os.environ.get("FOUNDDIFF_PRETRAIN_CKPT", DEFAULT_PRETRAIN_CKPT)
        )
        self.medsam_ckpt = os.path.abspath(
            medsam_ckpt or os.environ.get("FOUNDDIFF_MEDSAM_CKPT", DEFAULT_MEDSAM_CKPT)
        )

        if not os.path.isfile(self.pretrain_ckpt):
            raise FileNotFoundError(
                f"Pretrain checkpoint not found at {self.pretrain_ckpt}. "
                "Pass --pretrain_ckpt or set FOUNDDIFF_PRETRAIN_CKPT."
            )
        if not os.path.isfile(self.medsam_ckpt):
            raise FileNotFoundError(
                f"MedSAM checkpoint not found at {self.medsam_ckpt}. "
                "Pass --medsam_ckpt or set FOUNDDIFF_MEDSAM_CKPT."
            )
        if importlib.util.find_spec("segment_anything") is None:
            raise ImportError(
                "segment_anything is required for the MedSAM conditioner but is not installed. "
                "Install or vendor segment_anything before running medsem-flow.py or medsem-diff.py."
            )

        super().__init__(
            raw_ea_dim=256,
            raw_ed_dim=1024,
            expected_ea_dim=expected_ea_dim,
            expected_ed_dim=expected_ed_dim,
        )

        self.medsam_encoder = CpuSafeMedSAMEncoder(self.medsam_ckpt)
        self.attn_pool = MultiHeadSpatialPool(256, 256, 4).cpu()
        self.vit = FrozenViTWithTrainableHeads(device="cpu")

        checkpoint = _load_torch_checkpoint(self.pretrain_ckpt)
        self.attn_pool.load_state_dict(checkpoint["attn_pool"], strict=True)
        self.vit.head1.load_state_dict(checkpoint["medclip_head1"], strict=True)

        self.medsam_encoder.eval()
        self.attn_pool.eval()
        self.vit.set_eval()
        for module in (self.medsam_encoder, self.attn_pool, self.vit):
            for parameter in module.parameters():
                parameter.requires_grad = False

    # The dose-flow pipeline windows its images at WL=-500/WW=3000 (lung), while
    # `pretrain.py` trains this encoder on WL=40/WW=400 (soft tissue).  Feeding
    # the encoder the flow window is not a small perturbation: on the same
    # checkpoint the dose head reads MAE 47.7% / r=+0.36 under the flow window and
    # MAE 4.3% / r=+0.988 under the pretraining window.  The embedding was never
    # broken -- it was being shown images unlike anything it saw in training.
    #
    # The flow window maps HU linearly onto [0,1] and is therefore invertible, and
    # the soft-tissue range the encoder wants (HU -160..240) lies entirely inside
    # the flow window's [-2000,1000], so the round trip is lossless.  Verified:
    # re-windowed flow images and native soft-tissue images give dose predictions
    # agreeing to 0.000 percentage points.
    SOURCE_WINDOW = (-500.0, 3000.0)   # what the dose-flow pipeline produces
    ENCODER_WINDOW = (40.0, 400.0)     # what pretrain.py trains on

    def _rewindow(self, images: torch.Tensor) -> torch.Tensor:
        source_level, source_width = self.SOURCE_WINDOW
        encoder_level, encoder_width = self.ENCODER_WINDOW
        hounsfield = images * source_width + (source_level - source_width / 2.0)
        lower = encoder_level - encoder_width / 2.0
        upper = encoder_level + encoder_width / 2.0
        return ((hounsfield - lower) / (upper - lower)).clamp(0.0, 1.0)

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError(f"Expected BCHW images, got shape {tuple(images.shape)}")

        if images.shape[1] != 1:
            images = images[:, :1]

        images = images.float()
        if self.rewindow_to_encoder:
            images = self._rewindow(images)
        image_min = float(images.min())
        image_max = float(images.max())
        if image_min >= 0.0 and image_max <= 1.0:
            images = images * 255.0
        elif image_min >= -1.0 and image_max <= 1.0:
            images = (images + 1.0) * 127.5
        return images

    def forward(self, images: torch.Tensor, need_ea: bool = True) -> ConditioningOutput:
        """Encode an image.  Set `need_ea=False` to skip the anatomy branch.

        The two embeddings cost wildly different amounts.  `e_d` comes from a
        ViT-B at 224x224 -- 196 tokens.  `e_a` comes from the MedSAM encoder at
        1024x1024 -- 4096 tokens, so about 40x the arithmetic, and it dominates
        this function entirely.  The dose-flow pipeline encodes three images per
        step but reads `e_a` from only one of them, so two of every three MedSAM
        passes were computed and discarded.
        """
        images = self._prepare_images(images)
        with torch.no_grad():
            raw_ea = None
            if need_ea:
                medsam_features = self.medsam_encoder(images)
                raw_ea, _ = self.attn_pool(medsam_features)
            raw_ed = self.vit(images)
        return self._format_output(score=None, raw_ea=raw_ea, raw_ed=raw_ed)

    def forward_with_input_grad(self, images: torch.Tensor) -> ConditioningOutput:
        """Encode an image while preserving gradients with respect to the image.

        All conditioner parameters remain frozen. This path exists for auxiliary
        losses on generated images, where gradients must flow back into the
        image predictor through the frozen encoders.
        """
        images = self._prepare_images(images)
        medsam_features = self.medsam_encoder.forward_with_input_grad(images)
        raw_ea, _ = self.attn_pool(medsam_features)
        raw_ed = self._vit_forward_with_input_grad(images)
        return self._format_output(score=None, raw_ea=raw_ea, raw_ed=raw_ed)

    def _vit_forward_with_input_grad(self, images: torch.Tensor) -> torch.Tensor:
        x3 = images.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.vit.IMG_MEAN, device=images.device, dtype=x3.dtype).view(1, 3, 1, 1)
        std = torch.tensor(self.vit.IMG_STD, device=images.device, dtype=x3.dtype).view(1, 3, 1, 1)
        x3 = (x3 / 255.0 - mean) / std
        features = self.vit.backbone(x3)
        return self.vit.head1(features)
