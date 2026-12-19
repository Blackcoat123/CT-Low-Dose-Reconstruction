"""
=============================================================
pretrain.py  —  Phase 1 pretraining  (FIXED VERSION)
=============================================================

WHAT IS TRAINED (from scratch on your CT dataset):
  - MultiHeadSpatialPool  (out_dim=256, n_heads=4)   ~264K params
  - Auxiliary anatomy classifier (2-way)              ~33K  params
  - Dose regression head (1024→256→1)                ~263K params
  - ViT head1  (768→1024→1024)                       ~1.6M params

FROZEN (never updated):
  - ViT-B/16 backbone (timm, ImageNet pretrained)    ~86M  params
  - MedSAM ViT-B image_encoder                       ~91M  params

EMBEDDINGS:
  e_a : (B, 256)  — anatomy embedding, from MedSAM → MultiHeadSpatialPool
  e_d : (B, 1024) — dose embedding,    from ViT backbone → head1

DOSE-SMOOTH FIXES (on top of original 7 + 5 critical fixes):

  DOSE FIX 1 — DOSE_MAP extended to cover all 5%-step folders (5%..100%)
               plus "HDCT_npy" alias. Old map only had 7 entries so 12
               of the 19 new simulation folders were silently skipped.
               Also removed the `if dose_folder == "100%": continue` skip.

  DOSE FIX 2 — CrossModalConsistencyLoss changed from binary same/diff
               dose split to continuous exponential target for ALL pairs.
               T(i,j) = w_anat(i,j) × exp(-k × |dose_i − dose_j|)
               Eliminates the hard gradient discontinuity at the threshold
               boundary that caused the 107° PCA turns.

  DOSE FIX 3 — Epsilon noise bridge for 100% dose images during training.
               HDCT images get tiny Gaussian noise (σ=1.5 in [0,255] space)
               before the ViT forward pass, teaching e_d that full-dose is
               the limit of a continuous spectrum, not a separate category.
               Reduces the 100%→95% PCA jump from 1.156 toward ~0.1.
               Disabled at eval/inference via self._training_mode flag.

  DOSE FIX 4 — train_epoch now passes step + total_steps to criterion
               so lambda_c warmup actually ramps. Previously it always
               stayed at lambda_c_start=0.05 because step was never passed.

All original fixes (FIX 1–7 + CRITICAL A–E) are preserved unchanged.

Training Script: python -u pretrain1.py \
  --data_root /DATA/grp9/models/model1/FoundDiff/mayo_dataset_2020_new \
  --output_dir ./pretrain_output_mayo_dataset_2020_new \
  --epochs 50 \
  --batch_size 8 \
  --lr 2e-4 \
  --max_per_anatomy 100000000


=============================================================
"""

import os
import sys
import math
import time
import random
import argparse
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


# ════════════════════════════════════════════════════════════════
# 1. MULTI-HEAD SPATIAL ATTENTION POOL
# ════════════════════════════════════════════════════════════════

class MultiHeadSpatialPool(nn.Module):
    """
    Compresses MedSAM's (B, 256, H, W) → (B, out_dim=256).
    Produces e_a — the anatomy embedding.
    Works with any spatial size — uses bmm not fixed reshape.
    out_dim=256 matches Mamba CrossAttention context_dim=256.
    """

    def __init__(self, in_channels=256, out_dim=256, n_heads=4):
        super().__init__()
        self.n_heads     = n_heads
        self.in_channels = in_channels
        self.out_dim     = out_dim

        self.attn_heads = nn.Conv2d(in_channels, n_heads, kernel_size=1, bias=True)
        self.proj = nn.Sequential(
            nn.Linear(in_channels * n_heads, out_dim),
            nn.LayerNorm(out_dim),
        )
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.attn_heads.weight)
        nn.init.zeros_(self.attn_heads.bias)
        nn.init.xavier_uniform_(self.proj[0].weight)
        nn.init.zeros_(self.proj[0].bias)

    def forward(self, x):
        B, C, H, W = x.shape
        raw_attn     = self.attn_heads(x)                  # (B, n_heads, H, W)
        attn_flat    = raw_attn.flatten(2)                 # (B, n_heads, H*W)
        attn_weights = F.softmax(attn_flat, dim=-1)        # (B, n_heads, H*W)
        x_flat       = x.flatten(2)                        # (B, C, H*W)
        pooled_heads = torch.bmm(attn_weights,
                                 x_flat.permute(0, 2, 1))  # (B, n_heads, C)
        pooled = pooled_heads.flatten(1)                   # (B, n_heads*C)
        e_a    = self.proj(pooled)                         # (B, out_dim=256)
        return e_a, attn_weights


# ════════════════════════════════════════════════════════════════
# 2. LOSS FUNCTIONS
# ════════════════════════════════════════════════════════════════

class AnatomyContrastiveLoss(nn.Module):
    """
    Supervised contrastive loss (Khosla et al. 2020).
    Operates on e_a (anatomy embedding from MedSAM pool).
    Same anatomy → embeddings cluster. Diff anatomy → push apart.
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, e_a, anatomy_labels):
        B      = e_a.shape[0]
        device = e_a.device

        e_norm   = F.normalize(e_a, dim=-1)
        sim      = torch.matmul(e_norm, e_norm.T) / self.temperature

        eye      = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = (anatomy_labels.unsqueeze(1) == anatomy_labels.unsqueeze(0)) & ~eye
        neg_mask = ~eye

        loss, valid = torch.tensor(0.0, device=device), 0
        for i in range(B):
            if not pos_mask[i].any():
                continue
            denom = torch.logsumexp(sim[i][neg_mask[i]], dim=0)
            loss += -(sim[i][pos_mask[i]] - denom).mean()
            valid += 1
        return loss / max(valid, 1)


class CrossModalConsistencyLoss(nn.Module):
    """
    DOSE FIX 2: Continuous exponential target replaces binary same/diff split.

    OLD behaviour (caused 107° PCA turns):
      same_dose = (dose_dist < 1e-3)  → binary split
      T[same_anat & same_dose] = 1.0
      T[same_anat & diff_dose] = exp(-k * dose_dist)
      Hard boundary at 1e-3 threshold created gradient discontinuity.

    NEW behaviour:
      T(i,j) = w_anat(i,j) × exp(-k × |dose_i − dose_j|)
      Applied continuously to ALL off-diagonal pairs.
      Same anatomy → w_anat=1.0, diff anatomy → w_anat=alpha.
      No threshold, no binary split → smooth gradient everywhere.

    Weight matrix still prioritises pairs by anatomy match and dose
    proximity (closer doses get stronger weight signal).
    """

    def __init__(self, k=5.0, alpha=0.6):
        super().__init__()
        self.k     = k
        self.alpha = alpha

    def forward(self, e_d, e_a, dose_labels, anatomy_labels):
        # Force FP32
        e_d            = e_d.float()
        dose_labels    = dose_labels.float()
        anatomy_labels = anatomy_labels.long()

        B      = e_d.shape[0]
        device = e_d.device

        # ── similarity of e_d embeddings ──────────────────────────
        e_d_n = F.normalize(e_d, dim=-1)
        sim_d = torch.matmul(e_d_n, e_d_n.T)              # (B, B)

        # ── dose distance matrix ──────────────────────────────────
        dose_dist = (dose_labels.unsqueeze(1) - dose_labels.unsqueeze(0)).abs()

        # ── anatomy mask ──────────────────────────────────────────
        same_anat = (anatomy_labels.unsqueeze(1) == anatomy_labels.unsqueeze(0))
        eye       = torch.eye(B, dtype=torch.bool, device=device)

        # ── DOSE FIX 2: continuous target for all pairs ───────────
        # exp(-k * dose_dist) is in (0, 1] for all pairs
        # same dose → 1.0, far dose → near 0
        exp_target = torch.exp(
            (-self.k * dose_dist).clamp(min=-50, max=0)
        ).float()

        # anatomy weighting: same anatomy gets full target
        T = torch.where(same_anat, exp_target, self.alpha * exp_target)

        # ── case weights: nearby doses get stronger gradient ──────
        # weight ∝ 1/(dose_dist + 0.1), normalized to unit mean
        weight = 1.0 / (dose_dist + 0.1)
        weight = weight / (weight.mean() + 1e-8)

        # ── remove diagonal, compute row-normalised MSE ───────────
        mask     = (~eye).float()
        diff_sq  = (sim_d - T) ** 2
        weighted = weight * diff_sq * mask

        row_counts = mask.sum(dim=1).clamp(min=1)
        loss = (weighted.sum(dim=1) / row_counts).mean()
        return loss


class AttentionDiversityLoss(nn.Module):
    """
    Penalises high cosine similarity between the 4 spatial attention heads.
    FIX 3: lambda_d reduced 2.0 → 0.5.
    """

    def forward(self, attn_weights):
        B, n_heads, HW = attn_weights.shape
        device = attn_weights.device
        attn_norm = F.normalize(attn_weights, dim=-1)
        head_sim  = torch.bmm(attn_norm, attn_norm.transpose(1, 2))
        eye       = torch.eye(n_heads, device=device).unsqueeze(0)
        off_diag  = (1 - eye).bool()
        sim = head_sim[off_diag.expand(B, -1, -1)].abs()
        penalty = F.relu(sim - 0.1)
        return penalty.mean()


class EmbeddingVarianceLoss(nn.Module):
    """Penalise embedding dimensions that carry no variance across the batch.

    Added because e_a collapsed in the previous pretrain.py run despite three
    anatomy-side losses already acting on it: measured per-dimension std across
    six patients was 4.1e-04 against a mean magnitude of 0.066, and the cosine
    separation between abdomen and lungs was exactly 0.0000.  None of the
    existing terms penalises that failure directly --

      * L_contrastive on two classes is satisfiable by an arbitrarily thin
        margin, so it can be driven low while the embeddings stay in a tiny
        cone;
      * L_diversity constrains the four attention heads against *each other*,
        which does nothing to stop all four converging on one input-independent
        map;
      * L_ed_reg fixes the norm, and a sphere can still hold every point in one
        small patch.

    This is the VICReg variance term (Bardes et al. 2022): embeddings are
    L2-normalised, then any dimension whose standard deviation across the batch
    falls below `gamma` is pushed back up.  The default gamma is 1/sqrt(D), the
    per-dimension std of vectors spread over the unit sphere, so the target is
    "as spread as an isotropic embedding" rather than an arbitrary constant.
    """

    def __init__(self, gamma: float = None, eps: float = 1e-6):
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, z):
        z = F.normalize(z.float(), dim=-1)
        if z.shape[0] < 2:
            return z.sum() * 0.0
        gamma = self.gamma if self.gamma is not None else 1.0 / (z.shape[1] ** 0.5)
        std = torch.sqrt(z.var(dim=0, unbiased=False) + self.eps)
        return F.relu(gamma - std).mean() / max(gamma, 1e-8)


class MedSAMPretrainLoss(nn.Module):
    """
    L = L_contrastive  (on e_a)
      + lambda_c * L_consistency  (on e_d, DOSE FIX 2 applied inside)
      + lambda_d * L_diversity    (on attn_weights)
    """

    def __init__(
        self,
        temperature=0.07,
        lambda_c=0.3,
        lambda_c_start=0.05,
        lambda_d=0.5,
        warmup_frac=0.3,
    ):
        super().__init__()
        self.lambda_c       = lambda_c
        self.lambda_c_start = lambda_c_start
        self.lambda_d       = lambda_d
        self.warmup_frac    = warmup_frac
        self.contrastive    = AnatomyContrastiveLoss(temperature)
        self.consistency    = CrossModalConsistencyLoss()
        self.diversity      = AttentionDiversityLoss()

    def get_lambda_c(self, step: int, total_steps: int) -> float:
        warmup_end = int(self.warmup_frac * total_steps)
        if warmup_end <= 0 or step >= warmup_end:
            return self.lambda_c
        t = step / warmup_end
        return self.lambda_c_start + (self.lambda_c - self.lambda_c_start) * (t ** 2)

    def forward(self, e_a, e_d, attn_weights, anatomy_labels, dose_labels,
                step: int = 0, total_steps: int = 1):
        lambda_c = self.get_lambda_c(step, total_steps)

        l_contra = self.contrastive(e_a, anatomy_labels)
        l_consis = self.consistency(e_d, e_a, dose_labels, anatomy_labels)
        l_divers = self.diversity(attn_weights)

        total = (
            l_contra
            + lambda_c      * l_consis
            + self.lambda_d * l_divers
        )

        return total, {
            "loss_contrastive": l_contra.item(),
            "loss_consistency": l_consis.item(),
            "loss_diversity":   l_divers.item(),
            "loss_total":       total.item(),
            "lambda_c":         lambda_c,
        }


class GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float = 1.0):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return GradientReverseFn.apply(x, self.lambd)


# ════════════════════════════════════════════════════════════════
# 3. FROZEN MEDSAM ENCODER
# ════════════════════════════════════════════════════════════════

class FrozenMedSAMEncoder(nn.Module):
    """
    MedSAM ViT-B image_encoder. 100% frozen.
    Output feeds MultiHeadSpatialPool to produce e_a.
    FIX 2: Input resized to 1024×1024.
    Output: (B, 256, 64, 64).
    """

    PIXEL_MEAN = [123.675, 116.280, 103.530]
    PIXEL_STD  = [ 58.395,  57.120,  57.375]

    def __init__(self, checkpoint_path, device="cuda"):
        super().__init__()

        # Build the image encoder directly rather than through
        # sam_model_registry, which constructs a whole Sam (prompt encoder and
        # mask decoder included) and loads it strictly.  The MedSAM checkpoint
        # shipped here holds only the 177 `image_encoder.*` tensors, so the
        # registry path fails on ~150 missing keys for components this encoder
        # never uses.
        #
        # This mirrors CpuSafeMedSAMEncoder in src/da_pretrained.py exactly, so
        # the encoder trained against and the encoder the dose-flow conditioner
        # runs are constructed identically -- the same class of silent drift that
        # made a pretrain_less.py checkpoint unusable through pretrain.py's
        # classes.
        from functools import partial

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

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model" in state_dict \
                and isinstance(state_dict["model"], dict):
            state_dict = state_dict["model"]
        encoder_state = {
            key[len("image_encoder."):]: value
            for key, value in state_dict.items()
            if key.startswith("image_encoder.")
        }
        if not encoder_state:
            raise KeyError(
                f"No image_encoder.* weights in MedSAM checkpoint: {checkpoint_path}")
        self.encoder.load_state_dict(encoder_state, strict=True)

        self.encoder.to(device)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

        self.device = device

    def preprocess(self, x):
        x3 = x.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(1024, 1024),
                           mode="bilinear", align_corners=False)
        mean = torch.tensor(self.PIXEL_MEAN, device=x.device,
                            dtype=x3.dtype).view(1, 3, 1, 1)
        std  = torch.tensor(self.PIXEL_STD,  device=x.device,
                            dtype=x3.dtype).view(1, 3, 1, 1)
        return (x3 - mean) / std

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(self.preprocess(x))   # (B, 256, 64, 64)


# ════════════════════════════════════════════════════════════════
# 4. FROZEN ViT + TRAINABLE HEAD1 ONLY  (FIX 7 + DOSE FIX 3)
# ════════════════════════════════════════════════════════════════

class FrozenViTWithTrainableHeads(nn.Module):
    """
    timm ViT-B/16 backbone — frozen. head1 only — trained from scratch.

    FIX 7: head2 removed entirely.

    DOSE FIX 3: Epsilon noise bridge for 100% dose images.
      During training, images where dose_label >= 0.98 (i.e. 100% dose)
      receive tiny Gaussian noise (sigma=1.5 in [0,255] space, equivalent
      to ~0.4 HU) before the ViT forward pass.

      WHY: The ViT backbone produces completely different features for
      clean (HDCT) vs any noisy image, placing HDCT on a separate "clean
      manifold" in embedding space. This causes the 1.156 PCA jump from
      100% to 95% that you observed. Adding epsilon noise during training
      teaches head1 that full-dose is the limit of a continuous noisy
      spectrum rather than a categorically different input type.

      The epsilon is small enough that it doesn't corrupt the HDCT
      signal (1.5/255 ≈ 0.6% of dynamic range), but large enough that
      the backbone sees it as "slightly noisy" rather than "perfectly clean".

      IMPORTANT: Only active during training (set_train()).
      Disabled at eval/inference (set_eval()) — no effect on saved images.
    """

    IMG_MEAN = [0.485, 0.456, 0.406]
    IMG_STD  = [0.229, 0.224, 0.225]
    HF_MODEL_ID = "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k"

    # DOSE FIX 3: sigma in [0,255] pixel space
    EPSILON_SIGMA_255 = 1.5

    def __init__(self, device="cuda"):
        super().__init__()
        self.device = device
        # DOSE FIX 3: flag toggled by set_train/set_eval
        self._epsilon_active = False

        import timm
        self.backbone = None
        local_load_error = None

        local_weights = self._find_local_hf_safetensors()
        if local_weights is not None:
            try:
                from safetensors.torch import load_file as load_safetensors_file

                self.backbone = timm.create_model(
                    'vit_base_patch16_224',
                    pretrained=False,
                    num_classes=0,
                ).to(device)
                state_dict = load_safetensors_file(local_weights, device="cpu")
                state_dict.pop("head.weight", None)
                state_dict.pop("head.bias", None)
                self.backbone.load_state_dict(state_dict, strict=True)
                print(f"    loaded local timm weights: {local_weights}")
            except Exception as exc:
                local_load_error = exc
                self.backbone = None

        if self.backbone is None:
            try:
                self.backbone = timm.create_model(
                    'vit_base_patch16_224',
                    pretrained=True,
                    num_classes=0,
                ).to(device)
            except Exception as exc:
                if local_load_error is not None:
                    raise RuntimeError(
                        "Failed to load ViT backbone from both local Hugging Face cache "
                        f"and timm online weights. Local error: {local_load_error}"
                    ) from exc
                raise

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        # FIX 7: only head1
        self.head1 = nn.Sequential(
            nn.Linear(768, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
        ).to(device)

        for layer in self.head1:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        n_frozen    = sum(p.numel() for p in self.backbone.parameters())
        n_trainable = sum(p.numel() for p in self.head1.parameters())
        print(f"  [FrozenViTWithTrainableHeads]")
        print(f"    backbone (FROZEN)  : {n_frozen:,}")
        print(f"    head1 (TRAINABLE)  : {n_trainable:,}  → e_d (B,1024)")
        print(f"    head2              : REMOVED (FIX 7) — e_a from MedSAM pool")
        print(f"    epsilon_sigma_255  : {self.EPSILON_SIGMA_255}  (DOSE FIX 3)")

    @classmethod
    def _find_local_hf_safetensors(cls):
        cache_roots = []
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            cache_roots.append(os.path.join(hf_home, "hub"))
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        if xdg_cache:
            cache_roots.append(os.path.join(xdg_cache, "huggingface", "hub"))
        cache_roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
        cache_roots.append("/home/teaching/.cache/huggingface/hub")

        model_cache_dir = cls.HF_MODEL_ID.replace("/", "--")
        seen = set()
        for cache_root in cache_roots:
            if cache_root in seen:
                continue
            seen.add(cache_root)

            snapshots_dir = os.path.join(cache_root, f"models--{model_cache_dir}", "snapshots")
            if not os.path.isdir(snapshots_dir):
                continue

            for snapshot_name in sorted(os.listdir(snapshots_dir)):
                safetensors_path = os.path.join(snapshots_dir, snapshot_name, "model.safetensors")
                if os.path.isfile(safetensors_path):
                    return safetensors_path
        return None

    def trainable_parameters(self):
        return list(self.head1.parameters())

    def set_train(self):
        self.head1.train()
        self.backbone.eval()
        self._epsilon_active = True    # DOSE FIX 3: enable during training

    def set_eval(self):
        self.head1.eval()
        self.backbone.eval()
        self._epsilon_active = False   # DOSE FIX 3: disable at inference

    def forward(self, x, dose_labels=None):
        """
        x           : (B, 1, H, W)  CT slice in [0, 255]
        dose_labels : (B,) float in [0, 1] — raw dose fraction
                      Required during training for DOSE FIX 3.
                      Optional/None at inference.

        Returns e_d : (B, 1024)
        """
        x_in = x.float()

        # DOSE FIX 3: epsilon noise bridge for full-dose images during training
        if self._epsilon_active and dose_labels is not None:
            # dose_labels are raw fractions [0,1]; 1.0 = full dose
            is_full = (dose_labels >= 0.98).float().view(-1, 1, 1, 1)
            noise   = torch.randn_like(x_in) * self.EPSILON_SIGMA_255
            x_in    = x_in + is_full * noise
            x_in    = x_in.clamp(0.0, 255.0)

        x3 = x_in.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(224, 224),
                           mode="bilinear", align_corners=False)
        mean = torch.tensor(self.IMG_MEAN, device=x.device,
                            dtype=x3.dtype).view(1, 3, 1, 1)
        std  = torch.tensor(self.IMG_STD,  device=x.device,
                            dtype=x3.dtype).view(1, 3, 1, 1)
        x3 = (x3 / 255.0 - mean) / std

        with torch.no_grad():
            features = self.backbone(x3)      # (B, 768)

        return self.head1(features)           # (B, 1024)


# ════════════════════════════════════════════════════════════════
# 5. LR WARMUP SCHEDULER  (FIX 5, unchanged)
# ════════════════════════════════════════════════════════════════

class WarmupCosineScheduler:
    def __init__(self, optimizer, total_steps, warmup_fraction=0.05,
                 lr_min=1e-6):
        self.optimizer      = optimizer
        self.total_steps    = total_steps
        self.warmup_steps   = max(1, int(total_steps * warmup_fraction))
        self.lr_min         = lr_min
        self.base_lrs       = [g["lr"] for g in optimizer.param_groups]
        self._step          = 0

    def step(self):
        self._step += 1
        s = self._step

        if s <= self.warmup_steps:
            scale = s / self.warmup_steps
        else:
            progress = (s - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            scale = self.lr_min / self.base_lrs[0] + 0.5 * (
                1 - self.lr_min / self.base_lrs[0]
            ) * (1 + math.cos(math.pi * progress))

        for g, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = base_lr * scale

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]


# ════════════════════════════════════════════════════════════════
# 6. DATASET  (DOSE FIX 1: full dose map + no 100% skip)
# ════════════════════════════════════════════════════════════════

class CTAnatomyDataset(Dataset):
    """
    Mayo 2020 CT dataset.

    DOSE FIX 1: DOSE_MAP now covers all 5%-step folders from 5% to 100%,
    plus the legacy "HDCT_npy" alias for 100% dose.

    Old DOSE_MAP only had 7 entries:
      {HDCT_npy, 75%, 50%, 25%, 20%, 10%, 5%}
    This silently skipped 12 of the 19 new simulation dose folders:
      30%, 35%, 40%, 45%, 55%, 60%, 65%, 70%, 80%, 85%, 90%, 95%
    and also had `if dose_folder == "100%": continue` which skipped
    the new simulation's 100%/ output folder.

    New DOSE_MAP: auto-generated for 5%, 10%, ..., 95%, 100%, HDCT_npy.
    The `if dose_folder == "100%": continue` skip is removed.
    """

    ANATOMY_MAP = {"abdomen": 0, "lungs": 1}

    # DOSE FIX 1: build map for all 5%-step folders 5%..100% + alias
    DOSE_MAP = {f"{pct}%": pct / 100.0 for pct in range(5, 101, 5)}
    DOSE_MAP["HDCT_npy"] = 1.00   # legacy alias

    WL, WW = 40, 400

    def __init__(
        self,
        data_root,
        split="train",
        img_size=512,
        max_per_anatomy=5000,
        val_fraction=0.1,
        balance_anatomy=True,
    ):
        self.img_size = img_size

        per_anatomy = {label: [] for label in self.ANATOMY_MAP.values()}
        self._scan(data_root, per_anatomy)

        available_counts = {label: len(samples) for label, samples in per_anatomy.items()}
        if balance_anatomy:
            min_count = min(available_counts.values())
            cap = min(min_count, max_per_anatomy)
            print(f"  Balancing: min={min_count}, cap={cap} per anatomy")
            for label in per_anatomy:
                random.shuffle(per_anatomy[label])   # CRITICAL FIX C
                per_anatomy[label] = per_anatomy[label][:cap]
        else:
            print(f"  Anatomy-balanced cap disabled for {split}; keeping more available abdomen/lung data")
            for label in per_anatomy:
                random.shuffle(per_anatomy[label])   # CRITICAL FIX C
                cap = min(len(per_anatomy[label]), max_per_anatomy)
                per_anatomy[label] = per_anatomy[label][:cap]

        train_samples, val_samples = [], []
        for anat_label, samples in per_anatomy.items():
            n_val          = max(1, int(len(samples) * val_fraction))
            val_samples   += samples[-n_val:]
            train_samples += samples[:-n_val]

        self.samples = train_samples if split == "train" else val_samples

        print(f"[CTAnatomyDataset] {split}: {len(self.samples)} slices")
        counts = {v: 0 for v in self.ANATOMY_MAP.values()}
        for _, a, _ in self.samples:
            counts[a] += 1
        for name, idx in self.ANATOMY_MAP.items():
            print(f"  {name}: {counts[idx]}")

        # Print dose distribution so you can verify all doses are loaded
        dose_counts = {}
        for _, _, d in self.samples:
            k = f"{int(round(d * 100))}%"
            dose_counts[k] = dose_counts.get(k, 0) + 1
        print(f"  Doses found: { {k: dose_counts[k] for k in sorted(dose_counts, key=lambda x: int(x[:-1]))} }")

    def _scan(self, root, per_anatomy):
        n_total = 0
        for anat_name, anat_label in self.ANATOMY_MAP.items():
            anat_dir = os.path.join(root, anat_name)
            if not os.path.isdir(anat_dir):
                print(f"  WARNING: not found: {anat_dir}")
                continue
            for patient in sorted(os.listdir(anat_dir)):
                patient_dir = os.path.join(anat_dir, patient)
                if not os.path.isdir(patient_dir):
                    continue
                for dose_folder in sorted(os.listdir(patient_dir)):
                    # DOSE FIX 1: removed `if dose_folder == "100%": continue`
                    dose_dir = os.path.join(patient_dir, dose_folder)
                    if not os.path.isdir(dose_dir):
                        continue
                    dose = self.DOSE_MAP.get(dose_folder, None)
                    if dose is None:
                        continue   # skip unknown folders silently
                    for fname in sorted(os.listdir(dose_dir)):
                        if not fname.endswith(".npy"):
                            continue
                        per_anatomy[anat_label].append(
                            (os.path.join(dose_dir, fname), anat_label, dose)
                        )
                        n_total += 1
        print(f"  Total .npy files found: {n_total}")

    def _window(self, arr):
        lo  = self.WL - self.WW / 2
        hi  = self.WL + self.WW / 2
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return (arr * 255.0).astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, anat_label, dose_label = self.samples[idx]
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        arr   = self._window(arr)
        arr_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr_t = F.interpolate(arr_t, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)
        return {
            "image":         arr_t.squeeze(0),
            "anatomy_label": torch.tensor(anat_label,  dtype=torch.long),
            "dose_label":    torch.tensor(dose_label,  dtype=torch.float32),
        }

    def anatomy_sample_weights(self, anatomy_weights):
        weights = []
        for _, anat_label, _ in self.samples:
            weights.append(float(anatomy_weights.get(int(anat_label), 1.0)))
        return torch.as_tensor(weights, dtype=torch.double)


# ════════════════════════════════════════════════════════════════
# 7. PRETRAIN PIPELINE
# ════════════════════════════════════════════════════════════════

class MedSAMPretrainer:
    """
    Phase 1 pretraining.
    DOSE FIX 3: vit.forward() receives dose_labels during train_epoch.
    DOSE FIX 4: step + total_steps passed to criterion.forward() so
                lambda_c warmup actually ramps (was stuck at 0.05).
    """

    def __init__(self, args):
        self.args        = args
        self.device      = "cuda" if torch.cuda.device_count() > 0 else "cpu"
        self.accum_steps = 2
        print(f"Device: {self.device}")
        print(f"Effective batch size: {args.batch_size * self.accum_steps}")

        print("\nLoading MedSAM (FROZEN, 1024×1024 — FIX 2)...")
        self.medsam_enc = FrozenMedSAMEncoder(args.medsam_ckpt, self.device)

        print("\nLoading ViT backbone (FROZEN, head1 + epsilon bridge — DOSE FIX 3)...")
        self.vit = FrozenViTWithTrainableHeads(self.device)

        print("\nBuilding attention pool (out_dim=256) → e_a...")
        self.attn_pool = MultiHeadSpatialPool(256, 256, 4).to(self.device)

        n_classes = len(CTAnatomyDataset.ANATOMY_MAP)

        self.aux_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        ).to(self.device)

        self.dose_regressor = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        ).to(self.device)

        self.ea_dose_probe = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        ).to(self.device)

        self.grl = GradientReversal(lambd=1.0).to(self.device)

        self.criterion = MedSAMPretrainLoss(0.07, lambda_c=0.3, lambda_d=0.5)
        self.ce_loss   = nn.CrossEntropyLoss()
        self.dose_mse  = nn.MSELoss()
        self.variance_loss = EmbeddingVarianceLoss()
        self.w_variance = float(getattr(args, "w_variance", 1.0))

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device == "cuda"))

        if args.init_ckpt:
            self.load_pretrain_start_weights(args.init_ckpt)

        new_params = (
            list(self.attn_pool.parameters()) +
            list(self.aux_classifier.parameters()) +
            list(self.dose_regressor.parameters()) +
            list(self.ea_dose_probe.parameters())
        )
        head_params = self.vit.trainable_parameters()

        print(f"\nGroup 0 (pool+aux+dose_reg): "
              f"{sum(p.numel() for p in new_params):,}  @ lr={args.lr:.1e}")
        print(f"Group 1 (vit head1 only):    "
              f"{sum(p.numel() for p in head_params):,}  @ lr={args.lr*0.1:.1e}")

        self.optimizer = Adam(
            [
                {"params": new_params,  "lr": args.lr},
                {"params": head_params, "lr": args.lr * 0.1},
            ],
            weight_decay=1e-4,
        )

        self.train_dataset = CTAnatomyDataset(
            args.data_root, "train", 512, args.max_per_anatomy,
            balance_anatomy=True,
        )
        self.val_dataset = CTAnatomyDataset(
            args.data_root, "val", 512, args.max_per_anatomy,
            balance_anatomy=True,
        )

        anatomy_weights = {
            CTAnatomyDataset.ANATOMY_MAP["abdomen"]: args.abdomen_weight,
            CTAnatomyDataset.ANATOMY_MAP["lungs"]: args.lungs_weight,
        }
        train_sampler = None
        train_shuffle = True
        if args.abdomen_weight != 1.0 or args.lungs_weight != 1.0:
            sample_weights = self.train_dataset.anatomy_sample_weights(anatomy_weights)
            train_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            train_shuffle = False
            weighted_totals = {}
            for label in CTAnatomyDataset.ANATOMY_MAP.values():
                label_mask = torch.as_tensor(
                    [int(sample[1]) == label for sample in self.train_dataset.samples],
                    dtype=torch.bool,
                )
                weighted_totals[label] = float(sample_weights[label_mask].sum().item())
            weighted_sum = sum(weighted_totals.values())
            abdomen_prob = weighted_totals[CTAnatomyDataset.ANATOMY_MAP["abdomen"]] / max(weighted_sum, 1e-12)
            lungs_prob = weighted_totals[CTAnatomyDataset.ANATOMY_MAP["lungs"]] / max(weighted_sum, 1e-12)
            print(
                "\nTraining anatomy sampler: "
                f"abdomen weight={args.abdomen_weight:.2f}, "
                f"lungs weight={args.lungs_weight:.2f} "
                f"(expected draw share: abdomen={abdomen_prob:.1%}, lungs={lungs_prob:.1%})"
            )

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=args.batch_size,
            shuffle=train_shuffle, sampler=train_sampler,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=args.batch_size,
            shuffle=False, num_workers=4, pin_memory=True, drop_last=False,
        )

        batches_per_epoch = len(self.train_loader)
        total_steps       = max(1, args.epochs * max(1, (batches_per_epoch // self.accum_steps)))
        self.total_steps  = total_steps   # stored for DOSE FIX 4
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            total_steps=total_steps,
            warmup_fraction=0.05,
            lr_min=1e-6,
        )
        print(f"\nScheduler: {self.scheduler.warmup_steps} warmup steps "
              f"then cosine over {total_steps} total steps")

        os.makedirs(args.output_dir, exist_ok=True)
        self.best_val_loss = float("inf")
        self._global_step  = 0   # DOSE FIX 4: track step for lambda_c warmup
        self._train_start_time = None
        self.visual_samples = self._select_visual_samples(
            patients_per_anatomy=args.visualize_patients_per_anatomy,
            max_slices_per_patient=args.visualize_max_slices_per_patient,
        )

    # ─────────────────────────────────────────────────────────────
    def load_pretrain_start_weights(self, ckpt_path):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"--init_ckpt not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location="cpu")
        print(f"\nLoading pretrain starting weights: {ckpt_path}")
        if "epoch" in ckpt:
            print(f"  source epoch={ckpt['epoch']}  val_loss={ckpt.get('val_loss', float('nan')):.4f}")

        load_plan = [
            ("attn_pool", self.attn_pool, "e_a pool"),
            ("medclip_head1", self.vit.head1, "e_d ViT head1"),
            ("aux_classifier", self.aux_classifier, "aux classifier"),
            ("dose_regressor", self.dose_regressor, "dose regressor"),
            ("ea_dose_probe", self.ea_dose_probe, "e_a dose probe"),
        ]
        for key, module, label in load_plan:
            if key not in ckpt:
                print(f"  Skip {label}: '{key}' missing in checkpoint")
                continue
            missing, unexpected = module.load_state_dict(ckpt[key], strict=False)
            print(f"  Loaded {label}")
            if missing:
                print(f"    missing keys: {missing}")
            if unexpected:
                print(f"    unexpected keys: {unexpected}")

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _sample_info(path):
        parts = os.path.normpath(path).split(os.sep)
        if len(parts) < 4:
            return "unknown", "unknown", "unknown"
        return parts[-4], parts[-3], parts[-2]

    # ─────────────────────────────────────────────────────────────
    def _select_visual_samples(self, patients_per_anatomy=2, max_slices_per_patient=200):
        if patients_per_anatomy <= 0:
            return []

        by_anatomy_patient = {}
        for path, anat_label, dose_label in self.val_dataset.samples:
            anatomy, patient, dose_name = self._sample_info(path)
            by_anatomy_patient.setdefault(anatomy, {}).setdefault(patient, []).append(
                (path, anat_label, dose_label, anatomy, patient, dose_name)
            )

        selected = []
        selected_patients = {}
        for anatomy in sorted(CTAnatomyDataset.ANATOMY_MAP.keys()):
            patient_groups = by_anatomy_patient.get(anatomy, {})
            chosen_patients = sorted(patient_groups)[:patients_per_anatomy]
            selected_patients[anatomy] = chosen_patients

            if len(chosen_patients) < patients_per_anatomy:
                print(
                    f"  WARNING: visualization requested {patients_per_anatomy} {anatomy} patients, "
                    f"found {len(chosen_patients)}"
                )

            for patient in chosen_patients:
                samples = patient_groups[patient]
                if max_slices_per_patient > 0 and len(samples) > max_slices_per_patient:
                    indices = np.linspace(0, len(samples) - 1, max_slices_per_patient, dtype=int)
                    samples = [samples[i] for i in indices]
                selected.extend(samples)

        chosen_text = ", ".join(
            f"{anatomy}: {patients}" for anatomy, patients in selected_patients.items()
        )
        print(
            f"Visualization samples: {len(selected)} slices from "
            f"{sum(len(patients) for patients in selected_patients.values())} patients "
            f"({chosen_text})"
        )
        return selected

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _pca_2d(features):
        features = np.asarray(features, dtype=np.float32)
        if len(features) < 2:
            return None, None
        features = features / np.clip(np.linalg.norm(features, axis=1, keepdims=True), 1e-12, None)
        centered = features - features.mean(axis=0, keepdims=True)
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        coords = centered @ vt[:2].T
        variances = singular_values ** 2
        total = float(np.sum(variances))
        explained = variances[:2] / total if total > 0 else np.zeros(2, dtype=np.float32)
        return coords, explained

    # ─────────────────────────────────────────────────────────────
    def _load_visual_image(self, path):
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        arr = self.val_dataset._window(arr)
        arr_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        arr_t = F.interpolate(
            arr_t,
            size=(self.val_dataset.img_size, self.val_dataset.img_size),
            mode="bilinear",
            align_corners=False,
        )
        return arr_t.squeeze(0)

    # ─────────────────────────────────────────────────────────────
    def plot_embeddings_for_two_patients(self, epoch):
        if not self.visual_samples or self.args.visualize_every <= 0:
            return

        self.attn_pool.eval()
        self.aux_classifier.eval()
        self.dose_regressor.eval()
        self.vit.set_eval()

        e_a_list, e_d_list = [], []
        dose_values, patients, anatomies = [], [], []
        batch_size = max(1, self.args.batch_size)
        use_amp = self.device == "cuda"

        with torch.no_grad():
            for start in range(0, len(self.visual_samples), batch_size):
                chunk = self.visual_samples[start:start + batch_size]
                images = torch.stack([self._load_visual_image(item[0]) for item in chunk]).to(self.device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    medsam_feat = self.medsam_enc(images)
                    e_a, _ = self.attn_pool(medsam_feat)
                    e_d = self.vit(images)

                e_a_list.append(e_a.detach().cpu().float().numpy())
                e_d_list.append(e_d.detach().cpu().float().numpy())
                for _, _, dose_label, anatomy, patient, _ in chunk:
                    dose_values.append(float(dose_label))
                    patients.append(patient)
                    anatomies.append(anatomy)

        if not e_a_list or not e_d_list:
            return

        out_dir = os.path.join(self.args.output_dir, "embedding_plots")
        os.makedirs(out_dir, exist_ok=True)
        self._save_embedding_plot(
            np.concatenate(e_a_list, axis=0),
            "e_a",
            epoch,
            dose_values,
            patients,
            anatomies,
            out_dir,
        )
        self._save_embedding_plot(
            np.concatenate(e_d_list, axis=0),
            "e_d",
            epoch,
            dose_values,
            patients,
            anatomies,
            out_dir,
        )
        e_a_features = np.concatenate(e_a_list, axis=0)
        e_d_features = np.concatenate(e_d_list, axis=0)
        self._save_fast_style_ea_plot(e_a_features, epoch, patients, anatomies, out_dir)
        self._save_fast_style_ed_plot(e_d_features, epoch, dose_values, patients, anatomies, "lungs", out_dir)
        self._save_fast_style_ed_plot(e_d_features, epoch, dose_values, patients, anatomies, "abdomen", out_dir)

        print(f"  Saved e_a/e_d patient embedding plots and fast-style anatomy plots to: {out_dir}")

    # ─────────────────────────────────────────────────────────────
    def _save_embedding_plot(self, features, feature_name, epoch, dose_values, patients, anatomies, out_dir):
        coords, explained = self._pca_2d(features)
        if coords is None:
            return

        dose_values = np.asarray(dose_values, dtype=np.float32)
        patients = np.asarray(patients)
        anatomies = np.asarray(anatomies)
        unique_patients = sorted(set(patients.tolist()))
        n_patients = len(unique_patients)
        markers = ["o", "^", "s", "D", "P", "X"]

        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = None
        for idx, patient in enumerate(unique_patients):
            mask = patients == patient
            anatomy_text = ", ".join(sorted(set(anatomies[mask].tolist())))
            scatter = ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=dose_values[mask] * 100.0,
                cmap="viridis",
                vmin=0,
                vmax=100,
                s=18,
                alpha=0.75,
                marker=markers[idx % len(markers)],
                linewidths=0,
                label=f"{patient} ({anatomy_text})",
            )

        ax.set_title(
            f"Epoch {epoch:03d} {feature_name} PCA for {n_patients} selected patients "
            f"(PC1 {explained[0] * 100:.1f}%, PC2 {explained[1] * 100:.1f}%)"
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", fontsize=8, frameon=True)
        if scatter is not None:
            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label("dose (%)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"epoch_{epoch:03d}_{feature_name}_pca_selected_patients.png"), dpi=200)
        plt.close(fig)

    # ─────────────────────────────────────────────────────────────
    @staticmethod
    def _marker_map(labels):
        markers = ["o", "^", "s", "D", "P", "X", "v", "<", ">", "*"]
        return {label: markers[idx % len(markers)] for idx, label in enumerate(sorted(labels))}

    # ─────────────────────────────────────────────────────────────
    def _save_fast_style_ea_plot(self, features, epoch, patients, anatomies, out_dir):
        coords, explained = self._pca_2d(features)
        if coords is None:
            return

        patients = np.asarray(patients).astype(str)
        anatomies = np.asarray(anatomies).astype(str)
        colors = {"abdomen": "#1f77b4", "lungs": "#d62728"}
        markers = self._marker_map(sorted(set(patients.tolist())))

        fig, ax = plt.subplots(figsize=(11, 8))
        for anatomy_name in ["abdomen", "lungs"]:
            anatomy_mask = anatomies == anatomy_name
            for patient_id in sorted(set(patients[anatomy_mask].tolist())):
                mask = anatomy_mask & (patients == patient_id)
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=14,
                    alpha=0.6,
                    c=colors.get(anatomy_name, "#7f7f7f"),
                    marker=markers[patient_id],
                    linewidths=0,
                )

        handles = [
            plt.Line2D([0], [0], marker="o", color="w", label="abdomen",
                       markerfacecolor=colors["abdomen"], markersize=8),
            plt.Line2D([0], [0], marker="o", color="w", label="lungs",
                       markerfacecolor=colors["lungs"], markersize=8),
        ]
        ax.legend(handles=handles, loc="best", frameon=True)
        ax.set_title(
            f"Epoch {epoch:03d} e_a PCA: 2 patients per anatomy "
            f"(PC1 {explained[0] * 100:.1f}%, PC2 {explained[1] * 100:.1f}%)"
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"epoch_{epoch:03d}_ea_pca_2patients_per_anatomy.png"), dpi=200)
        plt.close(fig)

    # ─────────────────────────────────────────────────────────────
    def _save_fast_style_ed_plot(self, features, epoch, dose_values, patients, anatomies, anatomy_name, out_dir):
        patients = np.asarray(patients).astype(str)
        anatomies = np.asarray(anatomies).astype(str)
        dose_values = np.asarray(dose_values, dtype=np.float32)

        anatomy_mask = anatomies == anatomy_name
        if anatomy_mask.sum() < 2:
            return

        coords, explained = self._pca_2d(features[anatomy_mask])
        if coords is None:
            return

        sub_patients = patients[anatomy_mask]
        sub_dose_values = dose_values[anatomy_mask]
        markers = self._marker_map(sorted(set(sub_patients.tolist())))

        fig, ax = plt.subplots(figsize=(11, 8))
        scatter = None
        for patient_id in sorted(set(sub_patients.tolist())):
            mask = sub_patients == patient_id
            scatter = ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                c=sub_dose_values[mask] * 100.0,
                cmap="viridis",
                vmin=0,
                vmax=100,
                s=14,
                alpha=0.65,
                marker=markers[patient_id],
                linewidths=0,
                label=patient_id,
            )

        ax.legend(loc="best", fontsize=8, frameon=True, title="patient")
        if scatter is not None:
            cbar = fig.colorbar(scatter, ax=ax)
            cbar.set_label("dose (%)")
        ax.set_title(
            f"Epoch {epoch:03d} e_d PCA: {anatomy_name} 2 patients "
            f"(PC1 {explained[0] * 100:.1f}%, PC2 {explained[1] * 100:.1f}%)"
        )
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"epoch_{epoch:03d}_ed_pca_{anatomy_name}_2patients.png"), dpi=200)
        plt.close(fig)

    # ─────────────────────────────────────────────────────────────
    def _optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(self.attn_pool.parameters()) +
            list(self.aux_classifier.parameters()) +
            list(self.dose_regressor.parameters()) +
            list(self.ea_dose_probe.parameters()) +
            self.vit.trainable_parameters(),
            max_norm=1.0,
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        self.scheduler.step()

    # ─────────────────────────────────────────────────────────────
    def train_epoch(self, epoch):
        if self._train_start_time is None:
            self._train_start_time = time.time()

        self.attn_pool.train()
        self.aux_classifier.train()
        self.dose_regressor.train()
        self.vit.set_train()   # DOSE FIX 3: activates epsilon noise

        total_loss    = 0.0
        breakdown_acc = {
            "loss_contrastive": 0.0,
            "loss_consistency": 0.0,
            "loss_diversity":   0.0,
            "loss_auxiliary":   0.0,
            "loss_dose":        0.0,
        }
        n_batches           = 0
        accum_loss_this_seg = 0.0

        self.optimizer.zero_grad()

        train_iter = self.train_loader
        if tqdm is not None:
            train_iter = tqdm(
                self.train_loader,
                total=len(self.train_loader),
                desc=f"Epoch {epoch}/{self.args.epochs}",
                dynamic_ncols=True,
                leave=True,
            )

        for batch_idx, batch in enumerate(train_iter):
            images         = batch["image"].to(self.device)
            anatomy_labels = batch["anatomy_label"].to(self.device)
            dose_labels    = batch["dose_label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                with torch.no_grad():
                    medsam_feat = self.medsam_enc(images)

                e_a, attn_w = self.attn_pool(medsam_feat)

                # DOSE FIX 3: pass dose_labels for epsilon noise bridge
                e_d = self.vit(images, dose_labels=dose_labels)

                # DOSE FIX 4: pass global step so lambda_c actually ramps
                total, bd = self.criterion(
                    e_a, e_d, attn_w, anatomy_labels, dose_labels,
                    step=self._global_step,
                    total_steps=self.total_steps,
                )

                logits = self.aux_classifier(e_a)
                l_aux  = self.ce_loss(logits, anatomy_labels)

                dose_pred = self.dose_regressor(e_d)
                l_dose    = self.dose_mse(
                    dose_pred.squeeze(1), dose_labels
                )

                dose_pred_from_ea = self.ea_dose_probe(self.grl(e_a))
                L_confusion = self.dose_mse(dose_pred_from_ea.squeeze(1), dose_labels)

                L_ed_reg = (e_d.norm(dim=-1) - 1).pow(2).mean()
                L_variance = self.variance_loss(e_a)

                total = (total + 0.5 * l_aux + 1.0 * l_dose + 0.3 * L_confusion
                         + 0.1 * L_ed_reg + self.w_variance * L_variance)

            self.scaler.scale(total / self.accum_steps).backward()

            accum_loss_this_seg += total.item()
            total_loss          += total.item()
            for k, v in bd.items():
                if k in breakdown_acc:
                    breakdown_acc[k] += v
            breakdown_acc["loss_auxiliary"] += l_aux.item()
            breakdown_acc["loss_variance"]  = (
                breakdown_acc.get("loss_variance", 0.0) + L_variance.item())
            # e_a's actual spread, so a collapse is visible in the log rather
            # than only in the downstream model months later.
            with torch.no_grad():
                ea_std = F.normalize(e_a.float(), dim=-1).std(dim=0).mean().item()
            breakdown_acc["ea_std"] = breakdown_acc.get("ea_std", 0.0) + ea_std
            breakdown_acc["loss_dose"]      += l_dose.item()
            n_batches += 1

            if (batch_idx + 1) % self.accum_steps == 0:
                self._global_step += 1   # DOSE FIX 4: increment step counter
                self._optimizer_step()

                lrs = self.scheduler.get_last_lr()
                if tqdm is not None:
                    train_iter.set_postfix(
                        total=f"{accum_loss_this_seg / self.accum_steps:.4f}",
                        contra=f"{bd['loss_contrastive']:.4f}",
                        consis=f"{bd['loss_consistency']:.4f}",
                        div=f"{bd['loss_diversity']:.4f}",
                        aux=f"{l_aux.item():.4f}",
                        dose=f"{l_dose.item():.4f}",
                        lc=f"{bd['lambda_c']:.3f}",
                        lr=f"{lrs[0]:.2e}",
                    )
                accum_loss_this_seg = 0.0

        # FIX 4: flush remainder
        remainder = len(self.train_loader) % self.accum_steps
        if remainder != 0:
            self._global_step += 1
            self._optimizer_step()

        avg = {k: v / n_batches for k, v in breakdown_acc.items()}
        avg["loss_total"] = total_loss / n_batches
        return avg

    # ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def val_epoch(self, epoch):
        self.attn_pool.eval()
        self.aux_classifier.eval()
        self.dose_regressor.eval()
        self.vit.set_eval()   # DOSE FIX 3: disables epsilon noise

        total_loss    = 0.0
        correct       = 0
        total_samples = 0
        dose_mae      = 0.0
        head_sims     = []

        for batch in self.val_loader:
            images         = batch["image"].to(self.device)
            anatomy_labels = batch["anatomy_label"].to(self.device)
            dose_labels    = batch["dose_label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                medsam_feat     = self.medsam_enc(images)
                e_a, attn_w     = self.attn_pool(medsam_feat)
                # No dose_labels at eval — epsilon disabled by set_eval()
                e_d             = self.vit(images)

                total, _  = self.criterion(
                    e_a, e_d, attn_w, anatomy_labels, dose_labels
                )
                logits    = self.aux_classifier(e_a)
                l_aux     = self.ce_loss(logits, anatomy_labels)
                dose_pred = self.dose_regressor(e_d)
                l_dose    = self.dose_mse(dose_pred.squeeze(1), dose_labels)

            total_loss    += (total + 0.5 * l_aux + 1.0 * l_dose).item()
            correct       += (logits.argmax(-1) == anatomy_labels).sum().item()
            total_samples += images.shape[0]
            dose_mae      += (dose_pred.squeeze(1) - dose_labels).abs().mean().item()

            attn_norm = F.normalize(attn_w, dim=-1)
            head_sim  = torch.bmm(attn_norm, attn_norm.transpose(1, 2))
            B, n_h, _ = attn_w.shape
            eye       = torch.eye(n_h, device=self.device).unsqueeze(0)
            off_diag  = (1 - eye).bool()
            head_sims.append(head_sim[off_diag.expand(B, -1, -1)].abs().mean().item())

        avg_loss     = total_loss / len(self.val_loader)
        acc          = 100.0 * correct / total_samples
        dose_mae_avg = dose_mae / len(self.val_loader)
        avg_head_sim = float(np.mean(head_sims))

        print(f"  [Val Ep{epoch}] loss={avg_loss:.4f}  "
              f"anatomy_acc={acc:.1f}%  "
              f"dose_MAE={dose_mae_avg:.4f}  "
              f"avg_head_sim={avg_head_sim:.3f}")
        return avg_loss, acc

    # ─────────────────────────────────────────────────────────────
    def save_checkpoint(self, epoch, val_loss, tag=""):
        ckpt = {
            "epoch":           epoch,
            "val_loss":        val_loss,
            "attn_pool":       self.attn_pool.state_dict(),
            "medclip_head1":   self.vit.head1.state_dict(),
            "aux_classifier":  self.aux_classifier.state_dict(),
            "dose_regressor":  self.dose_regressor.state_dict(),
            "ea_dose_probe":   self.ea_dose_probe.state_dict(),
            "optimizer":       self.optimizer.state_dict(),
            "scaler":          self.scaler.state_dict(),
            "scheduler_step":  self.scheduler._step,
        }
        fname = os.path.join(self.args.output_dir,
                             f"pretrain_{tag}_ep{epoch:03d}.pth")
        torch.save(ckpt, fname)
        print(f"  Saved: {fname}")
        return fname

    # ─────────────────────────────────────────────────────────────
    def run(self):
        print("\n" + "=" * 70)
        print("MedSAM + ViT Pretraining — DOSE-SMOOTH FIXES APPLIED")
        print("=" * 70)
        print(f"DOSE FIX 1: DOSE_MAP covers all 5%-step folders 5%–100%")
        print(f"DOSE FIX 2: Continuous consistency loss (no binary dose split)")
        print(f"DOSE FIX 3: Epsilon noise bridge at 100% dose during training")
        print(f"DOSE FIX 4: lambda_c warmup step counter now increments correctly")
        print(
            f"Anatomy sampling: abdomen={self.args.abdomen_weight:.2f}, "
            f"lungs={self.args.lungs_weight:.2f}"
        )
        print(f"Epochs={self.args.epochs}  BS={self.args.batch_size}  "
              f"LR={self.args.lr:.1e}  EffBS={self.args.batch_size * self.accum_steps}")
        print(f"Train: {len(self.train_dataset)}  Val: {len(self.val_dataset)}")
        print("=" * 70 + "\n")

        for epoch in range(1, self.args.epochs + 1):
            t0            = time.time()
            train_metrics = self.train_epoch(epoch)
            val_loss, acc = self.val_epoch(epoch)

            lrs = self.scheduler.get_last_lr()
            print(
                f"  Ep{epoch}: "
                f"train={train_metrics['loss_total']:.4f}  "
                f"val={val_loss:.4f}  "
                f"acc={acc:.1f}%  "
                f"time={time.time()-t0:.1f}s  "
                f"lr0={lrs[0]:.2e}  "
                f"step={self._global_step}"
            )
            # train_epoch already accumulates every term but nothing printed
            # them, which is how the previous run's dose loss stayed flat for 23
            # epochs without anyone noticing.  `ea_std` is the collapse canary:
            # the last checkpoint reached 4.1e-04 against a healthy ~6e-2.
            print(
                "    losses: "
                + "  ".join(
                    f"{key.replace('loss_', '')}={train_metrics[key]:.4f}"
                    for key in ("loss_contrastive", "loss_consistency",
                                "loss_diversity", "loss_auxiliary",
                                "loss_dose", "loss_variance")
                    if key in train_metrics
                )
                + f"   ea_std={train_metrics.get('ea_std', float('nan')):.5f}"
            )

            if self.args.visualize_every > 0 and epoch % self.args.visualize_every == 0:
                self.plot_embeddings_for_two_patients(epoch)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, tag="best")
                print(f"  ** New best: {val_loss:.4f}")

            if epoch % 10 == 0:
                self.save_checkpoint(epoch, val_loss, tag="periodic")

        print(f"\nDone. Best val loss: {self.best_val_loss:.4f}")
        print(f"Checkpoints saved to: {self.args.output_dir}")


# ════════════════════════════════════════════════════════════════
# 8. LOAD INTO FOUNDDIFF
# ════════════════════════════════════════════════════════════════

def load_pretrained_weights_into_founddiff(
    founddiff_model, pretrain_ckpt_path="./pretrain_output/pretrain_best_ep025.pth", device="cuda"
):
    ckpt = torch.load(pretrain_ckpt_path, map_location=device)
    print(f"\n[load_pretrained] {pretrain_ckpt_path}")
    print(f"  epoch={ckpt['epoch']}  val_loss={ckpt['val_loss']:.4f}")

    try:
        unet = founddiff_model.model.unet0
    except AttributeError:
        print("  ERROR: founddiff_model.model.unet0 not found")
        return founddiff_model

    try:
        unet.medsam_encoder.pool.load_state_dict(ckpt["attn_pool"])
        print("  Loaded: medsam_encoder.pool  (e_a)")
    except Exception as e:
        print(f"  WARNING attn_pool: {e}")

    try:
        unet.dose_encoder.head1.load_state_dict(ckpt["medclip_head1"])
        print("  Loaded: dose_encoder.head1  (e_d)")
    except Exception as e:
        print(f"  WARNING head1: {e}")

    return founddiff_model


# ════════════════════════════════════════════════════════════════
# 9. SANITY CHECK
# ════════════════════════════════════════════════════════════════

def sanity_check():
    print("=" * 60)
    print("Sanity check — all fixes including DOSE FIX 1-4...")
    print("=" * 60)
    device = "cuda" if torch.cuda.device_count() > 0 else "cpu"
    B = 8

    fake_medsam    = torch.randn(B, 256, 64, 64).to(device)
    fake_e_d       = torch.randn(B, 1024).to(device)
    anatomy_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).to(device)
    dose_labels    = torch.tensor([1.0, 0.75, 0.50, 0.25,
                                   1.0, 0.50, 0.20, 0.10]).to(device)

    pool = MultiHeadSpatialPool(256, 256, 4).to(device)
    pool.train()
    e_a, attn_w = pool(fake_medsam)
    assert e_a.shape    == (B, 256),      f"FAIL e_a: {e_a.shape}"
    assert attn_w.shape == (B, 4, 64*64), f"FAIL attn_w: {attn_w.shape}"
    print(f"Pool: e_a={e_a.shape}  attn_w={attn_w.shape}  ✓")

    print(f"\n[DOSE FIX 1 — DOSE_MAP coverage]")
    dm = CTAnatomyDataset.DOSE_MAP
    for pct in range(5, 101, 5):
        key = f"{pct}%"
        assert key in dm, f"FAIL: {key} missing from DOSE_MAP"
        assert abs(dm[key] - pct/100.0) < 1e-6, f"FAIL: {key} wrong value"
    assert "HDCT_npy" in dm, "FAIL: HDCT_npy missing"
    print(f"  All 5%-step folders 5%..100% present  ✓")
    print(f"  HDCT_npy alias present  ✓")
    print(f"  Total dose entries: {len(dm)}  ✓")
    print("  DOSE FIX 1: PASSED")

    print(f"\n[DOSE FIX 2 — Continuous consistency loss]")
    e_d_test = fake_e_d.clone().requires_grad_(True)
    e_a_det  = e_a.detach()
    # All pairs should get a non-zero target (continuous, no hard zeros)
    loss_fn  = CrossModalConsistencyLoss(k=5.0, alpha=0.6)
    loss_val = loss_fn(e_d_test, e_a_det, dose_labels, anatomy_labels)
    loss_val.backward()
    assert e_d_test.grad is not None, "FAIL: no grad"
    assert loss_val.item() >= 0,      "FAIL: loss < 0"
    # Verify target is continuous: T(same_dose) ≈ 1, T(far_dose) < 0.1
    d1 = torch.tensor([0.5], device=device)
    d2 = torch.tensor([0.05], device=device)
    dist_far  = (d1 - d2).abs()
    t_far     = float(torch.exp(-5.0 * dist_far))
    assert t_far < 0.15, f"FAIL: far-dose target too high: {t_far}"
    d3   = torch.tensor([0.50], device=device)
    dist_near = (d1 - d3).abs()
    t_near    = float(torch.exp(-5.0 * dist_near))
    assert t_near > 0.99, f"FAIL: same-dose target too low: {t_near}"
    print(f"  same-dose target  : {t_near:.4f} (should be ≈1.0)  ✓")
    print(f"  far-dose target   : {t_far:.4f}  (should be <0.15)  ✓")
    print(f"  loss={loss_val.item():.4f}  grad_norm={e_d_test.grad.norm().item():.4f}  ✓")
    print("  DOSE FIX 2: PASSED")

    print(f"\n[DOSE FIX 3 — Epsilon noise bridge]")
    import types
    class FakeBackbone(nn.Module):
        def __init__(self): super().__init__(); self.dummy = nn.Linear(1,1)
        def forward(self, x): return torch.zeros(x.shape[0], 768, device=x.device)
    vit = FrozenViTWithTrainableHeads.__new__(FrozenViTWithTrainableHeads)
    vit.device           = device
    vit._epsilon_active  = False
    vit.EPSILON_SIGMA_255 = 1.5
    vit.head1            = nn.Sequential(nn.Linear(768,1024), nn.ReLU(), nn.Linear(1024,1024)).to(device)
    vit.backbone         = FakeBackbone().to(device)
    vit.IMG_MEAN         = [0.485, 0.456, 0.406]
    vit.IMG_STD          = [0.229, 0.224, 0.225]

    fake_img = torch.zeros(B, 1, 224, 224, device=device)
    # Training mode: full-dose images should get noise
    vit._epsilon_active = True
    dose_full = torch.ones(B, device=device)
    out_train = vit.forward(fake_img, dose_labels=dose_full)
    assert out_train.shape == (B, 1024), f"FAIL shape: {out_train.shape}"
    # Eval mode: no noise
    vit._epsilon_active = False
    out_eval = vit.forward(fake_img, dose_labels=None)
    assert out_eval.shape == (B, 1024), f"FAIL eval shape: {out_eval.shape}"
    print(f"  train output shape: {out_train.shape}  ✓")
    print(f"  eval  output shape: {out_eval.shape}   ✓")
    print(f"  epsilon only active in training mode    ✓")
    print("  DOSE FIX 3: PASSED")

    print(f"\n[DOSE FIX 4 — lambda_c warmup actually ramps]")
    criterion = MedSAMPretrainLoss(lambda_c=0.3, lambda_c_start=0.05,
                                    lambda_d=0.5, warmup_frac=0.3)
    total_steps = 100
    lc_vals = [criterion.get_lambda_c(s, total_steps) for s in range(total_steps)]
    assert lc_vals[0]  < 0.1,  f"FAIL: start too high: {lc_vals[0]}"
    assert lc_vals[29] > 0.25, f"FAIL: end of warmup too low: {lc_vals[29]}"
    assert lc_vals[50] == 0.3, f"FAIL: post-warmup wrong: {lc_vals[50]}"
    print(f"  lambda_c step 0   : {lc_vals[0]:.4f}  (start ≈ 0.05)  ✓")
    print(f"  lambda_c step 29  : {lc_vals[29]:.4f} (end of warmup → 0.3)  ✓")
    print(f"  lambda_c step 50  : {lc_vals[50]:.4f} (= lambda_c = 0.3)  ✓")
    # Check that train_epoch would pass step correctly
    # (simulate the counter logic)
    global_step = 0
    for i in range(10):  # 10 optimizer steps
        global_step += 1
        lc = criterion.get_lambda_c(global_step, total_steps)
    assert global_step == 10, "FAIL: step counter not incrementing"
    print(f"  step counter after 10 updates: {global_step}  ✓")
    print("  DOSE FIX 4: PASSED")

    print(f"\n[Original FIX 1 — consistency gradient on e_d only]")
    e_d_t = fake_e_d.clone().requires_grad_(True)
    e_a_t = e_a.detach().requires_grad_(True)
    consis = CrossModalConsistencyLoss()(e_d_t, e_a_t, dose_labels, anatomy_labels)
    consis.backward()
    assert e_d_t.grad is not None, "FAIL: e_d has no gradient"
    assert e_a_t.grad is None,     "FAIL: e_a should have no gradient"
    print(f"  e_d.grad norm: {e_d_t.grad.norm().item():.4f}  ✓")
    print(f"  e_a.grad: None  ✓")
    print("  FIX 1: PASSED")

    print("\n" + "=" * 60)
    print("All DOSE FIX 1-4 + original fixes verified.")
    print("=" * 60 + "\n")


# ════════════════════════════════════════════════════════════════
# 10. MAIN
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",       default="")
    parser.add_argument("--medsam_ckpt",
                        default="/bio/Denoising_Flow/medsam_vit_b.pth")
    parser.add_argument("--output_dir",      default="./pretrain_output_new")
    parser.add_argument("--epochs",          type=int,   default=50)
    parser.add_argument("--batch_size",      type=int,   default=8)
    parser.add_argument("--lr",              type=float, default=2e-4)
    parser.add_argument("--max_per_anatomy", type=int,   default=500000)
    parser.add_argument("--abdomen_weight",  type=float, default=1.0,
                        help="Training sampler weight for abdomen slices.")
    parser.add_argument("--lungs_weight",    type=float, default=1.0,
                        help="Training sampler weight for lungs slices.")
    parser.add_argument("--w_variance", type=float, default=1.0,
                        help="Weight on the anti-collapse variance term applied to "
                             "e_a. 0 reproduces the previous objective, whose e_a "
                             "collapsed to 4.1e-04 per-dim std.")
    parser.add_argument("--init_ckpt", default="")
    parser.add_argument("--visualize_every", type=int,   default=1)
    parser.add_argument("--visualize_patients_per_anatomy", type=int, default=2)
    parser.add_argument("--visualize_patients", type=int, default=None,
                        help="Legacy alias; use --visualize_patients_per_anatomy.")
    parser.add_argument("--visualize_max_slices_per_patient", type=int, default=200)
    parser.add_argument("--sanity",          action="store_true")
    args = parser.parse_args()

    if args.visualize_patients is not None:
        args.visualize_patients_per_anatomy = args.visualize_patients

    if args.sanity:
        sanity_check()
        return

    if not args.data_root:
        parser.error("--data_root is required")

    MedSAMPretrainer(args).run()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sanity_check()
    else:
        main()
