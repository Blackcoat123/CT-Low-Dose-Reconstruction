"""
=============================================================
pretrain_less.py  —  Phase 1 pretraining  (REDUCED LOSSES)
=============================================================

Reduces 7 losses → 4 by removing the three that are redundant or harmful:
  REMOVED:
    L_contrastive  — SupCon at τ=0.07 produces loss ~4.5, swamping all
                     other losses and preventing anatomy learning.
                     For 2-class, CrossEntropy is sufficient.
    L_consistency  — O(B²) pairwise dose-distance matrix, replaced by
                     direct Huber regression (L_dose).
    L_ed_reg       — soft unit-norm penalty, replaced by explicit
                     F.normalize(e_d, dim=-1).

  KEPT (4 losses):
    L_auxiliary     — CrossEntropy anatomy classification (primary e_a signal)
    L_dose          — SmoothL1 dose regression on e_d
    L_confusion     — GRL adversarial probe (dose-invariance of e_a)
    L_diversity     — attention head diversity regulariser

WHAT IS TRAINED:
  - MultiHeadSpatialPool  (out_dim=256, n_heads=4)   ~264K params
  - Auxiliary anatomy classifier (2-way)              ~33K  params
  - Dose regression head (1024→256→1)                ~263K params
  - ViT head1  (768→1024→1024)                       ~1.6M params
  - e_a dose probe (adversarial, via GRL)             ~33K  params

FROZEN:
  - ViT-B/16 backbone (timm)    ~86M  params
  - MedSAM ViT-B image_encoder  ~91M  params

EMBEDDINGS:
  e_a : (B, 256)  — anatomy, from MedSAM → MultiHeadSpatialPool
  e_d : (B, 1024) — dose,    from ViT → head1, unit-normalised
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

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


# ════════════════════════════════════════════════════════════════
# 1. MULTI-HEAD SPATIAL ATTENTION POOL
# ════════════════════════════════════════════════════════════════

class MultiHeadSpatialPool(nn.Module):
    """(B, 256, H, W) → e_a (B, 256)  via 4-head attention pooling."""

    def __init__(self, in_channels=256, out_dim=256, n_heads=4):
        super().__init__()
        self.n_heads     = n_heads
        self.in_channels = in_channels
        self.out_dim     = out_dim
        self.attn_heads  = nn.Conv2d(in_channels, n_heads, kernel_size=1, bias=True)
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
        raw_attn     = self.attn_heads(x)
        attn_flat    = raw_attn.flatten(2)
        attn_weights = F.softmax(attn_flat, dim=-1)
        x_flat       = x.flatten(2)
        pooled_heads = torch.bmm(attn_weights, x_flat.permute(0, 2, 1))
        pooled = pooled_heads.flatten(1)
        e_a    = self.proj(pooled)
        return e_a, attn_weights


# ════════════════════════════════════════════════════════════════
# 2. LOSS FUNCTIONS
# ════════════════════════════════════════════════════════════════

class AnatomyContrastiveLoss(nn.Module):
    """Supervised contrastive loss on e_a.  Shapes embedding geometry."""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, e_a, anatomy_labels):
        B      = e_a.shape[0]
        device = e_a.device
        e_norm = F.normalize(e_a, dim=-1)
        sim    = torch.matmul(e_norm, e_norm.T) / self.temperature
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


class AttentionDiversityLoss(nn.Module):
    """Penalises cosine similarity between the 4 spatial attention heads."""

    def forward(self, attn_weights):
        B, n_heads, HW = attn_weights.shape
        device    = attn_weights.device
        attn_norm = F.normalize(attn_weights, dim=-1)
        head_sim  = torch.bmm(attn_norm, attn_norm.transpose(1, 2))
        eye       = torch.eye(n_heads, device=device).unsqueeze(0)
        off_diag  = (1 - eye).bool()
        sim       = head_sim[off_diag.expand(B, -1, -1)].abs()
        return F.relu(sim - 0.1).mean()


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
    """MedSAM ViT-B image_encoder, 100 % frozen.  (B,1,H,W) → (B,256,64,64)."""

    PIXEL_MEAN = [123.675, 116.280, 103.530]
    PIXEL_STD  = [ 58.395,  57.120,  57.375]

    def __init__(self, checkpoint_path, device="cuda"):
        super().__init__()
        from segment_anything import sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=None)
        if checkpoint_path:
            state_dict = torch.load(checkpoint_path, map_location=device)
            sam.load_state_dict(state_dict)
        sam.to(device)
        sam.eval()
        self.encoder = sam.image_encoder
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.device = device

    def preprocess(self, x):
        x3 = x.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(1024, 1024), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.PIXEL_MEAN, device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        std  = torch.tensor(self.PIXEL_STD,  device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        return (x3 * 255.0 - mean) / std

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(self.preprocess(x))


# ════════════════════════════════════════════════════════════════
# 4. FROZEN ViT + TRAINABLE HEAD1 (+ epsilon noise bridge)
# ════════════════════════════════════════════════════════════════

class FrozenViTWithTrainableHeads(nn.Module):
    """timm ViT-B/16 backbone (frozen) + head1 (trained)."""

    IMG_MEAN = [0.485, 0.456, 0.406]
    IMG_STD  = [0.229, 0.224, 0.225]
    HF_MODEL_ID = "timm/vit_base_patch16_224.augreg2_in21k_ft_in1k"
    EPSILON_SIGMA_255 = 1.5

    def __init__(self, device="cuda"):
        super().__init__()
        self.device = device
        self._epsilon_active = False

        import timm
        self.backbone = None
        local_load_error = None

        local_weights = self._find_local_hf_safetensors()
        if local_weights is not None:
            try:
                from safetensors.torch import load_file as load_safetensors_file
                self.backbone = timm.create_model(
                    'vit_base_patch16_224', pretrained=False, num_classes=0,
                ).to(device)
                sd = load_safetensors_file(local_weights, device="cpu")
                sd.pop("head.weight", None); sd.pop("head.bias", None)
                self.backbone.load_state_dict(sd, strict=True)
                print(f"    loaded local timm weights: {local_weights}")
            except Exception as exc:
                local_load_error = exc
                self.backbone = None

        if self.backbone is None:
            try:
                self.backbone = timm.create_model(
                    'vit_base_patch16_224', pretrained=True, num_classes=0,
                ).to(device)
            except Exception as exc:
                if local_load_error is not None:
                    raise RuntimeError(
                        f"Local load failed: {local_load_error}"
                    ) from exc
                raise exc

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.head1 = nn.Sequential(
            nn.Linear(768, 1024), nn.GELU(), nn.Linear(1024, 1024),
        ).to(device)
        self._init_head(self.head1)

    def _find_local_hf_safetensors(self):
        cache_root = os.path.expanduser("~/.cache/huggingface/hub")
        if not os.path.isdir(cache_root):
            return None
        folder = "models--" + self.HF_MODEL_ID.replace("/", "--")
        snaps  = os.path.join(cache_root, folder, "snapshots")
        if not os.path.isdir(snaps):
            return None
        for snap in os.listdir(snaps):
            c = os.path.join(snaps, snap, "model.safetensors")
            if os.path.isfile(c):
                return c
        return None

    def _init_head(self, head):
        for m in head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def set_train(self):
        self._epsilon_active = True

    def set_eval(self):
        self._epsilon_active = False

    def preprocess(self, x, dose_labels=None):
        if self._epsilon_active and dose_labels is not None:
            mask = (dose_labels >= 0.98).view(-1, 1, 1, 1)
            if mask.any():
                noise = torch.randn_like(x) * (self.EPSILON_SIGMA_255 / 255.0)
                x = torch.where(mask, (x + noise).clamp(0.0, 1.0), x)
        x3 = x.repeat(1, 3, 1, 1)
        x3 = F.interpolate(x3, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor(self.IMG_MEAN, device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        std  = torch.tensor(self.IMG_STD,  device=x.device, dtype=x3.dtype).view(1, 3, 1, 1)
        return (x3 - mean) / std

    def forward(self, x, dose_labels=None):
        x_pre = self.preprocess(x, dose_labels=dose_labels)
        with torch.no_grad():
            feat = self.backbone(x_pre)
        return self.head1(feat)

    def trainable_parameters(self):
        return list(self.head1.parameters())


# ════════════════════════════════════════════════════════════════
# 5. DATASET
# ════════════════════════════════════════════════════════════════

class CTAnatomyDataset(Dataset):
    """
    Mayo 2020 CT dataset.  Supports two directory layouts:
      root/anatomy/patient/dose/*.npy   (simulated data)
      root/split/anatomy/dose/*.npy     (split data)
    Train / val split is done internally via val_fraction.
    """

    ANATOMY_MAP = {"abdomen": 0, "lungs": 1}
    DOSE_MAP    = {f"{pct}%": pct / 100.0 for pct in range(5, 101, 5)}
    DOSE_MAP["HDCT_npy"] = 1.00
    WL, WW = 40.0, 400.0

    def __init__(self, data_root, split="train", img_size=512,
                 max_per_anatomy=50000, val_fraction=0.1,
                 balance_anatomy=True):
        super().__init__()
        self.data_root = data_root
        self.split     = split
        self.img_size  = img_size

        per_anatomy = {label: [] for label in self.ANATOMY_MAP.values()}
        self._scan(data_root, per_anatomy)

        # Balance
        counts = {l: len(s) for l, s in per_anatomy.items()}
        if balance_anatomy and min(counts.values()) > 0:
            cap = min(min(counts.values()), max_per_anatomy)
            for label in per_anatomy:
                random.seed(42)
                random.shuffle(per_anatomy[label])
                per_anatomy[label] = per_anatomy[label][:cap]
        else:
            for label in per_anatomy:
                random.seed(42)
                random.shuffle(per_anatomy[label])
                per_anatomy[label] = per_anatomy[label][:max_per_anatomy]

        # Split train / val
        train_samples, val_samples = [], []
        for anat_label, samples in per_anatomy.items():
            if not samples:
                continue
            n_val = max(1, int(len(samples) * val_fraction))
            val_samples   += samples[-n_val:]
            train_samples += samples[:-n_val]

        self.samples = train_samples if split == "train" else val_samples
        print(f"[{split}] {len(self.samples)} slices")

    def _scan(self, root, per_anatomy):
        n = 0
        for anat_name, anat_label in self.ANATOMY_MAP.items():
            # Try root/split/anat first, then root/anat
            anat_dir = os.path.join(root, self.split, anat_name)
            if not os.path.isdir(anat_dir):
                anat_dir = os.path.join(root, anat_name)
            if not os.path.isdir(anat_dir):
                continue
            for item in sorted(os.listdir(anat_dir)):
                item_path = os.path.join(anat_dir, item)
                if not os.path.isdir(item_path):
                    continue
                if item in self.DOSE_MAP:
                    # Direct dose folder: anat/dose/*.npy
                    dose = self.DOSE_MAP[item]
                    for f in sorted(os.listdir(item_path)):
                        if f.endswith(".npy"):
                            per_anatomy[anat_label].append(
                                (os.path.join(item_path, f), anat_label, dose))
                            n += 1
                else:
                    # Patient subfolder: anat/patient/dose/*.npy
                    for dose_folder in sorted(os.listdir(item_path)):
                        dose_dir = os.path.join(item_path, dose_folder)
                        if not os.path.isdir(dose_dir):
                            continue
                        dose = self.DOSE_MAP.get(dose_folder)
                        if dose is None:
                            continue
                        for f in sorted(os.listdir(dose_dir)):
                            if f.endswith(".npy"):
                                per_anatomy[anat_label].append(
                                    (os.path.join(dose_dir, f), anat_label, dose))
                                n += 1
        print(f"  Total .npy files found: {n}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, anat_label, dose_label = self.samples[idx]
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[arr.shape[0] // 2]
        lo = self.WL - self.WW / 2.0
        hi = self.WL + self.WW / 2.0
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False).squeeze(0)
        return {
            "image":         t,
            "anatomy_label": torch.tensor(anat_label,  dtype=torch.long),
            "dose_label":    torch.tensor(dose_label,  dtype=torch.float32),
        }


# ════════════════════════════════════════════════════════════════
# 6. WARMUP COSINE SCHEDULER
# ════════════════════════════════════════════════════════════════

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.optimizer    = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        self.base_lrs     = [g["lr"] for g in optimizer.param_groups]
        self._step        = 0

    def step(self):
        self._step += 1
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if self._step <= self.warmup_steps:
                lr = base_lr * (self._step / max(1, self.warmup_steps))
            else:
                p = (self._step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * p))
            group["lr"] = lr

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self):
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps":  self.total_steps,
            "min_lr":       self.min_lr,
            "base_lrs":     self.base_lrs,
            "_step":        self._step,
        }

    def load_state_dict(self, state_dict):
        self.warmup_steps = state_dict["warmup_steps"]
        self.total_steps  = state_dict["total_steps"]
        self.min_lr       = state_dict["min_lr"]
        self.base_lrs     = state_dict["base_lrs"]
        self._step        = state_dict["_step"]


# ════════════════════════════════════════════════════════════════
# 7. PRETRAINING PIPELINE
# ════════════════════════════════════════════════════════════════

class MedSAMPretrainer:
    """
    Phase 1 pretrainer.
    4 losses:  L_auxiliary + L_dose + L_confusion + L_diversity
    """

    # ── loss weights ───────────────────────────────────────────
    W_AUXILIARY   = 1.0     # primary anatomy signal (was 0.5, now primary)
    W_DOSE        = 1.0
    W_CONFUSION   = 0.05    # GRL dose-invariance (reduced to avoid fighting L_aux)
    W_DIVERSITY   = 0.1

    def __init__(self, args):
        self.args        = args
        self.device      = "cuda" if torch.cuda.device_count() > 0 else "cpu"
        self.use_cuda    = (self.device == "cuda")
        self.accum_steps = 2

        # ── CPU safety: auto-reduce batch size ─────────────────
        if not self.use_cuda and args.batch_size > 4:
            print(f"\n⚠  Running on CPU — reducing batch_size {args.batch_size} → 4")
            print("   (MedSAM runs a ViT through 1024×1024; GPU is strongly recommended)")
            args.batch_size = 4

        print(f"Device: {self.device}")
        print(f"Effective batch size: {args.batch_size * self.accum_steps}")

        # ── frozen encoders ────────────────────────────────────
        print("\nLoading MedSAM (FROZEN)...")
        self.medsam_enc = FrozenMedSAMEncoder(args.medsam_ckpt, self.device)

        print("\nLoading ViT backbone (FROZEN, head1)...")
        self.vit = FrozenViTWithTrainableHeads(self.device)

        # ── trainable components ───────────────────────────────
        print("\nBuilding trainable heads...")
        self.attn_pool = MultiHeadSpatialPool(256, 256, 4).to(self.device)

        n_classes = len(CTAnatomyDataset.ANATOMY_MAP)
        self.aux_classifier = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, n_classes),
        ).to(self.device)

        self.dose_regressor = nn.Sequential(
            nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 1), nn.Sigmoid(),
        ).to(self.device)

        self.ea_dose_probe = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 1), nn.Sigmoid(),
        ).to(self.device)

        self.grl = GradientReversal(lambd=1.0).to(self.device)

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs for DataParallel!")
            self.medsam_enc = nn.DataParallel(self.medsam_enc)
            self.vit = nn.DataParallel(self.vit)
            self.attn_pool = nn.DataParallel(self.attn_pool)
            self.aux_classifier = nn.DataParallel(self.aux_classifier)
            self.dose_regressor = nn.DataParallel(self.dose_regressor)
            self.ea_dose_probe = nn.DataParallel(self.ea_dose_probe)
            self.grl = nn.DataParallel(self.grl)

        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        # ── loss functions ─────────────────────────────────────
        self.ce_loss          = nn.CrossEntropyLoss()
        self.dose_huber       = nn.SmoothL1Loss(beta=0.05)
        self.dose_mse         = nn.MSELoss()
        self.diversity_loss   = AttentionDiversityLoss()

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device == "cuda"))

        if args.init_ckpt:
            self._load_init_ckpt(args.init_ckpt)

        # ── optimizer ──────────────────────────────────────────
        new_params = (
            list(get_model(self.attn_pool).parameters()) +
            list(get_model(self.aux_classifier).parameters()) +
            list(get_model(self.dose_regressor).parameters()) +
            list(get_model(self.ea_dose_probe).parameters())
        )
        head_params = get_model(self.vit).trainable_parameters()

        print(f"\nGroup 0 (pool+aux+dose_reg+probe): "
              f"{sum(p.numel() for p in new_params):,}  @ lr={args.lr:.1e}")
        print(f"Group 1 (vit head1):               "
              f"{sum(p.numel() for p in head_params):,}  @ lr={args.lr*0.1:.1e}")

        self.optimizer = Adam([
            {"params": new_params,  "lr": args.lr},
            {"params": head_params, "lr": args.lr * 0.1},
        ], weight_decay=1e-4)

        # ── datasets ───────────────────────────────────────────
        self.train_dataset = CTAnatomyDataset(
            args.data_root, "train", 512, args.max_per_anatomy,
            balance_anatomy=True,
        )
        self.val_dataset = CTAnatomyDataset(
            args.data_root, "val", 512, args.max_per_anatomy,
            balance_anatomy=True,
        )

        # ── data loaders ───────────────────────────────────────
        train_sampler = None
        train_shuffle = True
        if len(self.train_dataset) > 0 and (
                args.abdomen_weight != 1.0 or args.lungs_weight != 1.0):
            anatomy_weights = {
                CTAnatomyDataset.ANATOMY_MAP["abdomen"]: args.abdomen_weight,
                CTAnatomyDataset.ANATOMY_MAP["lungs"]:   args.lungs_weight,
            }
            w = [float(anatomy_weights.get(s[1], 1.0))
                 for s in self.train_dataset.samples]
            train_sampler = WeightedRandomSampler(w, len(w), replacement=True)
            train_shuffle = False

        n_workers  = (4 * torch.cuda.device_count()) if self.use_cuda else 0
        pin_mem    = self.use_cuda

        self.train_loader = DataLoader(
            self.train_dataset, batch_size=args.batch_size,
            shuffle=train_shuffle, sampler=train_sampler,
            num_workers=n_workers, pin_memory=pin_mem, drop_last=True,
        )
        self.val_loader = DataLoader(
            self.val_dataset, batch_size=args.batch_size,
            shuffle=False, num_workers=n_workers, pin_memory=pin_mem,
        )

        batches = len(self.train_loader)
        self.total_steps = max(1, args.epochs * max(1, batches // self.accum_steps))
        warmup_steps = int(0.05 * self.total_steps)
        self.scheduler = WarmupCosineScheduler(
            self.optimizer, warmup_steps, self.total_steps)

        self.best_val_loss     = float("inf")
        self._global_step      = 0
        self._train_start_time = None
        os.makedirs(args.output_dir, exist_ok=True)

    # ─────────────────────────────────────────────────────────────
    def _optimizer_step(self):
        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        self.scaler.unscale_(self.optimizer)
        params = (
            list(get_model(self.attn_pool).parameters()) +
            list(get_model(self.aux_classifier).parameters()) +
            list(get_model(self.dose_regressor).parameters()) +
            list(get_model(self.ea_dose_probe).parameters()) +
            get_model(self.vit).trainable_parameters()
        )
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad()

    # ─────────────────────────────────────────────────────────────
    def _load_init_ckpt(self, ckpt_path):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"--init_ckpt not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        print(f"\nLoading init weights: {ckpt_path}")
        if "epoch" in ckpt:
            print(f"  source epoch={ckpt['epoch']}  "
                  f"val_loss={ckpt.get('val_loss', float('nan')):.4f}")
        plan = [
            ("attn_pool",      self.attn_pool,      "e_a pool"),
            ("medclip_head1",  self.vit.head1,       "e_d ViT head1"),
            ("aux_classifier", self.aux_classifier,  "aux classifier"),
            ("dose_regressor", self.dose_regressor,  "dose regressor"),
            ("ea_dose_probe",  self.ea_dose_probe,   "e_a dose probe"),
        ]
        for key, module, label in plan:
            if key not in ckpt:
                print(f"  Skip {label}: '{key}' missing")
                continue
            missing, unexpected = module.load_state_dict(ckpt[key], strict=False)
            print(f"  Loaded {label}")
            if missing:    print(f"    missing: {missing}")
        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        print(f"\nLoading weights from {ckpt_path} ...")
        ckpt = torch.load(ckpt_path, map_location=self.device)
        try:
            get_model(self.attn_pool).load_state_dict(ckpt["attn_pool"])
            print("  Loaded: attn_pool  (e_a)")
        except Exception as e:
            print(f"  WARNING attn_pool: {e}")
        try:
            get_model(self.vit).head1.load_state_dict(ckpt["medclip_head1"])
            print("  Loaded: head1  (e_d)")
        except Exception as e:
            print(f"  WARNING head1: {e}")

    # ─────────────────────────────────────────────────────────────
    def train_epoch(self, epoch):
        if self._train_start_time is None:
            self._train_start_time = time.time()

        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        self.attn_pool.train()
        self.aux_classifier.train()
        self.dose_regressor.train()
        self.ea_dose_probe.train()
        get_model(self.vit).set_train()

        total_loss    = 0.0
        bd_acc = {
            "loss_auxiliary":   0.0,
            "loss_dose":        0.0,
            "loss_confusion":   0.0,
            "loss_diversity":   0.0,
        }
        n_batches = 0
        accum_seg = 0.0
        self.optimizer.zero_grad()

        it = self.train_loader
        if tqdm is not None:
            it = tqdm(it, total=len(self.train_loader),
                      desc=f"Epoch {epoch}/{self.args.epochs}",
                      dynamic_ncols=True, leave=True)

        for batch_idx, batch in enumerate(it):
            images         = batch["image"].to(self.device) * 255.0
            anatomy_labels = batch["anatomy_label"].to(self.device)
            dose_labels    = batch["dose_label"].to(self.device)

            with torch.amp.autocast(self.device, enabled=self.use_cuda):
                with torch.no_grad():
                    medsam_feat = self.medsam_enc(images)

                e_a, attn_w = self.attn_pool(medsam_feat)
                e_d = self.vit(images, dose_labels=dose_labels)
                e_d = F.normalize(e_d, dim=-1)

                # ── 4 losses ────────────────────────────────────
                logits = self.aux_classifier(e_a)
                l_aux  = self.ce_loss(logits, anatomy_labels)

                dose_pred = self.dose_regressor(e_d)
                l_dose = self.dose_huber(dose_pred.squeeze(-1), dose_labels)

                dose_from_ea = self.ea_dose_probe(self.grl(e_a))
                l_confuse = self.dose_mse(dose_from_ea.squeeze(-1), dose_labels)

                l_div = self.diversity_loss(attn_w)

                total = (self.W_AUXILIARY * l_aux
                         + self.W_DOSE      * l_dose
                         + self.W_CONFUSION * l_confuse
                         + self.W_DIVERSITY * l_div)

            self.scaler.scale(total / self.accum_steps).backward()

            accum_seg  += total.item()
            total_loss += total.item()
            bd_acc["loss_auxiliary"]   += l_aux.item()
            bd_acc["loss_dose"]        += l_dose.item()
            bd_acc["loss_confusion"]   += l_confuse.item()
            bd_acc["loss_diversity"]   += l_div.item()
            n_batches += 1

            if (batch_idx + 1) % self.accum_steps == 0:
                self._global_step += 1
                self._optimizer_step()
                if tqdm is not None:
                    lrs = self.scheduler.get_last_lr()
                    it.set_postfix(
                        total=f"{accum_seg / self.accum_steps:.4f}",
                        aux=f"{l_aux.item():.4f}",
                        dose=f"{l_dose.item():.4f}",
                        confuse=f"{l_confuse.item():.4f}",
                        lr=f"{lrs[0]:.2e}",
                    )
                accum_seg = 0.0

        # flush remainder
        if len(self.train_loader) % self.accum_steps != 0:
            self._global_step += 1
            self._optimizer_step()

        avg = {k: v / max(n_batches, 1) for k, v in bd_acc.items()}
        avg["loss_total"] = total_loss / max(n_batches, 1)
        return avg

    # ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def val_epoch(self, epoch):
        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        self.attn_pool.eval()
        self.aux_classifier.eval()
        self.dose_regressor.eval()
        get_model(self.vit).set_eval()

        total_loss = 0.0
        correct    = 0
        n_samples  = 0
        dose_mae   = 0.0
        head_sims  = []

        for batch in self.val_loader:
            images         = batch["image"].to(self.device) * 255.0
            anatomy_labels = batch["anatomy_label"].to(self.device)
            dose_labels    = batch["dose_label"].to(self.device)

            with torch.amp.autocast(self.device, enabled=self.use_cuda):
                medsam_feat = self.medsam_enc(images)
                e_a, attn_w = self.attn_pool(medsam_feat)
                e_d         = self.vit(images)
                e_d         = F.normalize(e_d, dim=-1)

                logits    = self.aux_classifier(e_a)
                l_aux     = self.ce_loss(logits, anatomy_labels)
                dose_pred = self.dose_regressor(e_d)
                l_dose    = self.dose_huber(dose_pred.squeeze(-1), dose_labels)

                loss = (self.W_AUXILIARY * l_aux
                        + self.W_DOSE      * l_dose)

            total_loss += loss.item()
            correct    += (logits.argmax(-1) == anatomy_labels).sum().item()
            n_samples  += images.shape[0]
            dose_mae   += (dose_pred.squeeze(-1) - dose_labels).abs().mean().item()

            an = F.normalize(attn_w, dim=-1)
            hs = torch.bmm(an, an.transpose(1, 2))
            B, nh, _ = attn_w.shape
            eye = torch.eye(nh, device=self.device).unsqueeze(0)
            head_sims.append(hs[(1 - eye).bool().expand(B, -1, -1)].abs().mean().item())

        n_val = max(len(self.val_loader), 1)
        avg_loss     = total_loss / n_val
        acc          = 100.0 * correct / max(n_samples, 1)
        dose_mae_avg = dose_mae / n_val
        avg_hs       = float(np.mean(head_sims)) if head_sims else 0.0

        print(f"  [Val Ep{epoch}] loss={avg_loss:.4f}  "
              f"acc={acc:.1f}%  dose_MAE={dose_mae_avg:.4f}  "
              f"head_sim={avg_hs:.3f}")
        return avg_loss, acc

    # ─────────────────────────────────────────────────────────────
    def save_checkpoint(self, epoch, val_loss, tag=""):
        def get_model(m):
            return m.module if isinstance(m, nn.DataParallel) else m

        ckpt = {
            "epoch":          epoch,
            "val_loss":       val_loss,
            "attn_pool":      get_model(self.attn_pool).state_dict(),
            "medclip_head1":  get_model(self.vit).head1.state_dict(),
            "aux_classifier": get_model(self.aux_classifier).state_dict(),
            "dose_regressor": get_model(self.dose_regressor).state_dict(),
            "ea_dose_probe":  get_model(self.ea_dose_probe).state_dict(),
            "grl":            get_model(self.grl).state_dict(),
            "optimizer":      self.optimizer.state_dict(),
            "scheduler":      self.scheduler.state_dict(),
            "scaler":         self.scaler.state_dict(),
        }
        fname = os.path.join(self.args.output_dir,
                             f"pretrain_{tag}_ep{epoch:03d}.pth")
        torch.save(ckpt, fname)
        print(f"  Saved: {fname}")
        return fname

    # ─────────────────────────────────────────────────────────────
    def run(self):
        print("\n" + "=" * 70)
        print("MedSAM + ViT Pretraining — REDUCED LOSSES (4 of 7)")
        print("=" * 70)
        print(f"  L_auxiliary    w={self.W_AUXILIARY}  (e_a classification — primary)")
        print(f"  L_dose         w={self.W_DOSE}  (e_d Huber regression)")
        print(f"  L_confusion    w={self.W_CONFUSION}  (e_a dose-invariance via GRL)")
        print(f"  L_diversity    w={self.W_DIVERSITY}  (attention head diversity)")
        print(f"  REMOVED: L_contrastive (dominated loss), L_consistency, L_ed_reg")
        print(f"\n  Epochs={self.args.epochs}  BS={self.args.batch_size}  "
              f"LR={self.args.lr:.1e}  EffBS={self.args.batch_size * self.accum_steps}")
        print(f"  Train: {len(self.train_dataset)}  Val: {len(self.val_dataset)}")
        print("=" * 70 + "\n")

        for epoch in range(1, self.args.epochs + 1):
            t0 = time.time()
            tm = self.train_epoch(epoch)
            vl, acc = self.val_epoch(epoch)

            lrs = self.scheduler.get_last_lr()
            print(f"  Ep{epoch}: train={tm['loss_total']:.4f}  val={vl:.4f}  "
                  f"acc={acc:.1f}%  time={time.time()-t0:.1f}s  "
                  f"lr0={lrs[0]:.2e}  step={self._global_step}")

            if vl < self.best_val_loss:
                self.best_val_loss = vl
                self.save_checkpoint(epoch, vl, tag="best")
                print(f"  ** New best: {vl:.4f}")

            if epoch % 10 == 0:
                self.save_checkpoint(epoch, vl, tag="periodic")

        print(f"\nDone. Best val loss: {self.best_val_loss:.4f}")
        print(f"Checkpoints in: {self.args.output_dir}")


# ════════════════════════════════════════════════════════════════
# 8. LOAD INTO DOWNSTREAM MODEL
# ════════════════════════════════════════════════════════════════

def load_pretrained_weights_into_founddiff(
    founddiff_model,
    pretrain_ckpt_path="./pretrain_output/pretrain_best_ep025.pth",
    device="cuda",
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
    print("Sanity check — reduced loss framework (4 losses)...")
    print("=" * 60)
    device = "cuda" if torch.cuda.device_count() > 0 else "cpu"
    B = 8

    fake_medsam    = torch.randn(B, 256, 64, 64, device=device)
    fake_e_d       = torch.randn(B, 1024, device=device)
    anatomy_labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=device)
    dose_labels    = torch.tensor([1.0, 0.75, 0.50, 0.25,
                                   1.0, 0.50, 0.20, 0.10], device=device)

    # Pool
    pool = MultiHeadSpatialPool(256, 256, 4).to(device)
    pool.train()
    e_a, attn_w = pool(fake_medsam)
    assert e_a.shape == (B, 256), f"FAIL e_a: {e_a.shape}"
    assert attn_w.shape == (B, 4, 64*64), f"FAIL attn_w: {attn_w.shape}"
    print(f"Pool: e_a={e_a.shape}  attn_w={attn_w.shape}  ✓")

    # Losses
    e_d = F.normalize(fake_e_d, dim=-1)

    aux_clf = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)
    logits = aux_clf(e_a)
    l_aux = nn.CrossEntropyLoss()(logits, anatomy_labels)
    print(f"L_auxiliary:   {l_aux.item():.4f}  ✓")

    dose_reg = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(),
                             nn.Linear(256, 1), nn.Sigmoid()).to(device)
    dose_pred = dose_reg(e_d)
    l_dose = nn.SmoothL1Loss(beta=0.05)(dose_pred.squeeze(-1), dose_labels)
    print(f"L_dose:        {l_dose.item():.4f}  ✓")

    grl = GradientReversal(lambd=1.0)
    probe = nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                          nn.Linear(128, 1), nn.Sigmoid()).to(device)
    dose_from_ea = probe(grl(e_a))
    l_confuse = nn.MSELoss()(dose_from_ea.squeeze(-1), dose_labels)
    print(f"L_confusion:   {l_confuse.item():.4f}  ✓")

    div = AttentionDiversityLoss()
    l_div = div(attn_w)
    print(f"L_diversity:   {l_div.item():.4f}  ✓")

    total = (1.0 * l_aux + 1.0 * l_dose
             + 0.05 * l_confuse + 0.1 * l_div)
    total.backward()
    print(f"\nTotal loss: {total.item():.4f}  ✓")

    # DOSE_MAP check
    dm = CTAnatomyDataset.DOSE_MAP
    for pct in range(5, 101, 5):
        assert f"{pct}%" in dm, f"FAIL: {pct}% missing"
    assert "HDCT_npy" in dm, "FAIL: HDCT_npy missing"
    print(f"DOSE_MAP: {len(dm)} entries  ✓")

    print("\n" + "=" * 60)
    print("All checks PASSED!")
    print("=" * 60 + "\n")


# ════════════════════════════════════════════════════════════════
# 10. MAIN
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root",
                        default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated")
    parser.add_argument("--medsam_ckpt",
                        default="/home/d22001/Dose-Flow/medsam_vit_b.pth")
    parser.add_argument("--output_dir",      default="./pretrain_output_new_less")
    parser.add_argument("--epochs",          type=int,   default=50)
    parser.add_argument("--batch_size",      type=int,   default=64)
    parser.add_argument("--lr",              type=float, default=2e-4)
    parser.add_argument("--max_per_anatomy", type=int,   default=9999999,
                        help="Per-anatomy cap. Set high to use full dataset.")
    parser.add_argument("--abdomen_weight",  type=float, default=1.0)
    parser.add_argument("--lungs_weight",    type=float, default=1.0)
    parser.add_argument("--init_ckpt",       default="/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/pretrain_output_new_less/pretrain_best_ep009.pth")
    parser.add_argument("--sanity",          action="store_true")
    args = parser.parse_args()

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
