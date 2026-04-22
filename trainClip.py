import argparse
import logging
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import clip
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from src.DACLIP import CLIPIQA, OPENAI_CLIP_MEAN, OPENAI_CLIP_STD


HIGH_QUALITY_PROMPT = (
    "high quality CT image with sharp structures, low noise, clear anatomical details"
)
LOW_QUALITY_PROMPT = (
    "low quality noisy CT image with artifacts, blur, and poor visibility"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DA-CLIP on the local Mayo CT dataset."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "mayo_dataset")),
        help="Root folder containing abdomen/ and lungs/ Mayo CT folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints/daclip_clip_train",
        help="Directory used for logs and model checkpoints.",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="RN50",
        help="CLIP backbone name or a direct path to a local CLIP .pt checkpoint. Use RN50 for compatibility with DADiff.py.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="clipiqa+",
        help="DA-CLIP model type from src/DACLIP.py.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Short training mode default. Increase to 50-100 for full training.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Effective image batch size. RN50 on an RTX A5000 usually starts safely around 128.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="AdamW learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay.",
    )
    parser.add_argument(
        "--lambda-contrastive",
        type=float,
        default=0.2,
        help="Weight applied to the supervised contrastive loss for Ed.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
        help="Temperature for the supervised contrastive loss.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=224,
        help="Input resolution for CLIP image encoder.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=32,
        help="Dataloader workers. Use 4-8 for high GPU utilization on the target machine.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="Prefetch factor per worker when num_workers > 0.",
    )
    parser.add_argument(
        "--cache-mode",
        type=str,
        choices=["none", "mmap", "ram"],
        default="ram",
        help="Dataset IO mode: mmap for fast lazy reads, ram for in-worker caching, none to disable caching.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Save periodic checkpoints every N epochs.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Patient-level validation split ratio.",
    )
    parser.add_argument(
        "--slice-stride",
        type=int,
        default=2,
        help="Use every Nth slice name per patient to reduce epoch length. Set to 1 for full training.",
    )
    parser.add_argument(
        "--dose-subset",
        nargs="*",
        default=None,
        help="Optional subset of dose folders, e.g. HDCT_npy 5%% 10%% 25%% 50%%.",
    )
    parser.add_argument(
        "--body-parts",
        nargs="*",
        default=["abdomen", "lungs"],
        help="Body-part folders to include.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=True,
        help="Enable torch.cuda.amp mixed precision.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_false",
        dest="amp",
        help="Disable mixed precision.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=50,
        help="Log progress every N steps inside each epoch.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=3,
        help="Linear warmup epochs before cosine decay.",
    )
    parser.add_argument(
        "--min-lr-scale",
        type=float,
        default=0.1,
        help="Final cosine LR scale relative to the base learning rate.",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm. Set <= 0 to disable clipping.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trainClip")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / "train.log")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def configure_runtime(device: torch.device, logger: logging.Logger) -> None:
    if device.type != "cuda":
        return

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass

    logger.info(
        "CUDA runtime tuned for throughput: cudnn.benchmark=True, TF32 enabled, matmul_precision=high"
    )


def dose_sort_key(dose_name: str) -> Tuple[int, int]:
    if dose_name == "HDCT_npy":
        return (0, 0)
    value = int(dose_name.rstrip("%"))
    return (1, value)


def dose_to_noise_value(dose_name: str) -> int:
    if dose_name == "HDCT_npy":
        return 0
    return int(dose_name.rstrip("%"))


def normalize_ct_slice(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    finite_mask = np.isfinite(array)
    if not finite_mask.all():
        array = np.where(finite_mask, array, 0.0)

    if array.min() >= 0.0 and array.max() <= 1.0:
        return array

    array = np.clip(array, -1000.0, 2000.0)
    array = (array + 1000.0) / 3000.0
    return np.clip(array, 0.0, 1.0)


def to_clip_tensor(array: np.ndarray, input_size: int) -> torch.Tensor:
    if array.ndim == 2:
        array = array[None, ...]
    elif array.ndim == 3 and array.shape[-1] in (1, 3):
        array = np.transpose(array, (2, 0, 1))
    elif array.ndim != 3:
        raise ValueError(f"Unsupported array shape {array.shape}")

    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    elif array.shape[0] != 3:
        raise ValueError(f"Expected 1 or 3 channels, got {array.shape[0]}")

    tensor = torch.from_numpy(array).float()
    tensor = F.interpolate(
        tensor.unsqueeze(0),
        size=(input_size, input_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

    mean = torch.tensor(OPENAI_CLIP_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(OPENAI_CLIP_STD, dtype=tensor.dtype).view(3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor.contiguous()


@dataclass(frozen=True)
class SliceGroup:
    body_part: str
    patient_id: str
    slice_name: str
    dose_paths: Dict[str, str]


def split_patient_ids(
    data_root: Path, body_parts: Sequence[str], val_ratio: float, seed: int
) -> Tuple[set, set]:
    rng = random.Random(seed)
    train_patients = set()
    val_patients = set()

    for body_part in body_parts:
        body_root = data_root / body_part
        if not body_root.is_dir():
            continue

        patient_ids = sorted(
            patient_dir.name for patient_dir in body_root.iterdir() if patient_dir.is_dir()
        )
        rng.shuffle(patient_ids)

        if len(patient_ids) <= 1:
            train_patients.update((body_part, patient_id) for patient_id in patient_ids)
            continue

        val_count = max(1, int(round(len(patient_ids) * val_ratio)))
        val_ids = set(patient_ids[:val_count])
        train_ids = set(patient_ids[val_count:])

        if not train_ids:
            moved = val_ids.pop()
            train_ids.add(moved)

        train_patients.update((body_part, patient_id) for patient_id in sorted(train_ids))
        val_patients.update((body_part, patient_id) for patient_id in sorted(val_ids))

    return train_patients, val_patients


def discover_dose_order(
    data_root: Path, body_parts: Sequence[str], requested_subset: Sequence[str] = None
) -> List[str]:
    discovered = set()
    for body_part in body_parts:
        body_root = data_root / body_part
        if not body_root.is_dir():
            continue
        for patient_dir in sorted(path for path in body_root.iterdir() if path.is_dir()):
            for dose_dir in sorted(path for path in patient_dir.iterdir() if path.is_dir()):
                discovered.add(dose_dir.name)

    if requested_subset:
        missing = [dose_name for dose_name in requested_subset if dose_name not in discovered]
        if missing:
            raise ValueError(f"Requested dose folders not found in dataset: {missing}")
        return sorted(requested_subset, key=dose_sort_key)

    return sorted(discovered, key=dose_sort_key)


class MayoDoseGroupedDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str,
        body_parts: Sequence[str],
        dose_order: Sequence[str],
        patient_keys: set,
        input_size: int = 224,
        slice_stride: int = 1,
        augment: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.body_parts = tuple(body_parts)
        self.dose_order = list(dose_order)
        self.patient_keys = set(patient_keys)
        self.input_size = input_size
        self.slice_stride = max(1, int(slice_stride))
        self.augment = augment
        self.cache_mode = "mmap"
        self.cache: Dict[str, np.ndarray] = {}
        self.noise_levels = [dose_to_noise_value(dose_name) for dose_name in self.dose_order]
        self.noise_to_index = {
            noise_level: index for index, noise_level in enumerate(self.noise_levels)
        }
        self.slice_groups = self._collect_slice_groups()

    def set_cache_mode(self, cache_mode: str) -> None:
        self.cache_mode = cache_mode

    def _load_array(self, path: str) -> np.ndarray:
        if self.cache_mode == "none":
            return np.load(path).astype(np.float32)

        if path not in self.cache:
            if self.cache_mode == "mmap":
                self.cache[path] = np.load(path, mmap_mode="r")
            elif self.cache_mode == "ram":
                self.cache[path] = np.load(path).astype(np.float32)
            else:
                raise ValueError(f"Unsupported cache mode: {self.cache_mode}")

        array = self.cache[path]
        if self.cache_mode == "mmap":
            array = np.asarray(array, dtype=np.float32)
        return array

    def _collect_slice_groups(self) -> List[SliceGroup]:
        slice_groups: List[SliceGroup] = []

        for body_part in self.body_parts:
            body_root = self.data_root / body_part
            if not body_root.is_dir():
                continue

            for patient_dir in sorted(path for path in body_root.iterdir() if path.is_dir()):
                patient_key = (body_part, patient_dir.name)
                if patient_key not in self.patient_keys:
                    continue

                dose_dirs = {dose_name: patient_dir / dose_name for dose_name in self.dose_order}
                if not all(path.is_dir() for path in dose_dirs.values()):
                    continue

                slice_names = sorted(
                    path.name for path in dose_dirs[self.dose_order[0]].glob("*.npy")
                )[:: self.slice_stride]
                for slice_name in slice_names:
                    dose_paths = {
                        dose_name: str(dose_dir / slice_name)
                        for dose_name, dose_dir in dose_dirs.items()
                    }
                    if not all(os.path.isfile(path) for path in dose_paths.values()):
                        continue
                    slice_groups.append(
                        SliceGroup(
                            body_part=body_part,
                            patient_id=patient_dir.name,
                            slice_name=slice_name,
                            dose_paths=dose_paths,
                        )
                    )

        return slice_groups

    def __len__(self) -> int:
        return len(self.slice_groups)

    def _maybe_augment(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        if not self.augment:
            return images

        if random.random() < 0.5:
            images = [torch.flip(image, dims=[2]) for image in images]
        if random.random() < 0.5:
            images = [torch.flip(image, dims=[1]) for image in images]
        rotations = random.randint(0, 3)
        if rotations:
            images = [torch.rot90(image, k=rotations, dims=(1, 2)) for image in images]
        return images

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        slice_group = self.slice_groups[index]
        images: List[torch.Tensor] = []
        quality_binary: List[int] = []
        clip_targets: List[int] = []
        noise_indices: List[int] = []

        for dose_name in self.dose_order:
            array = self._load_array(slice_group.dose_paths[dose_name])
            array = normalize_ct_slice(array)
            image = to_clip_tensor(array, self.input_size)
            images.append(image)

            is_hdct = int(dose_name == "HDCT_npy")
            quality_binary.append(is_hdct)
            # Prompt order is [high-quality, low-quality], so CE targets are [0, 1].
            clip_targets.append(0 if is_hdct else 1)
            noise_level = dose_to_noise_value(dose_name)
            noise_indices.append(self.noise_to_index[noise_level])

        images = self._maybe_augment(images)

        return {
            "images": torch.stack(images, dim=0).contiguous(),
            "quality_binary": torch.tensor(quality_binary, dtype=torch.long),
            "clip_targets": torch.tensor(clip_targets, dtype=torch.long),
            "noise_indices": torch.tensor(noise_indices, dtype=torch.long),
        }


def configure_quality_prompts(
    model: CLIPIQA,
    prompts: Sequence[str],
) -> None:
    prompt_learner = model.prompt_learner
    n_ctx = prompt_learner.n_ctx
    prompt_prefix = " ".join(["X"] * n_ctx) + " "
    init_prompts = [prompt_prefix + prompt for prompt in prompts]

    with torch.no_grad():
        tokenized_prompts = clip.tokenize(init_prompts)
        init_embedding = model.clip_model.token_embedding(tokenized_prompts)

    prompt_learner.tokenized_prompts = tokenized_prompts
    prompt_learner.ctx = nn.Parameter(init_embedding[:, 1 : 1 + n_ctx].clone())
    prompt_learner.n_cls = len(init_prompts)
    prompt_learner.name_lens = [
        max(int(clip.tokenize([prompt])[0].ne(0).sum().item()) - 2, 1)
        for prompt in prompts
    ]
    prompt_learner.token_prefix = init_embedding[:, :1, :]
    prompt_learner.token_suffix = init_embedding[:, 1 + n_ctx :, :]


def freeze_backbone(model: CLIPIQA) -> None:
    for parameter in model.clip_model.parameters():
        parameter.requires_grad = False


def create_model(backbone: str, model_type: str, device: torch.device) -> CLIPIQA:
    try:
        model = CLIPIQA(model_type=model_type, backbone=backbone, pretrained=False)
    except Exception as exc:
        message = (
            f"Failed to initialize CLIP backbone '{backbone}'. "
            "If you are offline, pass a local CLIP .pt file path via --backbone."
        )
        raise RuntimeError(message) from exc

    configure_quality_prompts(model, [HIGH_QUALITY_PROMPT, LOW_QUALITY_PROMPT])
    freeze_backbone(model)
    model.to(device)
    return model


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    min_lr_scale: float,
):
    warmup_epochs = max(0, min(warmup_epochs, epochs))

    def lr_lambda(current_epoch: int) -> float:
        epoch_index = current_epoch + 1
        if warmup_epochs > 0 and epoch_index <= warmup_epochs:
            return epoch_index / warmup_epochs

        if epochs <= warmup_epochs:
            return 1.0

        progress = (epoch_index - warmup_epochs) / max(1, epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_scale + (1.0 - min_lr_scale) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("Expected 2D feature tensor for supervised contrastive loss")

    features = F.normalize(features, dim=1)
    labels = labels.view(-1, 1)
    mask = torch.eq(labels, labels.T).float().to(features.device)
    logits = torch.matmul(features, features.T) / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()

    logits_mask = torch.ones_like(mask) - torch.eye(mask.shape[0], device=mask.device)
    mask = mask * logits_mask
    exp_logits = torch.exp(logits) * logits_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))

    positive_counts = mask.sum(dim=1)
    valid_anchors = positive_counts > 0
    if not valid_anchors.any():
        return features.new_zeros(())

    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / positive_counts.clamp_min(1.0)
    return -mean_log_prob_pos[valid_anchors].mean()


def flatten_group_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    images = batch["images"].contiguous()
    bsz, num_views, channels, height, width = images.shape
    return {
        "images": images.reshape(bsz * num_views, channels, height, width)
        .contiguous()
        .to(device, non_blocking=True)
        .contiguous(),
        "clip_targets": batch["clip_targets"].view(-1).to(device, non_blocking=True),
        "quality_binary": batch["quality_binary"].view(-1).to(device, non_blocking=True),
        "noise_indices": batch["noise_indices"].view(-1).to(device, non_blocking=True),
    }


def forward_train_step(
    model: CLIPIQA,
    images: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    clip_model = model.clip_model
    images = images.contiguous()
    backbone_features = clip_model.encode_image(images, pos_embedding=False).float()

    text_features = model.prompt_learner(clip_model).float()
    text_features = model.text_head(text_features)
    ea = model.head1(backbone_features)
    ed = model.head2(backbone_features)

    ea = F.normalize(ea, dim=1)
    ed = F.normalize(ed, dim=1)
    text_features = F.normalize(text_features, dim=1)

    logit_scale = clip_model.logit_scale.exp().float().clamp(max=100.0)
    logits = logit_scale * ea @ text_features.t()
    return logits, ea, ed


def run_epoch(
    model: CLIPIQA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    args: argparse.Namespace,
    train: bool,
    logger: logging.Logger,
    epoch: int,
) -> Dict[str, float]:
    if train:
        model.train()
        model.clip_model.eval()
    else:
        model.eval()

    phase = "train" if train else "val"
    ce_loss = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_clip_loss = 0.0
    total_contrastive_loss = 0.0
    total_correct = 0
    total_samples = 0
    start_time = time.perf_counter()
    num_steps = len(loader)
    logger.info(
        "Epoch %03d | %s phase starting | steps=%d | fetching first batch...",
        epoch,
        phase,
        num_steps,
    )
    data_wait_start = time.perf_counter()

    for step, batch in enumerate(loader, start=1):
        data_wait_time = time.perf_counter() - data_wait_start
        batch = flatten_group_batch(batch, device)
        step_start = time.perf_counter()

        if step == 1:
            logger.info(
                "Epoch %03d | %s step %d/%d | first batch ready in %.2fs | images=%s",
                epoch,
                phase,
                step,
                num_steps,
                data_wait_time,
                tuple(batch["images"].shape),
            )

        if train:
            optimizer.zero_grad(set_to_none=True)

        amp_context = autocast() if args.amp and device.type == "cuda" else nullcontext()
        with amp_context:
            logits, ea, ed = forward_train_step(model, batch["images"])
            clip_loss = ce_loss(logits, batch["clip_targets"])
            contrastive_loss = supervised_contrastive_loss(
                ed, batch["noise_indices"], args.temperature
            )
            loss = clip_loss + args.lambda_contrastive * contrastive_loss

        if train:
            scaler.scale(loss).backward()
            if args.max_grad_norm and args.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    args.max_grad_norm,
                )
            scaler.step(optimizer)
            scaler.update()

        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * batch["images"].size(0)
        total_clip_loss += clip_loss.item() * batch["images"].size(0)
        total_contrastive_loss += contrastive_loss.item() * batch["images"].size(0)
        total_correct += (predictions == batch["clip_targets"]).sum().item()
        total_samples += batch["images"].size(0)
        step_time = time.perf_counter() - step_start

        if step == 1 or step % max(1, args.log_interval) == 0 or step == num_steps:
            logger.info(
                "Epoch %03d | %s step %d/%d | loss=%.4f clip=%.4f contrast=%.4f acc=%.4f | data_wait=%.2fs step=%.2fs",
                epoch,
                phase,
                step,
                num_steps,
                loss.item(),
                clip_loss.item(),
                contrastive_loss.item(),
                (predictions == batch["clip_targets"]).float().mean().item(),
                data_wait_time,
                step_time,
            )

        data_wait_start = time.perf_counter()

    if total_samples == 0:
        raise RuntimeError("Empty dataloader encountered during training/evaluation.")

    elapsed = time.perf_counter() - start_time
    logger.info(
        "Epoch %03d | %s phase finished in %.2fs",
        epoch,
        phase,
        elapsed,
    )
    return {
        "loss": total_loss / total_samples,
        "clip_loss": total_clip_loss / total_samples,
        "contrastive_loss": total_contrastive_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


def build_loaders(args: argparse.Namespace, logger: logging.Logger) -> Tuple[DataLoader, DataLoader, List[str]]:
    data_root = Path(args.data_root)
    dose_order = discover_dose_order(data_root, args.body_parts, args.dose_subset)
    train_patients, val_patients = split_patient_ids(
        data_root, args.body_parts, args.val_ratio, args.seed
    )

    train_dataset = MayoDoseGroupedDataset(
        data_root=str(data_root),
        split="train",
        body_parts=args.body_parts,
        dose_order=dose_order,
        patient_keys=train_patients,
        input_size=args.input_size,
        slice_stride=args.slice_stride,
        augment=True,
    )
    train_dataset.set_cache_mode(args.cache_mode)
    val_dataset = MayoDoseGroupedDataset(
        data_root=str(data_root),
        split="val",
        body_parts=args.body_parts,
        dose_order=dose_order,
        patient_keys=val_patients,
        input_size=args.input_size,
        slice_stride=args.slice_stride,
        augment=False,
    )
    val_dataset.set_cache_mode(args.cache_mode)

    num_views = len(dose_order)
    group_batch_size = max(1, math.ceil(args.batch_size / max(1, num_views)))
    effective_batch_size = group_batch_size * num_views

    logger.info("Discovered dose folders: %s", dose_order)
    logger.info(
        "Using grouped batch size=%d slices -> effective image batch size=%d",
        group_batch_size,
        effective_batch_size,
    )
    logger.info(
        "Train groups=%d | Val groups=%d | Views per group=%d",
        len(train_dataset),
        len(val_dataset),
        num_views,
    )
    logger.info("Dataset cache mode: %s", args.cache_mode)

    loader_kwargs = {
        "num_workers": max(0, args.num_workers),
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(2, args.prefetch_factor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=group_batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=group_batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, dose_order


def device_is_cuda() -> bool:
    return torch.cuda.is_available()


def save_checkpoint(model: CLIPIQA, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


@torch.no_grad()
def verify_checkpoint(
    checkpoint_path: Path,
    backbone: str,
    model_type: str,
    sample_batch: Dict[str, torch.Tensor],
    device: torch.device,
    logger: logging.Logger,
) -> None:
    model = create_model(backbone=backbone, model_type=model_type, device=device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    flattened = flatten_group_batch(sample_batch, device)
    score, ea, ed = model(flattened["images"])
    logger.info(
        "Verification successful | score=%s | Ea=%s | Ed=%s",
        tuple(score.shape),
        tuple(ea.shape),
        tuple(ed.shape),
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    logger = build_logger(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_runtime(device, logger)
    logger.info("Using device: %s", device)
    logger.info("Data root: %s", os.path.abspath(args.data_root))
    logger.info("Backbone: %s", args.backbone)
    logger.info(
        "Config | epochs=%d lr=%.2e batch_size=%d lambda=%.3f temperature=%.3f workers=%d amp=%s",
        args.epochs,
        args.learning_rate,
        args.batch_size,
        args.lambda_contrastive,
        args.temperature,
        args.num_workers,
        args.amp and device.type == "cuda",
    )
    if args.num_workers > 0:
        logger.info(
            "High-throughput dataloading is enabled with workers=%d, pin_memory=True, persistent_workers=True, prefetch_factor=%d.",
            args.num_workers,
            max(2, args.prefetch_factor),
        )
    else:
        logger.info(
            "Single-process dataloading is enabled. Increase --num-workers to 4-8 on the GPU machine for higher utilization."
        )

    logger.info("Building dataloaders...")
    train_loader, val_loader, dose_order = build_loaders(args, logger)
    logger.info("Noise levels used for Ed contrastive labels: %s", [dose_to_noise_value(name) for name in dose_order])

    logger.info("Initializing DA-CLIP model...")
    model = create_model(backbone=args.backbone, model_type=args.model_type, device=device)
    logger.info("Model initialized.")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr_scale=args.min_lr_scale,
    )
    scaler = GradScaler(enabled=args.amp and device.type == "cuda")

    logger.info("Trainable parameters: %d", count_trainable_parameters(model))

    best_val_loss = math.inf
    verification_loader = val_loader if len(val_loader) > 0 else train_loader

    for epoch in range(1, args.epochs + 1):
        logger.info("Epoch %03d/%03d started.", epoch, args.epochs)
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            args=args,
            train=True,
            logger=logger,
            epoch=epoch,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            args=args,
            train=False,
            logger=logger,
            epoch=epoch,
        )

        logger.info(
            "Epoch %03d/%03d | lr=%.6e | train_loss=%.4f clip=%.4f contrast=%.4f acc=%.4f | val_loss=%.4f val_acc=%.4f",
            epoch,
            args.epochs,
            optimizer.param_groups[0]["lr"],
            train_metrics["loss"],
            train_metrics["clip_loss"],
            train_metrics["contrastive_loss"],
            train_metrics["accuracy"],
            val_metrics["loss"],
            val_metrics["accuracy"],
        )
        scheduler.step()

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_model_path = output_dir / "best_model.pth"
            save_checkpoint(model, best_model_path)
            logger.info("Saved new best model to %s", best_model_path)

        if epoch % args.save_every == 0:
            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch}.pth"
            save_checkpoint(model, checkpoint_path)
            logger.info("Saved periodic checkpoint to %s", checkpoint_path)

    final_checkpoint = output_dir / f"checkpoint_epoch_{args.epochs}.pth"
    if not final_checkpoint.exists():
        save_checkpoint(model, final_checkpoint)
        logger.info("Saved final epoch checkpoint to %s", final_checkpoint)

    logger.info("Fetching one batch for checkpoint verification...")
    first_verification_batch = next(iter(verification_loader))
    logger.info("Verification batch fetched.")
    verify_checkpoint(
        checkpoint_path=output_dir / "best_model.pth",
        backbone=args.backbone,
        model_type=args.model_type,
        sample_batch=first_verification_batch,
        device=device,
        logger=logger,
    )


if __name__ == "__main__":
    main()
