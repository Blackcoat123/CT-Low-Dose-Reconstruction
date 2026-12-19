from __future__ import annotations

import glob
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from . import transforms


DEFAULT_DOSE_VALUES = (0.05, 0.10, 0.20, 0.25, 0.50, 0.75, 1.00)
ANATOMY_LABELS = {
    "abdomen": 0,
    "abdominal": 0,
    "lungs": 1,
    "lung": 1,
    "chest": 1,
}


class DoseTrajectoryBatch(TypedDict):
    source: torch.Tensor
    target: torch.Tensor
    mid: torch.Tensor
    source_dose: torch.Tensor
    target_dose: torch.Tensor
    mid_dose: torch.Tensor
    has_mid: torch.Tensor
    anatomy_label: torch.Tensor
    anatomy_name: str
    patient_id: str
    slice_name: str
    sample_name: str
    source_path: str
    target_path: str
    mid_path: str


def dose_key(value: float) -> float:
    return round(float(value), 6)


def parse_dose_name(name: str) -> Optional[float]:
    if name == "HDCT_npy":
        return 1.0
    if name.endswith("%"):
        try:
            return float(name[:-1]) / 100.0
        except ValueError:
            return None
    return None


def normalize_anatomy_name(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("abdomen"):
        return "abdomen"
    if lowered.startswith("lung") or lowered.startswith("chest"):
        return "lungs"
    return lowered


def parse_available_doses(values: str | Iterable[float] | None) -> Tuple[float, ...]:
    if values is None:
        return DEFAULT_DOSE_VALUES
    if isinstance(values, str):
        parsed = []
        for item in values.split(","):
            item = item.strip()
            if not item:
                continue
            value = float(item[:-1]) / 100.0 if item.endswith("%") else float(item)
            if value > 1.0:
                value = value / 100.0
            parsed.append(dose_key(value))
        return tuple(sorted(set(parsed)))
    return tuple(sorted({dose_key(float(value)) for value in values}))


def parse_fixed_pairs(value: str | Sequence[Tuple[float, float]] | None) -> Optional[List[Tuple[float, float]]]:
    if value is None:
        return None
    if not isinstance(value, str):
        return [(dose_key(src), dose_key(tgt)) for src, tgt in value]
    pairs = []
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        separator = "->" if "->" in chunk else "-"
        left, right = chunk.split(separator, maxsplit=1)
        source = float(left.strip().rstrip("%"))
        target = float(right.strip().rstrip("%"))
        if source > 1.0:
            source /= 100.0
        if target > 1.0:
            target /= 100.0
        pairs.append((dose_key(source), dose_key(target)))
    return pairs


class DoseTrajectoryDataset(Dataset):
    """Aligned dose-to-dose CT transition dataset.

    Each item selects one aligned patient/slice group and samples a valid
    ordered dose pair from the available discrete dose set.
    """

    DEFAULT_DATA_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mayo_dataset"))

    def __init__(
        self,
        phase: str,
        *,
        data_root: str | None = None,
        available_doses: str | Iterable[float] | None = None,
        fixed_pairs: str | Sequence[Tuple[float, float]] | None = None,
        include_midpoint: bool = True,
        slice_stride: int = 1,
        max_items: int | None = None,
    ) -> None:
        self.phase = phase
        self.data_root = os.path.abspath(data_root or self.DEFAULT_DATA_ROOT)
        self.available_doses = parse_available_doses(available_doses)
        self.available_dose_set = {dose_key(value) for value in self.available_doses}
        self.fixed_pairs = parse_fixed_pairs(fixed_pairs)
        self.include_midpoint = bool(include_midpoint)
        self.slice_stride = max(1, int(slice_stride))
        self.transforms = self._build_transforms(train="train" in phase)

        self.groups = self._collect_groups()
        if max_items is not None and int(max_items) > 0:
            self.groups = self.groups[: int(max_items)]
        self.fixed_items = self._build_fixed_items() if self.fixed_pairs else None

        if not self.groups:
            raise RuntimeError(f"No aligned multi-dose slices found under {self.data_root}")
        if self.fixed_pairs and not self.fixed_items:
            raise RuntimeError(f"No aligned slices found for fixed dose pairs {self.fixed_pairs}")

    def _build_transforms(self, train: bool):
        if train:
            seed = np.random.RandomState(47).randint(10000000)
            return [
                transforms.Compose(
                    [
                        transforms.RandomFlip(np.random.RandomState(seed)),
                        transforms.RandomRotate90(np.random.RandomState(seed + 1)),
                        transforms.CTWindowNormalizer(level=-500, width=3000),
                        transforms.ToTensor(expand_dims=False),
                    ]
                )
                for _ in range(3)
            ]
        return [
            transforms.Compose(
                [
                    transforms.CTWindowNormalizer(level=-500, width=3000),
                    transforms.ToTensor(expand_dims=False),
                ]
            )
            for _ in range(3)
        ]

    def _dose_dirs_for_patient(self, patient_dir: str) -> Dict[float, Dict[str, str]]:
        dose_dirs: Dict[float, Dict[str, str]] = {}
        for path in sorted(glob.glob(os.path.join(patient_dir, "*"))):
            if not os.path.isdir(path):
                continue
            dose_value = parse_dose_name(os.path.basename(path))
            if dose_value is None:
                continue
            key = dose_key(dose_value)
            if key not in self.available_dose_set:
                continue
            current = dose_dirs.get(key)
            is_hdct = os.path.basename(path) == "HDCT_npy"
            if current is None or is_hdct:
                dose_dirs[key] = {"name": os.path.basename(path), "path": path}
        return dose_dirs

    def _collect_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        body_dirs = sorted(path for path in glob.glob(os.path.join(self.data_root, "*")) if os.path.isdir(path))

        for body_dir in body_dirs:
            anatomy_name = normalize_anatomy_name(os.path.basename(body_dir))
            patient_dirs = sorted(path for path in glob.glob(os.path.join(body_dir, "*")) if os.path.isdir(path))
            for patient_dir in patient_dirs:
                patient_id = os.path.basename(patient_dir)
                dose_dirs = self._dose_dirs_for_patient(patient_dir)
                if len(dose_dirs) < 2:
                    continue

                by_slice: Dict[str, Dict[float, Dict[str, str]]] = {}
                for value, payload in dose_dirs.items():
                    paths = sorted(glob.glob(os.path.join(payload["path"], "*.npy")))[:: self.slice_stride]
                    for image_path in paths:
                        slice_name = os.path.basename(image_path)
                        by_slice.setdefault(slice_name, {})[value] = {
                            "path": image_path,
                            "dose_name": payload["name"],
                        }

                for slice_name, dose_map in sorted(by_slice.items()):
                    if len(dose_map) < 2:
                        continue
                    ordered = sorted(dose_map)
                    if not any(src < ordered[-1] for src in ordered):
                        continue
                    groups.append(
                        {
                            "anatomy_name": anatomy_name,
                            "anatomy_label": ANATOMY_LABELS.get(anatomy_name, 2),
                            "patient_id": patient_id,
                            "slice_name": slice_name,
                            "doses": dose_map,
                        }
                    )
        return groups

    def _build_fixed_items(self) -> List[Dict[str, Any]]:
        assert self.fixed_pairs is not None
        items: List[Dict[str, Any]] = []
        for group_index, group in enumerate(self.groups):
            available = set(group["doses"])
            for source_dose, target_dose in self.fixed_pairs:
                if source_dose in available and target_dose in available and source_dose < target_dose:
                    items.append(
                        {
                            "group_index": group_index,
                            "source_dose": source_dose,
                            "target_dose": target_dose,
                        }
                    )
        return items

    def __len__(self) -> int:
        return len(self.fixed_items) if self.fixed_items is not None else len(self.groups)

    def _load_image(self, path: str, transform_index: int) -> torch.Tensor:
        data = np.load(path).astype(np.float32)
        if data.ndim == 2:
            data = data[None, ...]
        image = self.transforms[transform_index](data)
        if not torch.is_tensor(image):
            image = torch.as_tensor(image, dtype=torch.float32)
        return image.float()

    def _sample_doses(self, group: Dict[str, Any]) -> Tuple[float, float, float, bool]:
        available = sorted(group["doses"])
        source_candidates = [value for value in available if any(other > value for other in available)]
        source_dose = random.choice(source_candidates)
        target_candidates = [value for value in available if value > source_dose]
        target_dose = random.choice(target_candidates)
        mid_candidates = [value for value in available if source_dose < value < target_dose]
        has_mid = self.include_midpoint and bool(mid_candidates)
        mid_dose = random.choice(mid_candidates) if has_mid else source_dose
        return source_dose, target_dose, mid_dose, has_mid

    def _fixed_doses(self, index: int) -> Tuple[Dict[str, Any], float, float, float, bool]:
        assert self.fixed_items is not None
        item = self.fixed_items[index]
        group = self.groups[item["group_index"]]
        source_dose = float(item["source_dose"])
        target_dose = float(item["target_dose"])
        mid_candidates = [value for value in sorted(group["doses"]) if source_dose < value < target_dose]
        has_mid = self.include_midpoint and bool(mid_candidates)
        mid_dose = mid_candidates[len(mid_candidates) // 2] if has_mid else source_dose
        return group, source_dose, target_dose, mid_dose, has_mid

    def __getitem__(self, index: int) -> DoseTrajectoryBatch:
        if self.fixed_items is not None:
            group, source_dose, target_dose, mid_dose, has_mid = self._fixed_doses(index)
        else:
            group = self.groups[index]
            source_dose, target_dose, mid_dose, has_mid = self._sample_doses(group)

        source_info = group["doses"][dose_key(source_dose)]
        target_info = group["doses"][dose_key(target_dose)]
        mid_info = group["doses"][dose_key(mid_dose)]

        source = self._load_image(source_info["path"], 0)
        target = self._load_image(target_info["path"], 1)
        mid = self._load_image(mid_info["path"], 2)

        sample_name = "_".join(
            [
                group["anatomy_name"],
                group["patient_id"],
                group["slice_name"].replace(".npy", ""),
                f"{int(round(source_dose * 100)):03d}to{int(round(target_dose * 100)):03d}",
            ]
        )

        return {
            "source": source,
            "target": target,
            "mid": mid,
            "source_dose": torch.tensor(source_dose, dtype=torch.float32),
            "target_dose": torch.tensor(target_dose, dtype=torch.float32),
            "mid_dose": torch.tensor(mid_dose, dtype=torch.float32),
            "has_mid": torch.tensor(has_mid, dtype=torch.bool),
            "anatomy_label": torch.tensor(int(group["anatomy_label"]), dtype=torch.long),
            "anatomy_name": group["anatomy_name"],
            "patient_id": group["patient_id"],
            "slice_name": group["slice_name"],
            "sample_name": sample_name,
            "source_path": source_info["path"],
            "target_path": target_info["path"],
            "mid_path": mid_info["path"],
        }
