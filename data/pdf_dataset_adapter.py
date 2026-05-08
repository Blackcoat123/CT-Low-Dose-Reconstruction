from __future__ import annotations

from typing import Any, Dict, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from .pdf_dataset import PDFDataset


class PairBatch(TypedDict):
    target: torch.Tensor
    input: torch.Tensor
    dose_label: torch.Tensor
    dose_value: torch.Tensor
    body_part: str
    patient_id: str
    dose_dir: str
    sample_name: str
    ldct_path: str
    hdct_path: str


class PDFDatasetAdapter(Dataset):
    def __init__(self, phase: str, mode: str = "mayo_local", data_root: str | None = None) -> None:
        self.base = PDFDataset(phase=phase, mode=mode, data_root=data_root)
        self.phase = phase
        self.mode = mode
        self.data_root = self.base.data_root
        self.sample_pairs = self.base.sample_pairs
        self.transforms = self.base.transforms

    def __len__(self) -> int:
        return len(self.sample_pairs)

    def _load_pair(self, index: int) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        sample_pair = self.sample_pairs[index]
        q_data = np.load(sample_pair["ldct_path"]).astype(np.float32)
        f_data = np.load(sample_pair["ndct_path"]).astype(np.float32)

        if q_data.ndim == 2:
            q_data = q_data[None, ...]
        if f_data.ndim == 2:
            f_data = f_data[None, ...]

        if self.transforms is not None:
            q_data = self.transforms[0](q_data)
            f_data = self.transforms[1](f_data)

        return f_data, q_data, dict(sample_pair)

    def __getitem__(self, index: int) -> PairBatch:
        target, input_image, sample_pair = self._load_pair(index)
        dose_label = float(self.base.define_label(sample_pair["ldct_path"]))
        sample_name = self.base.load_name(index, sub_dir=1)
        if sample_name.endswith(".npy"):
            sample_name = sample_name[:-4]

        return {
            "target": target,
            "input": input_image,
            "dose_label": torch.tensor(dose_label, dtype=torch.float32),
            "dose_value": torch.tensor(1.0 / dose_label, dtype=torch.float32),
            "body_part": sample_pair["body_part"],
            "patient_id": sample_pair["patient_id"],
            "dose_dir": sample_pair["dose_dir"],
            "sample_name": sample_name,
            "ldct_path": sample_pair["ldct_path"],
            "hdct_path": sample_pair["ndct_path"],
        }
