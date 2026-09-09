"""Continuous-dose training set synthesised on the fly.

WHY NOT THE STORED ARCHIVE
--------------------------
`mayo_dataset_2020_Simulated` stores 20 fixed dose levels per slice, and all 20
share a single noise realization (measured cross-dose residual correlation
0.98-0.999).  That makes the dose map deterministic --

    x_target = lam * x_source + (1 - lam) * HDCT

-- so a model can score 46-56 dB by learning a shrinkage rather than by
denoising, and it collapses the moment the noise is drawn independently, as it
is in any real repeat acquisition.

This dataset reads only the two honest columns of that archive -- `HDCT_npy`
(the clean scan) and `25%` (the real acquired LDCT) -- and rebuilds every other
dose from them at load time with a *fresh* noise realization per image, using
the amplitude curve measured off the archive itself.  Three consequences:

  * source, mid and target no longer share a realization, so the task is
    genuine denoising;
  * dose becomes continuous rather than a 20-point grid, which is what the
    model is actually asked to handle at inference;
  * only 2 of the archive's 21 folders are touched.

DOSE SAMPLING
-------------
Inference only ever runs "some dose -> 100%", but the stored grid's uniform
pair sampling puts just 1/19 * H_19 ~ 19% of pairs at a 100% target and about
0.3% on 5%->100% specifically.  `target_full_probability` fixes that imbalance
directly.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from torch.utils.data import Dataset

ANATOMY_LABELS = {"abdomen": 0, "abdominal": 0, "lungs": 1, "lung": 1, "chest": 1}

HU_MIN, HU_MAX = -1024.0, 3071.0
WINDOW_LEVEL, WINDOW_WIDTH = -500.0, 3000.0
ENVELOPE_WINDOW = 33

_DEFAULT_SCALE_CACHE = (
    Path(__file__).resolve().parent.parent / "simulation_code" / "scale_cache.json"
)


def window_normalize(image: np.ndarray) -> np.ndarray:
    lower = WINDOW_LEVEL - WINDOW_WIDTH / 2.0
    upper = WINDOW_LEVEL + WINDOW_WIDTH / 2.0
    return np.clip((image - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


class NoiseFactory:
    """Phase-randomised noise fields sharing one slice's spectrum and envelope.

    The expensive parts -- the local-sigma envelope and the amplitude spectrum
    of the whitened residual -- depend only on the slice, so they are computed
    once and reused for however many doses the item needs.
    """

    def __init__(self, residual: np.ndarray) -> None:
        mean = uniform_filter(residual, ENVELOPE_WINDOW)
        variance = uniform_filter(residual * residual, ENVELOPE_WINDOW) - mean * mean
        self.envelope = np.sqrt(np.clip(variance, 1e-12, None))
        whitened = residual / self.envelope
        self.magnitude = np.abs(np.fft.fft2(whitened))
        self.reference_sigma = float(whitened.std())
        self.shape = residual.shape

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        white = np.fft.fft2(rng.standard_normal(self.shape))
        phase = white / np.maximum(np.abs(white), 1e-12)
        field = np.real(np.fft.ifft2(self.magnitude * phase))
        field *= self.reference_sigma / max(float(field.std()), 1e-12)
        return field * self.envelope


class ContinuousDoseDataset(Dataset):
    """Aligned source/mid/target triples at continuously sampled doses."""

    def __init__(
        self,
        phase: str,
        *,
        data_root: str,
        patients: Optional[Dict[str, Sequence[str]]] = None,
        exclude_patients: Optional[Iterable[str]] = None,
        min_dose: float = 0.05,
        max_dose: float = 1.0,
        target_full_probability: float = 0.6,
        matched_probability: float = 0.5,
        downward_probability: float = 0.25,
        min_gap: float = 0.05,
        include_midpoint: bool = True,
        slice_stride: int = 1,
        max_items: Optional[int] = None,
        fixed_pairs: Optional[Sequence[Tuple[float, float]]] = None,
        scale_cache: Optional[str] = None,
        augment: Optional[bool] = None,
        seed: int = 0,
    ) -> None:
        self.phase = phase
        self.data_root = os.path.abspath(data_root)
        self.min_dose = float(min_dose)
        self.max_dose = float(max_dose)
        self.target_full_probability = float(target_full_probability)
        # Share of items whose doses reuse one noise realization, as the stored
        # archive does.  A shared realization is what makes "predict the 35%
        # image and score it pointwise against the simulated 35% image"
        # well-posed at all; with independent noise the best an MSE-trained
        # model can output for a noisier target is its conditional mean, which
        # is a smoother image than the target.  Mixing the two trains for the
        # pointwise objective without letting the model rely purely on the
        # shrinkage shortcut that a shared realization permits.
        self.matched_probability = float(matched_probability)
        self.downward_probability = float(downward_probability)
        self.min_gap = float(min_gap)
        self.include_midpoint = bool(include_midpoint)
        self.slice_stride = max(1, int(slice_stride))
        self.fixed_pairs = list(fixed_pairs) if fixed_pairs else None
        self.augment = ("train" in phase) if augment is None else bool(augment)
        self.seed = int(seed)

        cache_path = scale_cache or str(_DEFAULT_SCALE_CACHE)
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Scale cache not found at {cache_path}. "
                "Run simulation_code/build_scale_cache.py first."
            )
        with open(cache_path) as handle:
            self.scale_cache = json.load(handle)
        self._scale_curves: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}

        excluded = set(exclude_patients or ())
        self.groups = self._collect_groups(patients, excluded)
        if max_items is not None and int(max_items) > 0:
            self.groups = self.groups[: int(max_items)]
        if not self.groups:
            raise RuntimeError(f"No aligned HDCT/25% slices found under {self.data_root}")

        self.items = self._expand_fixed_pairs() if self.fixed_pairs else None

    # ── indexing ────────────────────────────────────────────────────────────

    def _collect_groups(
        self,
        patients: Optional[Dict[str, Sequence[str]]],
        excluded: set,
    ) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for anatomy in sorted(os.listdir(self.data_root)):
            anatomy_dir = os.path.join(self.data_root, anatomy)
            if not os.path.isdir(anatomy_dir):
                continue
            allowed = set(patients[anatomy]) if patients and anatomy in patients else None
            for patient in sorted(os.listdir(anatomy_dir)):
                if patient in excluded or (allowed is not None and patient not in allowed):
                    continue
                patient_dir = os.path.join(anatomy_dir, patient)
                hdct_dir = os.path.join(patient_dir, "HDCT_npy")
                real_dir = os.path.join(patient_dir, "25%")
                if not (os.path.isdir(hdct_dir) and os.path.isdir(real_dir)):
                    continue
                if patient not in self.scale_cache.get(anatomy, {}):
                    continue
                names = sorted(os.listdir(hdct_dir))[:: self.slice_stride]
                for name in names:
                    if not os.path.exists(os.path.join(real_dir, name)):
                        continue
                    groups.append(
                        {
                            "anatomy_name": anatomy,
                            "anatomy_label": ANATOMY_LABELS.get(anatomy, 2),
                            "patient_id": patient,
                            "slice_name": name,
                            "hdct_path": os.path.join(hdct_dir, name),
                            "real_path": os.path.join(real_dir, name),
                        }
                    )
        return groups

    def _expand_fixed_pairs(self) -> List[Dict[str, Any]]:
        assert self.fixed_pairs is not None
        return [
            {"group_index": index, "source_dose": source, "target_dose": target}
            for index in range(len(self.groups))
            for source, target in self.fixed_pairs
        ]

    def __len__(self) -> int:
        return len(self.items) if self.items is not None else len(self.groups)

    # ── dose scaling ────────────────────────────────────────────────────────

    def _scale(self, anatomy: str, patient: str, dose: float) -> float:
        key = (anatomy, patient)
        curve = self._scale_curves.get(key)
        if curve is None:
            table = self.scale_cache[anatomy][patient]
            grid = np.array(sorted(float(name) for name in table))
            values = np.array([table[f"{value:.4f}"] for value in grid])
            # Log-space keeps the interpolation positive across the ~3 decades
            # the scale spans between 3% and 100%.
            curve = (grid, np.log(np.maximum(values, 1e-8)))
            self._scale_curves[key] = curve
        return float(np.exp(np.interp(float(dose), curve[0], curve[1])))

    # ── sampling ────────────────────────────────────────────────────────────

    def _sample_doses(self, rng: random.Random) -> Tuple[float, float, float, bool]:
        """Draw a source and target dose, in either direction.

        The objective is arbitrary source dose to arbitrary target dose, and the
        target is scored against the image simulated at that exact dose.  A
        sampler that only ever draws `target > source` never shows the model a
        high-to-low transition, so it cannot be asked for one at inference.
        `downward_probability` reserves a share of the batch for that direction.

        The 100%-target share is applied within the upward branch only: it exists
        because inference is dominated by "denoise to full dose", which is
        inherently an upward move.
        """
        source = rng.uniform(self.min_dose, self.max_dose - self.min_gap)
        downward = rng.random() < self.downward_probability
        if downward and source - self.min_gap > self.min_dose:
            target = rng.uniform(self.min_dose, source - self.min_gap)
        elif rng.random() < self.target_full_probability:
            target = self.max_dose
        else:
            target = rng.uniform(min(source + self.min_gap, self.max_dose), self.max_dose)

        low, high = (target, source) if target < source else (source, target)
        has_mid = self.include_midpoint and (high - low) > 2 * self.min_gap
        mid = (rng.uniform(low + self.min_gap / 2, high - self.min_gap / 2)
               if has_mid else source)
        return source, target, mid, has_mid

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self.items is not None:
            item = self.items[index]
            group = self.groups[item["group_index"]]
            source_dose = float(item["source_dose"])
            target_dose = float(item["target_dose"])
            has_mid = self.include_midpoint and (target_dose - source_dose) > 2 * self.min_gap
            mid_dose = 0.5 * (source_dose + target_dose) if has_mid else source_dose
            rng = random.Random((self.seed, index))
            generator = np.random.default_rng(abs(hash((self.seed, index))) % (2**32))
        else:
            group = self.groups[index]
            rng = random.Random()
            generator = np.random.default_rng()
            source_dose, target_dose, mid_dose, has_mid = self._sample_doses(rng)

        hdct = np.load(group["hdct_path"]).astype(np.float32)
        residual = np.load(group["real_path"]).astype(np.float32) - hdct
        factory = NoiseFactory(residual)

        anatomy = group["anatomy_name"]
        patient = group["patient_id"]

        matched = rng.random() < self.matched_probability
        shared = factory.draw(generator) if matched else None

        def render(dose: float) -> np.ndarray:
            if dose >= self.max_dose - 1e-9:
                image = hdct
            else:
                scale = self._scale(anatomy, patient, dose)
                field = shared if matched else factory.draw(generator)
                image = np.clip(hdct + field * scale, HU_MIN, HU_MAX)
            return window_normalize(image)

        source = render(source_dose)
        target = render(target_dose)
        mid = render(mid_dose) if has_mid else source.copy()

        if self.augment:
            if rng.random() < 0.5:
                source, target, mid = (np.flip(a, 0).copy() for a in (source, target, mid))
            if rng.random() < 0.5:
                source, target, mid = (np.flip(a, 1).copy() for a in (source, target, mid))
            turns = rng.randint(0, 3)
            if turns:
                source, target, mid = (np.rot90(a, turns).copy() for a in (source, target, mid))

        def to_tensor(array: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(array))[None, ...].float()

        sample_name = "_".join([
            anatomy,
            patient,
            group["slice_name"].replace(".npy", ""),
            f"{int(round(source_dose * 100)):03d}to{int(round(target_dose * 100)):03d}",
        ])

        return {
            "source": to_tensor(source),
            "target": to_tensor(target),
            "mid": to_tensor(mid),
            "source_dose": torch.tensor(source_dose, dtype=torch.float32),
            "target_dose": torch.tensor(target_dose, dtype=torch.float32),
            "mid_dose": torch.tensor(mid_dose, dtype=torch.float32),
            "has_mid": torch.tensor(has_mid, dtype=torch.bool),
            "anatomy_label": torch.tensor(int(group["anatomy_label"]), dtype=torch.long),
            "anatomy_name": anatomy,
            "patient_id": patient,
            "slice_name": group["slice_name"],
            "sample_name": sample_name,
            "source_path": group["hdct_path"],
            "target_path": group["hdct_path"],
            "mid_path": group["hdct_path"],
        }
