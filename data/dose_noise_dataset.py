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

# The pipeline samples an interior dose between source and target and needs the
# image at *that* dose.  It cannot call `_scale` -- it has no patient identity --
# so the amplitude curve travels with the batch and is interpolated on the GPU.
#
# The curve is carried on the scale cache's OWN 15 dose knots, in log space,
# because that is exactly how `_scale` interpolates.  Reproducing its knots and
# its space makes the GPU-side lookup agree with it to float precision.  A
# resampled uniform grid does not: `_scale` is log-linear between knots, i.e.
# piecewise-exponential with a kink at each one, so linear interpolation across
# a kink converges only as O(h) -- measured 6.4% worst-case error at 64 points
# and still 1.0% at 512.  All 90 patients in the cache share these knots.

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


class StoredLadderInterpolator:
    """Form an image at any dose by blending the two stored levels around it.

    Measured against the archive's own trend -- blending its 30% and 40% to
    predict its stored 35% -- this reproduces the stored level to 0.9% on
    abdomen and 2.4% on chest, over a 10pp gap.  Over the 5pp gaps the ladder
    actually provides it is tighter still.

    Two properties make it accurate here, and both are specific to this archive:

      * All 20 doses of a slice share ONE noise realisation, rescaled (measured
        cross-dose correlation 0.98-0.999).  Blending them therefore interpolates
        the noise AMPLITUDE rather than averaging two independent fields.  With
        independent noise the blend would partially cancel and land at roughly
        0.73x the intended level -- a "36%" label on what is really a ~44% image.
      * The two levels come from the patient's own scan, so the result inherits
        that patient's exact noise amplitude.  Synthesising from the clean scan
        instead uses a population-mean amplitude curve, and per-patient
        deviation from that mean is large: measured synth/stored ratios of 0.788
        (L014), 0.904 (L006) and 1.882 (C004 at 60%).

    The cost is that the noise realisation is whatever the archive stored, so
    this mode cannot produce independent draws, and it needs the full ladder on
    disk rather than two columns.
    """

    def __init__(self, patient_dir: str, slice_name: str) -> None:
        self.patient_dir = patient_dir
        self.slice_name = slice_name
        levels = []
        for entry in os.listdir(patient_dir):
            if not entry.endswith("%"):
                continue
            try:
                value = float(entry[:-1]) / 100.0
            except ValueError:
                continue
            if os.path.exists(os.path.join(patient_dir, entry, slice_name)):
                levels.append((round(value, 6), entry))
        self.levels = sorted(levels)
        self.doses = [value for value, _ in self.levels]
        self._cache: Dict[str, np.ndarray] = {}

    def _load(self, folder: str) -> np.ndarray:
        if folder not in self._cache:
            self._cache[folder] = np.load(
                os.path.join(self.patient_dir, folder, self.slice_name)
            ).astype(np.float32)
        return self._cache[folder]

    def available(self) -> bool:
        return len(self.levels) >= 2

    def bounds(self) -> Tuple[float, float]:
        return self.doses[0], self.doses[-1]

    def render(self, dose: float) -> np.ndarray:
        """Linear blend of the bracketing stored levels, weighted by dose.

        Linear rather than log-space: the quantity being interpolated is the
        image, and two images sharing a noise realisation combine linearly in
        amplitude.  The residual error is the curvature of the amplitude curve
        across the gap, which the measurement above bounds at ~1-2%.

        Weighting by AMPLITUDE instead of by dose was tried and rejected.  The
        reasoning was sound -- amplitude is convex in dose, so a dose-fraction
        weight should overshoot -- but it does not survive measurement on the
        real archive.  Predicting a stored level from its two neighbours across
        a 10pp gap, the share landing within 1% of the stored truth was 64.7%
        weighting by dose, 60.6% weighting by the scale cache, and 41.2%
        weighting by the ladder's own measured endpoint amplitudes.  All three
        share a p95 error near 21%, which says the blend weight is a
        second-order effect here and something else -- clip-floor behaviour, and
        the realisation not being perfectly shared across a wide gap -- sets the
        error.  Over the 5pp gaps the ladder actually provides, the curvature
        term is about 4x smaller again, so the choice matters even less.
        """
        dose = float(np.clip(dose, self.doses[0], self.doses[-1]))
        index = int(np.searchsorted(self.doses, dose, side="left"))
        if index < len(self.doses) and abs(self.doses[index] - dose) < 1e-9:
            return self._load(self.levels[index][1])
        high = min(max(index, 1), len(self.doses) - 1)
        low = high - 1
        low_dose, high_dose = self.doses[low], self.doses[high]
        alpha = (dose - low_dose) / max(high_dose - low_dose, 1e-9)
        return ((1.0 - alpha) * self._load(self.levels[low][1])
                + alpha * self._load(self.levels[high][1])).astype(np.float32)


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
        render_mode: str = "synthesize",
        downward_probability: float = 0.25,
        low_dose_probability: float = 0.5,
        low_dose_threshold: float = 0.5,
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
        # "synthesize": build every dose from the clean scan plus calibrated
        #   noise.  Continuous, supports independent realisations, needs only two
        #   columns on disk, but uses a population-mean amplitude curve.
        # "interpolate": blend the two stored levels bracketing the dose.  Also
        #   continuous, and patient-exact in amplitude, at the cost of the full
        #   ladder on disk and the archive's shared realisation.
        self.render_mode = str(render_mode)
        self.downward_probability = float(downward_probability)
        # Share of items whose SOURCE dose falls below `low_dose_threshold`, and
        # where that threshold sits.  0.5 / 0.5 reproduces the uniform sampler
        # exactly; raising the probability concentrates training where the model
        # actually earns its keep.  Clamped because a probability outside [0, 1]
        # or a threshold outside the dose range would silently produce a
        # degenerate or empty interval rather than an error.
        self.low_dose_probability = min(max(float(low_dose_probability), 0.0), 1.0)
        self.low_dose_threshold = min(max(float(low_dose_threshold),
                                          float(min_dose)), float(max_dose))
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
        knot_sets = {
            tuple(sorted(float(name) for name in table))
            for anatomy in self.scale_cache.values()
            for table in anatomy.values()
        }
        if len(knot_sets) != 1:
            raise RuntimeError(
                f"The scale cache uses {len(knot_sets)} different dose-knot sets. "
                "The amplitude curve is carried on shared knots, so they must agree.")
        self.amp_grid = np.array(sorted(knot_sets.pop()), dtype=np.float32)
        self._amp_curves: Dict[Tuple[str, str], np.ndarray] = {}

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
                            "patient_dir": patient_dir,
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

    def _amplitude_curve(self, anatomy: str, patient: str) -> np.ndarray:
        """Log noise amplitude on `amp_grid`, i.e. exactly what `_scale` reads.

        Log space, and the cache's own knots, so the pipeline's GPU-side lookup
        is the same function as `_scale` rather than an approximation of it.  The
        full-dose discontinuity is not baked in here -- `render` returns the
        clean scan verbatim at `max_dose` while the cache still carries a fitted
        0.0108 knot there -- because a log curve cannot express the zero.  The
        pipeline applies that rule when it evaluates the curve.
        """
        key = (anatomy, patient)
        curve = self._amp_curves.get(key)
        if curve is None:
            table = self.scale_cache[anatomy][patient]
            curve = np.log(np.maximum(
                np.array([table[f"{dose:.4f}"] for dose in self.amp_grid]), 1e-8)
            ).astype(np.float32)
            self._amp_curves[key] = curve
        return curve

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

        Source doses are split across a threshold rather than drawn uniformly,
        because uniform sampling spends half the batch above 50% dose where the
        model has almost nothing to contribute -- measured gain at 88% is
        +0.09 dB against the identity baseline, and at 95% it is negative.  The
        low-dose half is where both the clinical value and every measurable gain
        live (+7.5 dB at 7%).  `low_dose_probability` is the share of items whose
        SOURCE falls below `low_dose_threshold`; 0.5 reproduces the uniform
        behaviour exactly, since (0.5 - 0.05) / (0.95 - 0.05) is already 0.5.
        """
        low_cap = min(self.low_dose_threshold, self.max_dose - self.min_gap)
        if low_cap <= self.min_dose:
            source = rng.uniform(self.min_dose, self.max_dose - self.min_gap)
        elif rng.random() < self.low_dose_probability:
            source = rng.uniform(self.min_dose, low_cap)
        else:
            source = rng.uniform(low_cap, self.max_dose - self.min_gap)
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

        ladder = None
        if self.render_mode == "interpolate":
            ladder = StoredLadderInterpolator(group["patient_dir"], group["slice_name"])
            if not ladder.available():
                ladder = None   # fall back rather than fail on a sparse patient

        matched = rng.random() < self.matched_probability
        # Only synthesize-matched needs a single field drawn up front; the ladder
        # carries its own shared realisation, and unmatched items draw per dose.
        shared = factory.draw(generator) if (matched and ladder is None) else None

        def render(dose: float) -> np.ndarray:
            if ladder is not None:
                image = ladder.render(dose)
                if not matched:
                    # The archive stores ONE realisation rescaled across every
                    # dose, so the ladder alone can only ever produce matched
                    # items -- `matched_probability` was silently ignored here,
                    # and an interpolate run trained 100% on the shared
                    # realisation that makes dose transfer a closed-form
                    # shrinkage.  Replacing the residual with a fresh field of
                    # the same magnitude keeps the ladder's patient-exact
                    # amplitude while breaking the realisation.
                    residual = image - hdct
                    sigma = float(residual.std())
                    field = factory.draw(generator)
                    field_sigma = float(field.std())
                    if sigma > 0.0 and field_sigma > 0.0:
                        image = np.clip(hdct + field * (sigma / field_sigma),
                                        HU_MIN, HU_MAX)
                return window_normalize(image)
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

        # The pipeline supervises its velocity field at a state *inside* each
        # dose interval.  That state is rendered here, at its own dose and by the
        # same `render` the endpoints came from, rather than being blended from
        # the endpoints downstream.  Blending is exact only when the endpoints
        # share a noise realisation: independent fields combine in quadrature,
        # so a blend lands as little as 0.71x its labelled noise level, and it is
        # correlated with the target the model is being asked to predict, which
        # leaks part of the answer into the model's own input.
        #
        # Only the intervals actually used are rendered.  The pipeline evaluates
        # both the direct and the split path for the whole batch and then selects
        # per sample with `has_mid`, so the unused side is masked away and its
        # placeholder never reaches a loss.
        def interior_between(low: float, high: float) -> Tuple[np.ndarray, float]:
            lower, upper = (low, high) if low <= high else (high, low)
            dose = rng.uniform(lower, upper)
            return render(dose), dose

        if has_mid:
            interior_low, interior_low_dose = interior_between(source_dose, mid_dose)
            interior_high, interior_high_dose = interior_between(mid_dose, target_dose)
            interior_direct, interior_direct_dose = source.copy(), source_dose
        else:
            interior_direct, interior_direct_dose = interior_between(source_dose, target_dose)
            interior_low, interior_low_dose = source.copy(), source_dose
            interior_high, interior_high_dose = source.copy(), source_dose

        frames = [source, target, mid, interior_direct, interior_low, interior_high]
        if self.augment:
            if rng.random() < 0.5:
                frames = [np.flip(a, 0).copy() for a in frames]
            if rng.random() < 0.5:
                frames = [np.flip(a, 1).copy() for a in frames]
            turns = rng.randint(0, 3)
            if turns:
                frames = [np.rot90(a, turns).copy() for a in frames]
        source, target, mid, interior_direct, interior_low, interior_high = frames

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
            "interior_direct": to_tensor(interior_direct),
            "interior_low": to_tensor(interior_low),
            "interior_high": to_tensor(interior_high),
            "interior_direct_dose": torch.tensor(interior_direct_dose, dtype=torch.float32),
            "interior_low_dose": torch.tensor(interior_low_dose, dtype=torch.float32),
            "interior_high_dose": torch.tensor(interior_high_dose, dtype=torch.float32),
            # The pipeline samples an interior dose of its own and has to build
            # the image there.  Blending source and target by the dose fraction
            # is wrong because amplitude is convex in dose: at source 5% and
            # target 100%, the half-way blend carries the noise of a real 19.6%
            # image while being labelled 52.5%.  This curve lets the pipeline
            # blend by amplitude instead, so the interior state matches its own
            # dose label.
            "amp_grid": torch.from_numpy(self.amp_grid.copy()),
            "amp_curve": torch.from_numpy(
                self._amplitude_curve(anatomy, patient).copy()),
            "anatomy_label": torch.tensor(int(group["anatomy_label"]), dtype=torch.long),
            "anatomy_name": anatomy,
            "patient_id": patient,
            "slice_name": group["slice_name"],
            "sample_name": sample_name,
            "source_path": group["hdct_path"],
            "target_path": group["hdct_path"],
            "mid_path": group["hdct_path"],
        }
