"""Noise-insertion dose simulation calibrated against the training archive.

WHY THIS MODULE EXISTS
----------------------
`mayo_dataset_2020_Simulated` (the archive the dose-flow model was trained on)
and `LDCT_Simulated_Test_InDomain` (the archive it was evaluated on) were built
by two different simulators and do not describe the same physics:

  * the training archive is a *noise-insertion* dataset -- dose 100% is the
    HDCT scan exactly (residual sigma ~5e-5 in window units), and every lower
    dose is the real 25% LDCT noise residual rescaled;
  * the test archive comes from `simulation_overall_dataset.py`, an *absolute*
    forward model whose docstring states plainly that "real full-dose CT is not
    noiseless", so its 100% still carries quantum noise.

Measured on the same patient and the same slices (L248), the test archive is
2.7x noisier at 66% and 0.6x at 3% than the training archive's own law.  A model
trained on one and scored on the other is measured out of distribution.

WHAT WAS MEASURED
-----------------
Two properties of the training archive, both verified directly:

  1. The noise texture at every dose is the real 25% residual rescaled.  The
     radial NPS of an archive residual and of the rescaled 25% residual agree to
     a correlation of 1.0000.
  2. The *same realization* is reused across all 20 doses of a slice --
     cross-dose residual correlation is 0.98-0.999.  So the archive's dose map
     is deterministic:  x_t = lam * x_s + (1 - lam) * HDCT.

Property 2 makes dose-to-dose transfer very nearly closed-form, which is why the
reported PSNR reaches 46-56 dB.  `synthesize_independent` exists to break it: it
draws a fresh realization with the same radial NPS and the same spatial
non-stationarity, so the task becomes genuine denoising.  Use MODE_MATCHED to
reproduce training statistics exactly, MODE_INDEPENDENT to measure honestly.

AMPLITUDE CURVE
---------------
`G_CURVE` is sigma(dose) / sigma(real 25%) measured in HU on 12 patients per
anatomy, 10 slices each.  Its *shape* is near-identical across patients (the
per-dose spread is a flat 26% for abdomen and 16% for lungs, i.e. entirely a
per-patient amplitude offset rather than a shape difference), so a per-anatomy
mean curve reproduces the archive to within the patient-to-patient variation
that the archive already contains.

The 0.25 entry is the real LDCT anchor and sits off the simulated trend; it is
excluded when interpolating so the continuous curve stays smooth.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter

HU_MIN, HU_MAX = -1024.0, 3071.0
# Dose of the real acquired LDCT scan, per anatomy.  The AAPM/Mayo 2020
# LDCT-and-Projection-data collection acquired chest at 10% of routine dose and
# abdomen at 25%; `simulation_overall_dataset.py` hardcodes 0.25 for both.
#
# This is not a labelling detail.  The archive's simulator fits its per-patient
# physics by matching its own simulated anchor level to the real scan, so for
# chest it matched a 10%-dose scan while calling it 25%.  That inflates the
# inferred detector noise and distorts the whole fitted curve, not merely its
# scale -- the archive's chest curve falls to 0.0128 by 88% dose where the
# abdomen curve, fitted against a correct anchor, is still at 0.1378.
#
# It also explains an observation previously misattributed to anatomy: chest
# measured ~6x noisier than abdomen at matched dose, which is partly the
# mislabelling rather than lung attenuation.
MODE_MATCHED = "matched"
MODE_INDEPENDENT = "independent"

ANCHOR_DOSE: Dict[str, float] = {
    "abdomen": 0.25,
    "lungs": 0.10,
}

# Backwards-compatible default for callers that predate the split.
REAL_LDCT_DOSE = ANCHOR_DOSE["abdomen"]

# sigma(dose) / sigma(anchor scan), measured in HU on the training archive.
#
# Only the abdomen curve is used, for BOTH anatomies.  It is the one whose
# anchor assumption was correct, so it is the only trustworthy estimate of the
# scanner's noise-versus-dose shape; the chest curve is a fit to a false
# premise.  Chest and abdomen come from the same scanner and reconstruction, so
# sharing the shape and changing only the anchor is the smaller assumption.
SHAPE_DOSES: Tuple[float, ...] = (
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
SHAPE_VALUES: Tuple[float, ...] = (
    2.0459, 1.4584, 1.1951, 1.0370, 1.0000, 0.8086, 0.7113, 0.6294, 0.5586, 0.4959,
    0.4394, 0.3876, 0.3393, 0.2936, 0.2498, 0.2070, 0.1643, 0.1202, 0.0721, 0.0108)

_INTERPOLATORS: Dict[str, PchipInterpolator] = {}


def _shape() -> PchipInterpolator:
    """Monotone interpolator of the shared noise shape, in log-amplitude space.

    The 0.25 knot is dropped because that level is the real acquisition copied
    in rather than a simulated one, so it sits off the trend its neighbours
    define.  Log space keeps the curve positive across the four decades it
    spans between 5% and 100%.
    """
    if "shape" not in _INTERPOLATORS:
        kept = [(d, g) for d, g in zip(SHAPE_DOSES, SHAPE_VALUES)
                if abs(d - 0.25) > 1e-9]
        grid = np.array([d for d, _ in kept], dtype=np.float64)
        values = np.log(np.array([g for _, g in kept], dtype=np.float64))
        _INTERPOLATORS["shape"] = PchipInterpolator(grid, values, extrapolate=True)
    return _INTERPOLATORS["shape"]


def anchor_dose(anatomy: str) -> float:
    if anatomy not in ANCHOR_DOSE:
        raise KeyError(f"No anchor dose registered for anatomy {anatomy!r}")
    return ANCHOR_DOSE[anatomy]


def amplitude(dose: float, anatomy: str) -> float:
    """Noise amplitude at `dose`, relative to this anatomy's real anchor scan.

    Dividing the shared shape by its value at the anatomy's own anchor is what
    re-anchors it: the result is 1.0 at the anchor dose by construction, which
    is the statement that the generated image at that dose *is* the real scan.
    """
    anchor = anchor_dose(anatomy)
    # Normalise by the anchor's *tabulated* value, not by the interpolator
    # evaluated there.  The 0.25 knot is excluded from the interpolator on
    # purpose -- it is the real acquisition and sits off the simulated trend --
    # so shape(0.25) returns the interpolated ~0.914 rather than the 1.0 that
    # SHAPE_VALUES defines.  Dividing by the interpolated value inflated every
    # abdomen amplitude by ~9%: at dose 30% the pipeline produced 0.8846 where
    # the archive measures 0.767.  Lungs anchor at 0.10, a genuine simulated
    # knot, so that case was already correct either way.
    lookup = {round(d, 6): v for d, v in zip(SHAPE_DOSES, SHAPE_VALUES)}
    denominator = lookup.get(round(anchor, 6))
    if denominator is None:
        denominator = float(np.exp(_shape()(anchor)))
    return float(np.exp(_shape()(float(dose))) / denominator)


def local_sigma(residual: np.ndarray, window: int = 33) -> np.ndarray:
    """Smoothed local standard deviation map.

    CT noise is strongly non-stationary -- it is far heavier through the dense
    centre of the body than at the periphery.  Capturing that in a slowly
    varying envelope lets `synthesize_independent` reimpose it after generating
    a stationary field.
    """
    mean = uniform_filter(residual, window)
    variance = uniform_filter(residual * residual, window) - mean * mean
    return np.sqrt(np.clip(variance, 1e-12, None))


def synthesize_independent(
    residual: np.ndarray,
    rng: np.random.Generator,
    window: int = 33,
) -> np.ndarray:
    """A fresh noise field with the same NPS and non-stationarity as `residual`.

    The residual is whitened by its own local-sigma envelope, the whitened field
    is phase-randomized (which preserves the power spectrum exactly while
    destroying the realization), and the envelope is reimposed.  The result is
    uncorrelated with the input -- measured |corr| < 0.01 -- while matching its
    radial NPS to 0.93-0.98 and its local-sigma map to 0.99.
    """
    envelope = local_sigma(residual, window)
    whitened = residual / envelope

    magnitude = np.abs(np.fft.fft2(whitened))
    white = np.fft.fft2(rng.standard_normal(residual.shape))
    phase = white / np.maximum(np.abs(white), 1e-12)
    field = np.real(np.fft.ifft2(magnitude * phase))

    scale = float(whitened.std()) / max(float(field.std()), 1e-12)
    return field * scale * envelope


def solve_preclip_scale(
    hdct: np.ndarray,
    residual: np.ndarray,
    target_ratio: float,
    iterations: int = 24,
) -> float:
    """Pre-clip scale whose *post-clip* sigma ratio equals `target_ratio`.

    Images are stored clipped to [HU_MIN, HU_MAX], and for lungs that clip is
    not cosmetic -- 22% of pixels sit on the -1024 floor at 5% dose.  Scaling
    the residual by the measured ratio and then clipping therefore lands short
    of the archive.  The post-clip sigma is monotone in the pre-clip scale, so a
    bisection recovers the scale that actually reproduces it.
    """
    reference = float(np.std(np.clip(hdct + residual, HU_MIN, HU_MAX) - hdct))
    if reference <= 0.0:
        return target_ratio
    target = target_ratio * reference

    def post_clip_sigma(scale: float) -> float:
        return float(np.std(np.clip(hdct + residual * scale, HU_MIN, HU_MAX) - hdct))

    low, high = 0.0, max(4.0 * target_ratio, 1.0)
    while post_clip_sigma(high) < target and high < 1e4:
        high *= 2.0
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if post_clip_sigma(middle) < target:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def make_dose_image(
    hdct: np.ndarray,
    residual: np.ndarray,
    scale: float,
    *,
    mode: str = MODE_INDEPENDENT,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """One simulated slice at a dose whose pre-clip scale is `scale`.

    MODE_MATCHED reuses `residual` itself, reproducing the training archive's
    correlated-across-dose behaviour.  MODE_INDEPENDENT draws a fresh field, so
    two doses of the same slice no longer share a realization.
    """
    if mode == MODE_MATCHED:
        noise = residual
    elif mode == MODE_INDEPENDENT:
        if rng is None:
            raise ValueError("MODE_INDEPENDENT requires an rng")
        noise = synthesize_independent(residual, rng)
    else:
        raise ValueError(f"Unknown mode {mode!r}")
    return np.clip(hdct + noise * scale, HU_MIN, HU_MAX).astype(np.float32)
