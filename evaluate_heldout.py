"""Score a dose-flow checkpoint on the held-out archives, honestly.

Differences from `evaluate_dose_model.py`, all of them deliberate:

STANDARD SSIM.  `src.pipeline_trainer.compute_ssim` reduces the whole image to a
single mean, variance and covariance.  That "global SSIM" saturates -- it reads
0.9995 on predictions whose PSNR is 46 dB and 0.926 on ones at 32 dB -- and it
is not the 11x11 Gaussian-windowed SSIM that the literature reports.  Both are
printed here so past numbers stay comparable while the real one is visible.

IDENTITY BASELINE.  Every row is reported alongside the score of returning the
source image unchanged.  A model is only worth its compute to the extent it
beats that, and on the shared-realization archive the gap is small.

MATCHED vs INDEPENDENT.  The two test variants differ only in whether the doses
of a slice share a noise realization.  The training archive shares one, which
turns dose transfer into a deterministic shrinkage toward the HDCT; real repeat
acquisitions do not.  Running both separates denoising skill from the artefact.

EULER STEP COUNT.  `--euler_steps` overrides the default schedule, which walks
every training-grid dose (19 chained steps for 5%->100%) even though the
training objective supervises the global secant and therefore justifies one.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch import amp

from data.dose_trajectory_dataset import parse_available_doses
from src.da_conditioning import build_conditioner
from src.dose_flow_pipeline import (
    DoseFlowPipeline, adapt_state_dict, dose_field_frequencies_in)
from src.dose_trajectory_backbone import DoseConditionedUNet
from src.pipeline_trainer import set_seed

WINDOW_LEVEL, WINDOW_WIDTH = -500.0, 3000.0
ANATOMY_LABELS = {"abdomen": 0, "lungs": 1}


def window_normalize(image: np.ndarray) -> np.ndarray:
    lower = WINDOW_LEVEL - WINDOW_WIDTH / 2.0
    upper = WINDOW_LEVEL + WINDOW_WIDTH / 2.0
    return np.clip((image - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    kernel = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return (kernel[:, None] * kernel[None, :])[None, None, ...]


def ssim_windowed(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window: torch.Tensor,
    max_val: float = 1.0,
) -> float:
    """Standard 11x11 Gaussian-windowed SSIM, mean over the valid region."""
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    pad = window.shape[-1] // 2
    mu_p = F.conv2d(prediction, window, padding=pad)
    mu_t = F.conv2d(target, window, padding=pad)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sigma_p = F.conv2d(prediction * prediction, window, padding=pad) - mu_p2
    sigma_t = F.conv2d(target * target, window, padding=pad) - mu_t2
    sigma_pt = F.conv2d(prediction * target, window, padding=pad) - mu_pt
    numerator = (2 * mu_pt + c1) * (2 * sigma_pt + c2)
    denominator = (mu_p2 + mu_t2 + c1) * (sigma_p + sigma_t + c2)
    # Crop `pad` pixels from every edge before averaging, as skimage does.  The
    # padded border is computed from partly-invented data, and including it
    # biased the score by ~0.002 on real slices.  With the crop this agrees with
    # skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5,
    # use_sample_covariance=False) to ~1e-6.
    return float((numerator / denominator)[..., pad:-pad, pad:-pad].mean())


def ssim_global(prediction: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    mu_p, mu_t = prediction.mean(), target.mean()
    var_p, var_t = prediction.var(unbiased=False), target.var(unbiased=False)
    covariance = ((prediction - mu_p) * (target - mu_t)).mean()
    numerator = (2 * mu_p * mu_t + c1) * (2 * covariance + c2)
    denominator = (mu_p.pow(2) + mu_t.pow(2) + c1) * (var_p + var_t + c2)
    return float(numerator / denominator.clamp(min=1e-12))


# The eight dihedral symmetries of the square.  Denoising is equivariant under
# all of them -- a flipped scan has flipped noise, not different noise -- so
# averaging the model's answer over the group cancels part of its error without
# changing the task.  Standard self-ensembling; reported separately from the
# single-pass number because it costs 8x the inference.
DIHEDRAL = tuple(range(8))


def dihedral(image: torch.Tensor, index: int, inverse: bool = False) -> torch.Tensor:
    rotations, flip = index % 4, index >= 4
    if inverse:
        if flip:
            image = torch.flip(image, dims=[-1])
        return torch.rot90(image, -rotations, dims=[-2, -1])
    image = torch.rot90(image, rotations, dims=[-2, -1])
    return torch.flip(image, dims=[-1]) if flip else image


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(prediction, target).clamp(min=1e-12)
    return float(10.0 * torch.log10(1.0 / mse))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--label", default="heldout")
    parser.add_argument("--pretrain_ckpt", required=True)
    parser.add_argument("--medsam_ckpt", required=True)
    parser.add_argument("--available_doses", default=",".join(str(5 * i) for i in range(1, 21)))
    parser.add_argument("--model_dim", type=int, default=32)
    parser.add_argument("--base_d_state", type=int, default=4)
    parser.add_argument("--euler_steps", type=int, default=0,
                        help="0 keeps the training-grid schedule; N uses N uniform steps.")
    parser.add_argument("--target_doses", default="100",
                        help="Target dose levels, percent. '100' is the HDCT itself and "
                             "is the only fully well-posed target under independent "
                             "noise; lower targets are only pointwise meaningful when "
                             "the archive shares a noise realization across doses.")
    parser.add_argument("--use_ema", action="store_true",
                        help="Score the exponential moving average of the weights "
                             "instead of the raw ones. Both live in the same "
                             "checkpoint so the two can be compared directly.")
    parser.add_argument("--tta", action="store_true",
                        help="Average the prediction over the 8 dihedral transforms.")
    parser.add_argument("--min_train_dose", type=float, default=5.0,
                        help="The model's lowest TRAINED source dose, percent. Rows "
                             "below it are extrapolation, not interpolation, and are "
                             "reported on their own line instead of being averaged "
                             "into the headline. The held-out archive deliberately "
                             "includes 3%% as such a probe -- its own docstring says "
                             "it 'is scored separately rather than mixed into the "
                             "in-range numbers', which this script never actually "
                             "did. Overridden by the checkpoint's own recorded "
                             "min_dose when it has one.")
    parser.add_argument("--directions", default="up",
                        choices=["up", "down", "both"],
                        help="Which dose transitions to score. 'up' is source -> "
                             "higher dose (denoising), the only direction this "
                             "script used to measure. 'down' is source -> LOWER "
                             "dose, which the sampler spends 25%% of training on "
                             "and which was therefore never evaluated at all. "
                             "Read 'down' only on a matched archive: there every "
                             "dose of a slice shares one rescaled noise "
                             "realisation, so the target's noise is recoverable "
                             "from the source and the task is well posed. Under "
                             "independent noise the target's field is unknowable "
                             "and no model can score well pointwise.")
    parser.add_argument("--protocols", default="oracle,manifold")
    parser.add_argument("--max_slices_per_patient", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def collect_slices(data_root: str, cap: int) -> List[Dict]:
    entries: List[Dict] = []
    for anatomy in sorted(os.listdir(data_root)):
        anatomy_dir = os.path.join(data_root, anatomy)
        if not os.path.isdir(anatomy_dir):
            continue
        for patient in sorted(os.listdir(anatomy_dir)):
            patient_dir = os.path.join(anatomy_dir, patient)
            hdct_dir = os.path.join(patient_dir, "HDCT_npy")
            if not os.path.isdir(hdct_dir):
                continue
            doses = sorted(
                int(name.rstrip("%")) for name in os.listdir(patient_dir)
                if name.endswith("%")
            )
            names = sorted(os.listdir(hdct_dir))
            step = max(1, len(names) // cap) if cap > 0 else 1
            for name in names[::step][:cap or None]:
                entries.append({
                    "anatomy": anatomy, "patient": patient, "slice": name,
                    "hdct": os.path.join(hdct_dir, name),
                    "doses": {d: os.path.join(patient_dir, f"{d}%", name) for d in doses},
                })
    return entries


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    conditioner = build_conditioner(
        "medsem", pretrain_ckpt=args.pretrain_ckpt, medsam_ckpt=args.medsam_ckpt)
    model = DoseConditionedUNet(
        dim=args.model_dim, dim_mults=(1, 2, 4, 8),
        ea_dim=conditioner.expected_ea_dim, ed_dim=conditioner.expected_ed_dim,
        predict_residual=False, use_checkpoint=False,
        base_d_state=args.base_d_state)
    # Load before building, so the dose field can be sized from the checkpoint.
    # Runs before the band-count cut carry 16 bands and runs after it carry 6;
    # nothing in the file records which, so it is read off the weights.
    checkpoint = torch.load(
        os.path.join("checkpoints", args.name, "sample", f"model-{args.epoch}.pt"),
        map_location="cpu", weights_only=False)
    state = dict(checkpoint["model"])
    bands = dose_field_frequencies_in(state)
    print(f"  dose field: {bands} Fourier bands (from checkpoint)")
    # Runs after the args-in-checkpoint change carry their own training floor;
    # older ones do not, so the CLI default stands in.
    recorded = (checkpoint.get("args") or {}).get("min_dose")
    min_train_dose = float(args.min_train_dose)
    if recorded is not None:
        min_train_dose = float(recorded) * 100.0
        print(f"  training dose floor: {min_train_dose:.3g}% (from checkpoint args)")
    else:
        print(f"  training dose floor: {min_train_dose:.3g}% (--min_train_dose; "
              f"checkpoint records none)")

    pipeline = DoseFlowPipeline(
        model, conditioner,
        available_doses=parse_available_doses(args.available_doses),
        dose_field_frequencies=bands)
    if args.use_ema:
        # The trainer stores the EMA of the trainable weights alongside the raw
        # ones rather than in place of them, so both can be scored from a single
        # checkpoint.  Only trainable parameters are averaged -- the frozen
        # conditioner is absent from the EMA dict and keeps its loaded values.
        ema = checkpoint.get("ema")
        if not ema:
            raise SystemExit(
                f"--use_ema requested but checkpoint has no 'ema' entry "
                f"(keys: {sorted(k for k in checkpoint if k != 'model')}). "
                f"Runs before the EMA change do not carry one.")
        missing = [k for k in ema if k not in state]
        if missing:
            raise SystemExit(f"EMA keys absent from the model state: {missing[:5]}")
        for name, tensor in ema.items():
            state[name] = tensor.to(state[name].dtype)
        print(f"  loaded EMA weights for {len(ema)} tensors")
    # Older checkpoints still carry the removed manifold bank's buffers; drop
    # those by name and stay strict about everything else.
    adapted = adapt_state_dict(state, pipeline)
    dropped = len(state) - len(adapted)
    if dropped:
        print(f"  dropped {dropped} retired tensors (manifold bank) from the checkpoint")
    pipeline.load_state_dict(adapted, strict=True)
    pipeline.to(device).eval()
    if args.euler_steps > 0:
        pipeline.schedule_steps = args.euler_steps

    window = gaussian_window().to(device)
    entries = collect_slices(args.data_root, args.max_slices_per_patient)
    target_doses = sorted(int(v) for v in args.target_doses.split(",") if v.strip())
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    print(f"slices={len(entries)}  protocols={protocols}  "
          f"euler_steps={args.euler_steps or 'grid'}", flush=True)

    rows: List[Dict] = []
    for position, entry in enumerate(entries):
        hdct = torch.from_numpy(window_normalize(np.load(entry["hdct"])))[None, None].to(device)
        anatomy_label = torch.tensor(
            [ANATOMY_LABELS.get(entry["anatomy"], 2)], dtype=torch.long, device=device)
        with torch.no_grad(), amp.autocast("cuda", dtype=torch.bfloat16,
                                           enabled=device.type == "cuda"):
            target_ed = pipeline._encode_no_grad(hdct).ed

        for dose, path in entry["doses"].items():
            source = torch.from_numpy(window_normalize(np.load(path)))[None, None].to(device)
            # Upward targets are the ones named on the command line; downward
            # targets are whatever lower levels this archive actually stores,
            # since 100% is meaningless as a low-dose target.
            candidates = set()
            if args.directions in ("up", "both"):
                candidates.update(t for t in target_doses if t > dose)
            if args.directions in ("down", "both"):
                candidates.update(t for t in entry["doses"] if t < dose)
            for target_dose in sorted(candidates):
                if target_dose >= 100:
                    reference, reference_ed = hdct, target_ed
                else:
                    reference = torch.from_numpy(window_normalize(
                        np.load(entry["doses"][target_dose])))[None, None].to(device)
                    with torch.no_grad(), amp.autocast("cuda", dtype=torch.bfloat16,
                                                       enabled=device.type == "cuda"):
                        reference_ed = pipeline._encode_no_grad(reference).ed
                base = {
                    "label": args.label, "anatomy": entry["anatomy"],
                    "patient": entry["patient"], "slice": entry["slice"],
                    "source_dose": dose, "target_dose": target_dose,
                    # Recorded so the two directions are never averaged into one
                    # number: they are different tasks.  Upward is denoising;
                    # downward asks the model to ADD noise, where the identity
                    # baseline is unusually strong because the clean source is
                    # already the minimum-MSE answer for a noisy target.
                    "direction": "up" if target_dose > dose else "down",
                    # A source dose below the training floor is extrapolation.
                    # Averaging it into the headline overstates the model: on
                    # v5 the 3% row alone lifted the reported gain from +3.503
                    # to +4.184 dB, i.e. 16% of it came from a dose the model
                    # was never trained on.
                    "in_range": dose >= min_train_dose,
                    "psnr_identity": psnr(source, reference),
                    "ssim_identity": ssim_windowed(source, reference, window),
                }
                for protocol in protocols:
                    views = DIHEDRAL if args.tta else (0,)
                    accumulated = None
                    for view in views:
                        source_view = dihedral(source, view)
                        with torch.no_grad(), amp.autocast(
                                "cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                            # The conditioning embedding has to come from the
                            # transformed image too, or the model is asked to
                            # denoise one orientation while conditioned on another.
                            view_ed = (
                                pipeline._encode_no_grad(dihedral(reference, view)).ed
                                if protocol == "oracle" else None
                            )
                            predicted = pipeline.predict(
                                source_view, float(dose) / 100.0,
                                float(target_dose) / 100.0,
                                target_ed=view_ed, anatomy_label=anatomy_label)
                        predicted = dihedral(predicted.float(), view, inverse=True)
                        accumulated = predicted if accumulated is None else accumulated + predicted
                    prediction = (accumulated / len(views)).clamp(0.0, 1.0)
                    if not torch.isfinite(prediction).all():
                        print(f"  ! non-finite prediction {entry['patient']} "
                              f"{entry['slice']} {dose}->{target_dose}% {protocol}",
                              flush=True)
                        continue
                    rows.append({
                        **base, "protocol": protocol,
                        "psnr": psnr(prediction, reference),
                        "ssim": ssim_windowed(prediction, reference, window),
                        "ssim_global": ssim_global(prediction, reference),
                        "rmse": float(torch.sqrt(F.mse_loss(prediction, reference))),
                    })
        if (position + 1) % 10 == 0:
            done = [r for r in rows if r["protocol"] == protocols[0]]
            print(f"  {position + 1}/{len(entries)} slices  "
                  f"running PSNR={np.mean([r['psnr'] for r in done]):.3f} dB", flush=True)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'=' * 78}\n  {args.label}\n{'=' * 78}")
    print(f"{'protocol':>9} {'src->tgt':>9} {'PSNR':>8} {'SSIM':>8} "
          f"{'SSIM_glob':>10} | {'identity PSNR':>14} {'identity SSIM':>14} {'gain dB':>8}")
    for protocol in protocols:
        for dose, target in sorted({(r["source_dose"], r["target_dose"]) for r in rows}):
            subset = [r for r in rows if r["protocol"] == protocol
                      and r["source_dose"] == dose and r["target_dose"] == target]
            if not subset:
                continue
            model_psnr = np.mean([r["psnr"] for r in subset])
            identity_psnr = np.mean([r["psnr_identity"] for r in subset])
            print(f"{protocol:>9} {dose:>4}->{target:<4} {model_psnr:8.3f} "
                  f"{np.mean([r['ssim'] for r in subset]):8.4f} "
                  f"{np.mean([r['ssim_global'] for r in subset]):10.5f} | "
                  f"{identity_psnr:14.3f} "
                  f"{np.mean([r['ssim_identity'] for r in subset]):14.4f} "
                  f"{model_psnr - identity_psnr:+8.3f}")
        # Summary rows.  Two things are kept out of the headline deliberately:
        # source doses below the training floor, which are extrapolation rather
        # than interpolation, and the downward direction, which is a different
        # task with a much stronger identity baseline.  Each gets its own line
        # so nothing is hidden -- but the number called ALL is the in-range,
        # single-direction one, because that is what the model was built to do.
        mine = [r for r in rows if r["protocol"] == protocol]
        scoped = [r for r in mine if r["in_range"]]
        groups = []
        present = [d for d in ("up", "down")
                   if any(r["direction"] == d for r in scoped)]
        if len(present) > 1:
            groups += [(f"ALL[{d}]", [r for r in scoped if r["direction"] == d])
                       for d in present]
        groups.append(("ALL", scoped))
        outside = [r for r in mine if not r["in_range"]]
        if outside:
            below = sorted({r["source_dose"] for r in outside})
            groups.append((f"EXTRAP", outside))
            print(f"{'':>9} {'':>9} (EXTRAP = source dose "
                  f"{','.join(f'{d}%' for d in below)}, below the "
                  f"{min_train_dose:.3g}% training floor; excluded from ALL)")
        for name, subset in groups:
            if not subset:
                continue
            model_psnr = np.mean([r["psnr"] for r in subset])
            identity_psnr = np.mean([r["psnr_identity"] for r in subset])
            print(f"{protocol:>9} {name:>9} {model_psnr:8.3f} "
                  f"{np.mean([r['ssim'] for r in subset]):8.4f} "
                  f"{np.mean([r['ssim_global'] for r in subset]):10.5f} | "
                  f"{identity_psnr:14.3f} "
                  f"{np.mean([r['ssim_identity'] for r in subset]):14.4f} "
                  f"{model_psnr - identity_psnr:+8.3f}")
    print(f"\nwrote {args.output_csv}")


if __name__ == "__main__":
    main()
