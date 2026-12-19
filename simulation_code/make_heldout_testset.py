"""Build a held-out test archive that matches the training archive's physics.

Two problems with the existing `LDCT_Simulated_Test_InDomain` are fixed here.

1. WRONG PHYSICS.  It was produced by `simulation_overall_dataset.py`, whose
   forward model keeps quantum noise at dose 1.0, while the training archive is
   noise insertion with dose 1.0 == HDCT exactly.  On the same patient the two
   disagree by 2.7x at 66%.  This script generates from the training archive's
   own measured amplitude curve instead (see `noise_insertion.G_CURVE`).

2. NO HELD-OUT SPLIT.  Every patient in that archive -- L248 L266 L273 L277
   L299 C267 C268 C280 C295 C296 -- is also in the training archive, so the
   "in-domain test" scored the model on patients and slices it had trained on.
   The ten patients below appear in the raw DICOM but in no training folder.

Two variants are written:

  matched      one noise realization per slice, rescaled across doses, exactly
               as the training archive does.  Comparable to the training
               distribution, but the dose map stays near-closed-form.
  independent  a fresh realization per dose with the same NPS.  This is what
               real repeat acquisitions look like and what the model must
               actually solve.

The gap between the two is the share of the reported score that comes from the
simulation's shared-realization artefact rather than from denoising.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parent))

from noise_insertion import (  # noqa: E402
    HU_MAX,
    HU_MIN,
    MODE_INDEPENDENT,
    MODE_MATCHED,
    amplitude,
    make_dose_image,
    solve_preclip_scale,
)

# Present in the raw DICOM, absent from every training folder.
HELD_OUT = {
    "abdomen": ["L004", "L049", "L077", "L116", "L145"],
    "lungs": ["C002", "C027", "C067", "C111", "C135"],
}

# None is a multiple of 5, so none lies on the training dose grid.  3% sits
# below the 5% training floor and is scored separately as an extrapolation
# probe rather than mixed into the in-range numbers.
TEST_DOSES = [3, 7, 13, 22, 37, 48, 63, 77, 88]


def load_hu(path: str) -> np.ndarray:
    dataset = pydicom.dcmread(path)
    array = dataset.pixel_array.astype(np.float32)
    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    return np.clip(array * slope + intercept, HU_MIN, HU_MAX)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdct_root", default="/home/d22001/Dose-Flow/HDCT")
    parser.add_argument("--ldct_root", default="/home/d22001/Dose-Flow/LDCT")
    parser.add_argument("--output_root", default="/home/d22001/Dose-Flow/LDCT_Test_HeldOut")
    parser.add_argument("--slice_stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--modes", default=f"{MODE_MATCHED},{MODE_INDEPENDENT}")
    parser.add_argument("--doses", default="",
                        help="Comma-separated dose percentages to generate, "
                             "overriding TEST_DOSES. The default set is "
                             "deliberately off the 5%% grid so every level is an "
                             "interpolation; pass the grid explicitly to probe "
                             "the levels the archive stores. Note the model "
                             "trains on CONTINUOUS dose, so a multiple of 5 is "
                             "not privileged for it either -- only the archive "
                             "has a grid.")
    parser.add_argument("--patients", default="",
                        help="Override the held-out list, as anatomy:id,id;anatomy:id. "
                             "Used to build an identically-constructed probe from "
                             "TRAINING patients, so a train-vs-test gap measures "
                             "memorisation rather than a difference in construction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    global HELD_OUT
    if args.patients:
        HELD_OUT = {grp.split(":")[0]: grp.split(":")[1].split(",")
                    for grp in args.patients.split(";") if grp.strip()}
        print(f"patient override: { {k: len(v) for k, v in HELD_OUT.items()} }")
    global TEST_DOSES
    if args.doses:
        TEST_DOSES = [int(x) for x in args.doses.split(",") if x.strip()]
        print(f"dose override: {TEST_DOSES}")
    doses = [d / 100.0 for d in TEST_DOSES]

    for mode in modes:
        print(f"\n=== mode: {mode} -> {args.output_root}_{mode}")
        for anatomy, patients in HELD_OUT.items():
            for patient in patients:
                hdct_files = sorted(glob.glob(os.path.join(args.hdct_root, patient, "*.dcm")))
                ldct_files = sorted(glob.glob(os.path.join(args.ldct_root, patient, "*.dcm")))
                if not hdct_files or len(hdct_files) != len(ldct_files):
                    print(f"  ! {patient}: skipped "
                          f"(hdct={len(hdct_files)} ldct={len(ldct_files)})")
                    continue

                indices = list(range(0, len(hdct_files), args.slice_stride))
                out_dir = Path(f"{args.output_root}_{mode}") / anatomy / patient
                (out_dir / "HDCT_npy").mkdir(parents=True, exist_ok=True)
                for dose in TEST_DOSES:
                    (out_dir / f"{dose}%").mkdir(parents=True, exist_ok=True)

                # The pre-clip scale depends only on how hard the -1024 floor
                # bites for this patient, so it is solved once on a few slices
                # and reused for the rest.
                probe = indices[len(indices) // 2:][:3] or indices[:3]
                scales = {}
                for dose in doses:
                    ratio = amplitude(dose, anatomy)
                    solved = []
                    for index in probe:
                        hdct = load_hu(hdct_files[index])
                        residual = load_hu(ldct_files[index]) - hdct
                        solved.append(solve_preclip_scale(hdct, residual, ratio))
                    scales[dose] = float(np.mean(solved))

                rng = np.random.default_rng(
                    abs(hash((patient, mode, args.seed))) % (2**32))
                for position, index in enumerate(indices):
                    hdct = load_hu(hdct_files[index])
                    residual = load_hu(ldct_files[index]) - hdct
                    name = f"slice_{position:04d}.npy"
                    np.save(out_dir / "HDCT_npy" / name, hdct.astype(np.float32))
                    for dose, label in zip(doses, TEST_DOSES):
                        np.save(
                            out_dir / f"{label}%" / name,
                            make_dose_image(hdct, residual, scales[dose],
                                            mode=mode, rng=rng),
                        )
                # Label from the actual dose list -- these were hardcoded as
                # 3%/88% and stayed that way when --doses overrode the defaults,
                # printing 5%/95% scales under the wrong names.
                print(f"  {anatomy:8} {patient}: {len(indices)} slices x "
                      f"{len(TEST_DOSES)} doses  "
                      f"scale({TEST_DOSES[0]}%)={scales[doses[0]]:.3f} "
                      f"scale({TEST_DOSES[-1]}%)={scales[doses[-1]]:.4f}")


if __name__ == "__main__":
    main()
