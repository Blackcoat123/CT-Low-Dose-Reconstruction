"""Build a corrected copy of the training archive: abdomen copied, chest rebuilt.

WHY ONLY CHEST IS REBUILT
-------------------------
`simulation_overall_dataset.py` hardcodes `REAL_LDCT_DOSE = 0.25` for every
patient, but the AAPM/Mayo 2020 collection acquired chest at 10% of routine dose
and abdomen at 25%.  The abdomen half of the archive was therefore built against
a correct anchor and is reused verbatim; only chest needs regenerating.

The chest error was not a scale factor.  The archive's simulator fits per-patient
physics by matching its own simulated anchor level to the real scan, so for chest
it matched a 10%-dose scan while calling it 25%.  That distorted the fitted curve
at every dose: the old chest curve fell to 0.0128 by 88% dose where the abdomen
curve, correctly anchored, is still at 0.1378.

DOSE LABELS MOVE
----------------
The real acquired chest scan *is* the 10% level, so it is written to `10%`.  In
the old archive it sat in `25%`, which is why that folder was the only chest
level whose noise was real.  `25%` here is a genuinely simulated, cleaner level.

SHARED NOISE REALIZATION
------------------------
Abdomen is copied, and the original archive reuses a single noise realization
across all 20 doses of a slice (measured cross-dose residual correlation
0.98-0.999).  Chest is therefore generated the same way -- MODE_MATCHED -- so the
two halves have identical statistical structure.  Generating chest with
independent draws would reintroduce exactly the kind of train/train mismatch this
rebuild exists to remove.  (`ContinuousDoseDataset` can still decorrelate at load
time via --matched_probability; that is a training-time choice, not a property
this archive should bake in unevenly.)

Abdomen is hardlinked rather than byte-copied: same filesystem, no extra space,
and the source is never written to.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_insertion import (  # noqa: E402
    HU_MAX, HU_MIN, amplitude, anchor_dose, solve_preclip_scale,
)

DOSES = [5 * i for i in range(1, 21)]  # 5% .. 100%, matching the source archive


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated")
    parser.add_argument("--output", default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated_v2")
    parser.add_argument("--copy_anatomy", default="abdomen")
    parser.add_argument("--regen_anatomy", default="lungs")
    parser.add_argument("--anchor_folder", default="25%",
                        help="Folder in the SOURCE holding the real acquired scan.")
    parser.add_argument("--probe_slices", type=int, default=3)
    parser.add_argument("--limit_patients", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source, output = Path(args.source), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # ---- abdomen: hardlink ------------------------------------------------
    src_copy = source / args.copy_anatomy
    dst_copy = output / args.copy_anatomy
    if src_copy.is_dir() and not dst_copy.exists():
        print(f"hardlinking {args.copy_anatomy} ...", flush=True)
        subprocess.run(["cp", "-al", str(src_copy), str(dst_copy)], check=True)
        print(f"  {len(os.listdir(dst_copy))} patients linked", flush=True)
    else:
        print(f"{args.copy_anatomy}: already present, skipping", flush=True)

    # ---- chest: regenerate ------------------------------------------------
    anatomy = args.regen_anatomy
    anchor = anchor_dose(anatomy)
    print(f"\nregenerating {anatomy} with anchor dose {anchor:.2f} "
          f"(real scan -> {int(round(anchor * 100))}%)", flush=True)

    src_anat = source / anatomy
    patients = sorted(os.listdir(src_anat))
    if args.limit_patients:
        patients = patients[: args.limit_patients]

    for index, patient in enumerate(patients, start=1):
        hdct_dir = src_anat / patient / "HDCT_npy"
        real_dir = src_anat / patient / args.anchor_folder
        if not (hdct_dir.is_dir() and real_dir.is_dir()):
            print(f"  ! {patient}: missing HDCT or anchor folder, skipped", flush=True)
            continue
        names = sorted(os.listdir(hdct_dir))
        names = [n for n in names if (real_dir / n).exists()]
        if not names:
            print(f"  ! {patient}: no paired slices, skipped", flush=True)
            continue

        out_patient = output / anatomy / patient
        (out_patient / "HDCT_npy").mkdir(parents=True, exist_ok=True)
        for dose in DOSES:
            (out_patient / f"{dose}%").mkdir(parents=True, exist_ok=True)

        # The clipping correction depends only on how hard the -1024 floor bites
        # for this patient, so it is solved once on a few slices and reused.
        probe = names[len(names) // 2:][: args.probe_slices] or names[: args.probe_slices]
        scales = {}
        for dose in DOSES:
            ratio = amplitude(dose / 100.0, anatomy)
            solved = []
            for name in probe:
                hdct = np.load(hdct_dir / name).astype(np.float32)
                residual = np.load(real_dir / name).astype(np.float32) - hdct
                solved.append(solve_preclip_scale(hdct, residual, ratio))
            scales[dose] = float(np.mean(solved))

        for name in names:
            hdct = np.load(hdct_dir / name).astype(np.float32)
            residual = np.load(real_dir / name).astype(np.float32) - hdct
            np.save(out_patient / "HDCT_npy" / name, hdct)
            for dose in DOSES:
                np.save(out_patient / f"{dose}%" / name,
                        np.clip(hdct + residual * scales[dose],
                                HU_MIN, HU_MAX).astype(np.float32))

        print(f"  [{index}/{len(patients)}] {patient}: {len(names)} slices x {len(DOSES)} doses"
              f"   scale(5%)={scales[5]:.3f} scale({int(anchor*100)}%)={scales[int(anchor*100)]:.3f}"
              f" scale(100%)={scales[100]:.4f}", flush=True)

    print("\ndone ->", output, flush=True)


if __name__ == "__main__":
    main()
