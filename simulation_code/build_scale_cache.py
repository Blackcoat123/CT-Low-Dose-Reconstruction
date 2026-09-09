"""Precompute per-patient pre-clip noise scales for the training archive.

`noise_insertion.solve_preclip_scale` needs a bisection per (patient, dose),
which is far too slow to run inside a dataloader.  Because the correction
depends only on how hard the -1024 floor bites for a given patient, it is stable
across slices and smooth in dose, so it is solved here once on a dose grid and
interpolated at training time.

Writes `scale_cache.json`:  {anatomy: {patient: {dose: scale}}}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from noise_insertion import amplitude, solve_preclip_scale  # noqa: E402

DOSE_GRID = [0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.45,
             0.55, 0.65, 0.75, 0.85, 0.92, 0.96, 1.00]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated")
    parser.add_argument("--output", default=None,
                        help="Defaults to scale_cache.json beside this script.")
    parser.add_argument("--probe_slices", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or str(Path(__file__).resolve().parent / "scale_cache.json")
    cache: dict = {}

    for anatomy in sorted(os.listdir(args.data_root)):
        anatomy_dir = os.path.join(args.data_root, anatomy)
        if not os.path.isdir(anatomy_dir):
            continue
        cache[anatomy] = {}
        patients = sorted(os.listdir(anatomy_dir))
        for position, patient in enumerate(patients):
            patient_dir = os.path.join(anatomy_dir, patient)
            hdct_dir = os.path.join(patient_dir, "HDCT_npy")
            real_dir = os.path.join(patient_dir, "25%")
            if not (os.path.isdir(hdct_dir) and os.path.isdir(real_dir)):
                continue

            names = sorted(os.listdir(hdct_dir))
            if not names:
                continue
            middle = len(names) // 2
            probes = names[middle:middle + args.probe_slices] or names[:args.probe_slices]

            pairs = []
            for name in probes:
                real_path = os.path.join(real_dir, name)
                if not os.path.exists(real_path):
                    continue
                hdct = np.load(os.path.join(hdct_dir, name))
                pairs.append((hdct, np.load(real_path) - hdct))
            if not pairs:
                continue

            table = {}
            for dose in DOSE_GRID:
                ratio = amplitude(dose, anatomy)
                table[f"{dose:.4f}"] = float(np.mean(
                    [solve_preclip_scale(h, r, ratio) for h, r in pairs]))
            cache[anatomy][patient] = table
            print(f"  {anatomy:8} {patient} "
                  f"({position + 1}/{len(patients)})  "
                  f"scale@5%={table['0.0500']:.3f} scale@85%={table['0.8500']:.4f}",
                  flush=True)

    with open(output, "w") as handle:
        json.dump(cache, handle, indent=1)
    total = sum(len(v) for v in cache.values())
    print(f"\nwrote {output}  ({total} patients)")


if __name__ == "__main__":
    main()
