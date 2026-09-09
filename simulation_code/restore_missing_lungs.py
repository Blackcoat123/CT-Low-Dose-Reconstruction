"""Restore the lung patients missing from the training archive.

Eleven of the 45 lung patients under `mayo_dataset_2020_Simulated/lungs` have
empty directories (C246's HDCT folder is empty; C249, C252, C257, C258, C261,
C267, C268, C280, C295, C296 have no folders at all), so lung training ran on 34
patients against abdomen's 45.

`ContinuousDoseDataset` synthesises every dose at load time and reads only two
columns of the archive -- `HDCT_npy` (the clean scan) and the real acquired LDCT
-- so restoring a patient needs only those two, written from the raw DICOM.
Every other dose level the old archive stored is regenerated on the fly and is
not needed on disk.

The real chest LDCT is a 10%-dose acquisition, not 25%.  The folder is still
named `25%` because that is the column name `ContinuousDoseDataset` looks for;
`noise_insertion.ANCHOR_DOSE` is what assigns it its true dose.  Renaming the
folder would desynchronise it from the 34 patients already present.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pydicom

HU_MIN, HU_MAX = -1024.0, 3071.0


def load_hu(path: str) -> np.ndarray:
    ds = pydicom.dcmread(path)
    array = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return np.clip(array * slope + intercept, HU_MIN, HU_MAX)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated")
    parser.add_argument("--hdct_root", default="/home/d22001/Dose-Flow/HDCT")
    parser.add_argument("--ldct_root", default="/home/d22001/Dose-Flow/LDCT")
    parser.add_argument("--anatomy", default="lungs")
    parser.add_argument("--held_out", default="C002,C027,C067,C111,C135")
    args = parser.parse_args()

    held_out = {p.strip() for p in args.held_out.split(",") if p.strip()}
    anatomy_dir = Path(args.archive) / args.anatomy

    for patient in sorted(os.listdir(anatomy_dir)):
        if patient in held_out:
            continue
        hdct_dir = anatomy_dir / patient / "HDCT_npy"
        real_dir = anatomy_dir / patient / "25%"
        have = (hdct_dir.is_dir() and len(os.listdir(hdct_dir)) > 0
                and real_dir.is_dir() and len(os.listdir(real_dir)) > 0)
        if have:
            continue

        hdct_files = sorted(glob.glob(os.path.join(args.hdct_root, patient, "*.dcm")))
        ldct_files = sorted(glob.glob(os.path.join(args.ldct_root, patient, "*.dcm")))
        if not hdct_files or len(hdct_files) != len(ldct_files):
            print(f"  ! {patient}: skipped (hdct={len(hdct_files)} ldct={len(ldct_files)})")
            continue

        hdct_dir.mkdir(parents=True, exist_ok=True)
        real_dir.mkdir(parents=True, exist_ok=True)
        for index, (hf, lf) in enumerate(zip(hdct_files, ldct_files)):
            name = f"slice_{index:04d}.npy"
            np.save(hdct_dir / name, load_hu(hf).astype(np.float32))
            np.save(real_dir / name, load_hu(lf).astype(np.float32))
        print(f"  {patient}: wrote {len(hdct_files)} slices")


if __name__ == "__main__":
    main()
