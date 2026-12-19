"""Build the 20-level training ladder (5 %, 10 %, ..., 100 %) by calibrated noise
insertion, directly from the paired TCIA DICOM series.

    python simulation_code/build_training_ladder.py \
        --hdct_root <raw>/HDCT --ldct_root <raw>/LDCT \
        --out mayo_dataset_2020_Simulated_v2 \
        --exclude L004,L049,L077,L116,L145,C002,C027,C067,C111,C135

Output layout (what `data/dose_noise_dataset.py` and `evaluate_heldout.py` read):

    <out>/<anatomy>/<patient>/HDCT_npy/slice_XXXX.npy    routine-dose reconstruction (HU, float32)
    <out>/<anatomy>/<patient>/<dose>%/slice_XXXX.npy     simulated level; the anchor level IS the real acquisition

For every slice the real reduced-dose residual n = LDCT - HDCT is rescaled by the
measured amplitude curve g(d) re-anchored per anatomy (chest 10 %, abdomen 25 %),
with a clip-aware pre-clip scale solved per patient, and the same realisation is
reused across all levels (matched mode) -- exactly the procedure of
`noise_insertion.py` / `make_corrected_archive.py`.  Anatomy is taken from the
TCIA patient prefix: C* -> lungs, L* -> abdomen.

`--from_archive <existing archive>` reads HDCT_npy and the anchor folder of an
existing archive instead of DICOM (used to verify the builder against the
released ladder).  `--doses` and `--mode independent` turn the same script into
a builder for evaluation archives at arbitrary doses.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from noise_insertion import (  # noqa: E402
    HU_MAX, HU_MIN, MODE_INDEPENDENT, MODE_MATCHED, amplitude, anchor_dose,
    make_dose_image, solve_preclip_scale)

ANATOMY_OF_PREFIX = {"C": "lungs", "L": "abdomen"}


def load_dicom_hu(path):
    import pydicom
    ds = pydicom.dcmread(path)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0)); intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return np.clip(arr * slope + intercept, HU_MIN, HU_MAX)


def patient_slices(a, patient, anatomy):
    """Yield (name, hdct, residual) for one patient from DICOM or from an archive."""
    if a.from_archive:
        pdir = os.path.join(a.from_archive, anatomy, patient)
        anchor_folder = f"{int(round(anchor_dose(anatomy) * 100))}%"
        names = sorted(os.listdir(os.path.join(pdir, "HDCT_npy")))[:: a.slice_stride]
        for n in names:
            h = np.load(os.path.join(pdir, "HDCT_npy", n)).astype(np.float32)
            r = np.load(os.path.join(pdir, anchor_folder, n)).astype(np.float32) - h
            yield n, h, r
    else:
        hd = sorted(glob.glob(os.path.join(a.hdct_root, patient, "*.dcm")))
        ld = sorted(glob.glob(os.path.join(a.ldct_root, patient, "*.dcm")))
        if not hd or len(hd) != len(ld):
            print(f"  ! {patient}: skipped (hdct={len(hd)} ldct={len(ld)})"); return
        for i in range(0, len(hd), a.slice_stride):
            h = load_dicom_hu(hd[i]); r = load_dicom_hu(ld[i]) - h
            yield f"slice_{i // a.slice_stride:04d}.npy", h, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdct_root"); ap.add_argument("--ldct_root")
    ap.add_argument("--from_archive", help="existing archive to read HDCT_npy + anchor level from (verification)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--doses", default=",".join(str(5 * i) for i in range(1, 21)),
                    help="dose percentages to write (default: the 20-level training grid)")
    ap.add_argument("--mode", default=MODE_MATCHED, choices=[MODE_MATCHED, MODE_INDEPENDENT])
    ap.add_argument("--exclude", default="", help="comma-separated patient ids to leave out (held-out set)")
    ap.add_argument("--patients", default="", help="comma-separated patient ids to build (default: all found)")
    ap.add_argument("--slice_stride", type=int, default=1)
    ap.add_argument("--max_slices", type=int, default=0, help="debug: stop after this many slices per patient")
    ap.add_argument("--probe_slices", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260907)
    a = ap.parse_args()
    if not a.from_archive and not (a.hdct_root and a.ldct_root):
        sys.exit("give --hdct_root and --ldct_root, or --from_archive")

    doses = [int(x) for x in a.doses.split(",") if x.strip()]
    excluded = {x.strip() for x in a.exclude.split(",") if x.strip()}
    if a.patients:
        patients = [x.strip() for x in a.patients.split(",") if x.strip()]
    elif a.from_archive:
        patients = sorted(p for an in os.listdir(a.from_archive) for p in os.listdir(os.path.join(a.from_archive, an)))
    else:
        patients = sorted(os.listdir(a.hdct_root))
    patients = [p for p in patients if p not in excluded and p[0] in ANATOMY_OF_PREFIX]
    print(f"{len(patients)} patients, doses {doses}, mode {a.mode} -> {a.out}")

    for k, patient in enumerate(patients, 1):
        anatomy = ANATOMY_OF_PREFIX[patient[0]]
        anchor_pct = int(round(anchor_dose(anatomy) * 100))
        slices = list(patient_slices(a, patient, anatomy))
        if not slices:
            continue
        if a.max_slices:
            slices = slices[: a.max_slices]
        out_dir = Path(a.out) / anatomy / patient
        (out_dir / "HDCT_npy").mkdir(parents=True, exist_ok=True)
        for d in doses:
            (out_dir / f"{d}%").mkdir(exist_ok=True)
        # clip correction depends only on how hard the -1024 floor bites for this
        # patient, so it is solved once on a few central slices and reused
        probe = slices[len(slices) // 2:][: a.probe_slices] or slices[: a.probe_slices]
        scales = {}
        for d in doses:
            ratio = amplitude(d / 100.0, anatomy)
            scales[d] = float(np.mean([solve_preclip_scale(h, r, ratio) for _, h, r in probe]))
        rng = np.random.default_rng(abs(hash((patient, a.mode, a.seed))) % (2 ** 32))
        for name, h, r in slices:
            np.save(out_dir / "HDCT_npy" / name, h.astype(np.float32))
            for d in doses:
                if d == 100:
                    img = h.astype(np.float32)
                elif d == anchor_pct and a.mode == MODE_MATCHED:
                    img = np.clip(h + r, HU_MIN, HU_MAX).astype(np.float32)   # the real acquisition
                else:
                    img = make_dose_image(h, r, scales[d], mode=a.mode, rng=rng)
                np.save(out_dir / f"{d}%" / name, img)
        print(f"  [{k}/{len(patients)}] {anatomy:8s} {patient}: {len(slices)} slices x {len(doses)} doses"
              f"   scale(5%)={scales.get(5, float('nan')):.3f} scale({anchor_pct}%)={scales.get(anchor_pct, float('nan')):.3f}", flush=True)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
