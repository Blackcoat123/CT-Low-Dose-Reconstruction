"""Arrange a TCIA download of LDCT-and-Projection-data into the layout the
simulation scripts read: one folder of full-dose DICOM slices and one folder of
low-dose DICOM slices per patient.

    python simulation_code/prepare_tcia.py --tcia_root <NBIA download> --out <raw>

produces

    <raw>/HDCT/<patient>/*.dcm     routine-dose image series ("Full Dose Images")
    <raw>/LDCT/<patient>/*.dcm     reduced-dose image series ("Low Dose Images")

Only chest (C*) and abdomen (L*) patients are used by this project; head (N*)
patients are skipped.  Projection-domain series (sinograms) are skipped.
Files are symlinked, not copied, unless --copy is given.

The NBIA Data Retriever writes `<tcia_root>/LDCT-and-Projection-data/<PatientID>/
<StudyDate-...>/<SeriesNumber-SeriesDescription-...>/1-xxx.dcm`; folder names vary
between downloads, so series are identified from the DICOM headers
(SeriesDescription, Modality, ImageType) rather than from folder names, and
slices are ordered by InstanceNumber.
"""
import argparse
import os
import shutil
from collections import defaultdict

import pydicom


def classify(ds):
    """'HDCT', 'LDCT' or None for a DICOM dataset."""
    if str(getattr(ds, "Modality", "")).upper() != "CT":
        return None
    desc = str(getattr(ds, "SeriesDescription", "")).lower()
    image_type = " ".join(str(x) for x in getattr(ds, "ImageType", [])).lower()
    if "projection" in desc or "sinogram" in desc or "projection" in image_type:
        return None
    if "full dose" in desc or "full_dose" in desc or desc.startswith("fd"):
        return "HDCT"
    if "low dose" in desc or "low_dose" in desc or "quarter" in desc or desc.startswith("ld"):
        return "LDCT"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcia_root", required=True, help="folder containing the NBIA download")
    ap.add_argument("--out", required=True, help="destination; HDCT/ and LDCT/ are created inside")
    ap.add_argument("--copy", action="store_true", help="copy files instead of symlinking")
    ap.add_argument("--include_head", action="store_true", help="also arrange N* (head) patients")
    a = ap.parse_args()

    series = defaultdict(list)   # (patient, kind) -> [(instance_number, path)]
    n_files = 0
    for root, _, files in os.walk(a.tcia_root):
        dcms = [f for f in files if f.lower().endswith(".dcm")]
        if not dcms:
            continue
        # classify the series from its first readable file
        kind = patient = None
        for f in sorted(dcms):
            try:
                ds = pydicom.dcmread(os.path.join(root, f), stop_before_pixels=True)
            except Exception:
                continue
            patient = str(getattr(ds, "PatientID", "")).strip()
            kind = classify(ds)
            break
        if kind is None or not patient:
            continue
        if not a.include_head and not (patient.startswith("C") or patient.startswith("L")):
            continue
        for f in dcms:
            p = os.path.join(root, f)
            try:
                ds = pydicom.dcmread(p, stop_before_pixels=True)
                inst = int(getattr(ds, "InstanceNumber", 0))
            except Exception:
                continue
            series[(patient, kind)].append((inst, p))
            n_files += 1
    print(f"scanned {n_files} DICOM files, {len(series)} image series")

    patients = sorted({p for p, _ in series})
    for patient in patients:
        for kind in ("HDCT", "LDCT"):
            items = series.get((patient, kind))
            if not items:
                print(f"  ! {patient}: no {kind} series found")
                continue
            dst = os.path.join(a.out, kind, patient)
            os.makedirs(dst, exist_ok=True)
            for i, (_, src) in enumerate(sorted(items)):
                tgt = os.path.join(dst, f"{i:04d}.dcm")
                if os.path.lexists(tgt):
                    continue
                if a.copy:
                    shutil.copy2(src, tgt)
                else:
                    os.symlink(os.path.abspath(src), tgt)
        nh = len(series.get((patient, "HDCT"), [])); nl = len(series.get((patient, "LDCT"), []))
        flag = "" if nh == nl else "   <-- slice counts differ; patient will be skipped by the builders"
        print(f"  {patient}: HDCT {nh} slices, LDCT {nl} slices{flag}")
    print(f"done -> {a.out}/HDCT, {a.out}/LDCT")


if __name__ == "__main__":
    main()
