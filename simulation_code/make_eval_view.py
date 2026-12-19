"""Build a small evaluation view of an archive: chosen patients, slices and doses.

`evaluate_heldout.py` scores every `N%` folder it finds under each patient, so
the simplest way to ask it about a specific set of doses is to hand it a
directory that contains only those doses.  This builds one, without copying:

  * levels the source archive stores are SYMLINKED, so the images are exactly
    the ones on disk;
  * levels it does not store (off the 5% grid, e.g. 7%, 33%) are RENDERED with
    `StoredLadderInterpolator` -- the blend of the two bracketing stored levels
    that training itself uses for off-grid doses -- and saved as .npy.

Layout produced:  <out>/<anatomy>/<patient>/{HDCT_npy,<dose>%}/slice_XXXX.npy
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.dose_noise_dataset import StoredLadderInterpolator  # noqa: E402


def pick(items, count):
    """`count` items spread evenly across `items` (all of them if count <= 0)."""
    if count <= 0 or count >= len(items):
        return list(items)
    idx = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doses", required=True, help="percent, comma separated")
    ap.add_argument("--patients_per_anatomy", type=int, default=5)
    ap.add_argument("--slices_per_patient", type=int, default=8)
    ap.add_argument("--allow_render", action="store_true",
                    help="render doses the archive does not store from its ladder")
    args = ap.parse_args()

    doses = [int(d) for d in args.doses.split(",") if d.strip()]
    out = Path(args.out)
    total = rendered = linked = 0
    for anatomy in sorted(os.listdir(args.src)):
        adir = Path(args.src) / anatomy
        if not adir.is_dir():
            continue
        patients = sorted(p for p in os.listdir(adir) if (adir / p / "HDCT_npy").is_dir())
        for patient in pick(patients, args.patients_per_anatomy):
            pdir = adir / patient
            names = sorted(os.listdir(pdir / "HDCT_npy"))
            chosen = pick(names, args.slices_per_patient)
            odir = out / anatomy / patient
            (odir / "HDCT_npy").mkdir(parents=True, exist_ok=True)
            for dose in doses:
                (odir / f"{dose}%").mkdir(parents=True, exist_ok=True)
            for name in chosen:
                dst = odir / "HDCT_npy" / name
                if not dst.exists():
                    os.symlink(pdir / "HDCT_npy" / name, dst)
                ladder = None
                for dose in doses:
                    dst = odir / f"{dose}%" / name
                    if dst.exists():
                        continue
                    stored = pdir / f"{dose}%" / name
                    if stored.exists():
                        os.symlink(stored, dst)
                        linked += 1
                    elif args.allow_render:
                        if ladder is None:
                            ladder = StoredLadderInterpolator(str(pdir), name)
                        np.save(dst, ladder.render(dose / 100.0).astype(np.float32))
                        rendered += 1
                    else:
                        raise SystemExit(f"{stored} missing and --allow_render not set")
                total += 1
            print(f"  {anatomy:8s} {patient}: {len(chosen)} slices")
    print(f"done: {total} slices, {linked} dose images linked, {rendered} rendered -> {out}")


if __name__ == "__main__":
    main()
