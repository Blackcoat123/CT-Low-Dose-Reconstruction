"""Build off-grid dose levels for the v2 archive by interpolating stored brackets.

All 20 stored levels of a slice share ONE rescaled noise realisation (measured
correlation 0.99+ between any two levels), so a linear blend of two stored
images interpolates the noise *amplitude* rather than averaging two independent
noise fields.  That makes bracketed blending exact up to the amplitude model.

The blend weight is chosen so the result's noise amplitude matches a PCHIP fit
of log(amplitude) vs log(dose) over the full stored ladder.  Leave-one-out on
known levels: 1.4 HU error on a 109 HU noise field, versus 5.2 HU for weighting
linearly in dose.

Only doses inside the stored grid are interpolated; levels already on the grid
are copied verbatim.  Extrapolating below the lowest stored level is a different
and far less accurate operation and is refused.
"""
import argparse
import os
import shutil

import numpy as np
from scipy.interpolate import PchipInterpolator

GRID = list(range(5, 100, 5))


def slice_selection(names, per_patient):
    """Same even-spacing rule PDFDataset uses, so runs stay comparable."""
    if not per_patient or len(names) <= per_patient:
        return names
    step = len(names) / float(per_patient)
    return [names[int(i * step)] for i in range(per_patient)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/home/d22001/Dose-Flow/mayo_dataset_2020_Simulated_v2')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--doses', default='5,13,33,66')
    ap.add_argument('--slices_per_patient', type=int, default=8)
    ap.add_argument('--with_neighbors', action='store_true',
                    help='also emit each centre slice\'s two neighbours, so models '
                         'that consume a contiguous triplet (CoreDiff) can use the archive')
    args = ap.parse_args()

    targets = [float(d) for d in args.doses.split(',')]
    for t in targets:
        if t < GRID[0]:
            raise SystemExit('dose %g%% is below the stored grid (min %d%%); it cannot be '
                             'interpolated from brackets.' % (t, GRID[0]))

    n = 0
    for region in sorted(os.listdir(args.src)):
        rdir = os.path.join(args.src, region)
        if not os.path.isdir(rdir):
            continue
        for patient in sorted(os.listdir(rdir)):
            pdir = os.path.join(rdir, patient)
            hdct = os.path.join(pdir, 'HDCT_npy')
            if not os.path.isdir(hdct):
                continue
            all_names = sorted(os.listdir(hdct))
            names = slice_selection(all_names, args.slices_per_patient)
            if args.with_neighbors:
                idx = {n: i for i, n in enumerate(all_names)}
                expanded = []
                for nm in names:
                    i = idx[nm]
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < len(all_names):
                            expanded.append(all_names[j])
                names = sorted(set(expanded), key=lambda n: idx[n])

            out_h = os.path.join(args.dst, region, patient, 'HDCT_npy')
            os.makedirs(out_h, exist_ok=True)
            outs = {}
            for t in targets:
                outs[t] = os.path.join(args.dst, region, patient, '%g%%' % t)
                os.makedirs(outs[t], exist_ok=True)

            for nm in names:
                clean = np.load(os.path.join(hdct, nm)).astype(np.float64)
                shutil.copyfile(os.path.join(hdct, nm), os.path.join(out_h, nm))

                ladder = {}
                for d in GRID:
                    f = os.path.join(pdir, '%d%%' % d, nm)
                    if os.path.exists(f):
                        ladder[d] = np.load(f).astype(np.float64)
                ds = sorted(ladder)
                amp = np.array([(ladder[d] - clean).std() for d in ds])
                if np.any(amp <= 0):
                    continue
                fit = PchipInterpolator(np.log(ds), np.log(amp))

                for t in targets:
                    if float(t).is_integer() and int(t) in ladder:
                        # already on the grid: copy the real simulated level
                        shutil.copyfile(os.path.join(pdir, '%d%%' % int(t), nm),
                                        os.path.join(outs[t], nm))
                        continue
                    lo = max(d for d in ds if d <= t)
                    hi = min(d for d in ds if d >= t)
                    a_t = float(np.exp(fit(np.log(t))))
                    a_lo, a_hi = (ladder[lo] - clean).std(), (ladder[hi] - clean).std()
                    w = 0.5 if abs(a_lo - a_hi) < 1e-9 else (a_t - a_hi) / (a_lo - a_hi)
                    w = float(np.clip(w, 0.0, 1.0))
                    img = w * ladder[lo] + (1.0 - w) * ladder[hi]
                    np.save(os.path.join(outs[t], nm), img.astype(np.float32))
                n += 1
    print('done: %d slices x %d doses -> %s' % (n, len(targets), args.dst))


if __name__ == '__main__':
    main()
