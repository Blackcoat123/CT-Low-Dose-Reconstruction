"""Recompute every number in the Results tables from the per-slice CSVs.

Run after any evaluation finishes so the paper never quotes a printed summary
that has gone stale:

    ~/miniconda3/envs/Dflow2/bin/python make_tables.py            # subset used in the paper
    ~/miniconda3/envs/Dflow2/bin/python make_tables.py --full     # once evaluation_results/full_v8_ep120000 exists

The like-for-like comparison is formed on the intersection of (anatomy,
patient, slice, source dose) items evaluated by every method, in-range source
doses (>= 5%) unless a row says otherwise.  FoundDiff is re-scored in the
Dose-Flow window; CoreDiff and RED-CNN are in HU [-1000, 2000]; the identity
baselines of the two windows agree to ~0.2 dB.
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
BASE = os.path.join(REPO, 'baselines')


def load(path):
    if not os.path.exists(path):
        return None
    return list(csv.DictReader(open(path)))


def key_df(r):
    return (r['anatomy'], r['patient'], r['slice'], int(r['source_dose']))


def key_bl(r):
    return (r['region'], r['patient'], r['slice'], int(r['dose'].rstrip('%')))


def rmse_from_psnr(p):
    return 3000.0 * 10 ** (-p / 20.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true', help='use the all-slice Dose-Flow run')
    ap.add_argument('--arch', default='matched', choices=['matched', 'independent'])
    a = ap.parse_args()

    if a.full:
        df_rows = load(f'{REPO}/evaluation_results/full_v8_ep120000/{a.arch}_up_all.csv')
        if df_rows is None:
            sys.exit('full run not finished yet')
        df_rows = [r for r in df_rows if r['protocol'] == 'manifold']
    else:
        df_rows = load(f'{REPO}/evaluation_results/bestckpt_v8/best_{a.arch}_up.csv')
    methods = {
        'Dose-Flow': ({key_df(r): r for r in df_rows},
                      lambda r: (float(r['psnr']), float(r['ssim']), float(r['rmse']) * 3000,
                                 float(r['psnr_identity']), float(r['ssim_identity']))),
    }
    cd = load(f'{BASE}/corediff/results_cd_heldout{"" if a.arch == "matched" else "_independent"}/per_slice.csv')
    if cd:
        methods['CoreDiff'] = ({key_bl(r): r for r in cd},
                               lambda r: (float(r['psnr']), float(r['ssim']), float(r['rmse_hu']),
                                          float(r['psnr_id']), float(r['ssim_id'])))
    fd = load(f'{BASE}/founddiff/results_heldout_{a.arch}/per_slice.csv')
    if fd:
        methods['FoundDiff'] = ({key_bl(r): r for r in fd},
                                lambda r: (float(r['psnr_dfwin']), float(r['ssim_dfwin']), float(r['rmse']) * 3000,
                                           float(r['psnr_dfwin_id']), float(r['ssim_dfwin_id'])))
    rc = load(f'{BASE}/redcnn/results_rc_heldout_{a.arch}/per_slice.csv')
    if rc:
        methods['RED-CNN'] = ({key_bl(r): r for r in rc},
                              lambda r: (float(r['psnr']), float(r['ssim']), float(r['rmse_hu']),
                                         float(r['psnr_id']), float(r['ssim_id'])))

    common = set.intersection(*(set(m[0]) for m in methods.values()))
    print(f'archive={a.arch}  methods={list(methods)}  common items={len(common)}')

    def table(sel_fn, title):
        print(f'\n== {title}')
        print(f"{'method':10s} {'n':>5s} {'PSNR':>7s} {'SSIM':>7s} {'RMSE':>7s} | {'idPSNR':>7s} {'idSSIM':>7s} {'idRMSE':>7s} | {'dPSNR':>7s} {'dSSIM':>7s}")
        for name, (rows, f) in methods.items():
            ks = [k for k in common if sel_fn(k)]
            v = np.array([f(rows[k]) for k in ks])
            idr = np.mean([rmse_from_psnr(x) for x in v[:, 3]])
            print(f"{name:10s} {len(ks):5d} {v[:,0].mean():7.3f} {v[:,1].mean():7.4f} {v[:,2].mean():7.2f} | "
                  f"{v[:,3].mean():7.3f} {v[:,4].mean():7.4f} {idr:7.2f} | {v[:,0].mean()-v[:,3].mean():+7.3f} {v[:,1].mean()-v[:,4].mean():+7.4f}")

    table(lambda k: k[3] >= 5, 'ALL in-range (>=5%)')
    for an in ['abdomen', 'lungs']:
        table(lambda k, an=an: k[3] >= 5 and k[0] == an, f'{an} in-range')
    for d in sorted(set(k[3] for k in common)):
        table(lambda k, d=d: k[3] == d, f'source dose {d}%')

    # paired statistics vs Dose-Flow, patient-cluster bootstrap
    rng = np.random.default_rng(0)
    ks = [k for k in common if k[3] >= 5]
    pats = sorted(set(k[1] for k in ks))
    dfr, dff = methods['Dose-Flow']
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    for name, (rows, f) in methods.items():
        if name == 'Dose-Flow':
            continue
        for i, lab in [(0, 'PSNR'), (1, 'SSIM')]:
            diff = {k: dff(dfr[k])[i] - f(rows[k])[i] for k in ks}
            bypat = {p: [diff[k] for k in ks if k[1] == p] for p in pats}
            boots = [np.mean(np.concatenate([bypat[p] for p in rng.choice(pats, len(pats), replace=True)]))
                     for _ in range(5000)]
            lo, hi = np.percentile(boots, [2.5, 97.5])
            d = np.array(list(diff.values()))
            pv = wilcoxon(d).pvalue if wilcoxon else float('nan')
            print(f'Dose-Flow - {name} {lab}: mean {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  '
                  f'Wilcoxon p={pv:.1e}  frac better={np.mean(d > 0):.3f}')


if __name__ == '__main__':
    main()
