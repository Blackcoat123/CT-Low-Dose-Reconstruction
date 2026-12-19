"""Regenerate the Results figures from the per-slice CSVs.

    ~/miniconda3/envs/Dflow2/bin/python make_figures.py          # 8-slice Dose-Flow run
    ~/miniconda3/envs/Dflow2/bin/python make_figures.py --full   # all-slice run, once it exists

Methods whose CSVs are missing (e.g. RED-CNN before its job finishes) are
skipped automatically. Colours follow a fixed categorical order so a method
keeps its colour whether or not others are present.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
BASE = os.path.join(REPO, 'baselines')
DOSES = [3, 7, 13, 22, 37, 48, 63, 77, 88]
COL = {'Dose-Flow': '#2a78d6', 'FoundDiff': '#eb6834', 'CoreDiff': '#1baf7a', 'RED-CNN': '#eda100', 'Identity': '#7a7a76'}
LABEL = {'Dose-Flow': 'Dose-Flow (ours)', 'FoundDiff': 'FoundDiff', 'CoreDiff': 'CoreDiff', 'RED-CNN': 'RED-CNN',
         'Identity': 'Identity (source unchanged)'}

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e3', 'grid.linewidth': 0.5, 'axes.edgecolor': '#9a9a96',
                     'pdf.fonttype': 42})


def load(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else None


def methods_for(arch, full):
    out = {}
    if full:
        rows = load(f'{REPO}/evaluation_results/full_v8_ep120000/{arch}_up_all.csv')
        rows = [r for r in rows if r['protocol'] == 'manifold'] if rows else None
    else:
        rows = load(f'{REPO}/evaluation_results/bestckpt_v8/best_{arch}_up.csv')
    out['Dose-Flow'] = ({(r['anatomy'], r['patient'], r['slice'], int(r['source_dose'])): r for r in rows},
                        lambda r: (float(r['psnr']), float(r['ssim']), float(r['psnr_identity']), float(r['ssim_identity'])))
    kb = lambda r: (r['region'], r['patient'], r['slice'], int(r['dose'].rstrip('%')))
    cd = load(f'{BASE}/corediff/results_cd_heldout{"" if arch == "matched" else "_independent"}/per_slice.csv')
    if cd:
        out['CoreDiff'] = ({kb(r): r for r in cd}, lambda r: (float(r['psnr']), float(r['ssim']), float(r['psnr_id']), float(r['ssim_id'])))
    fd = load(f'{BASE}/founddiff/results_heldout_{arch}/per_slice.csv')
    if fd:
        out['FoundDiff'] = ({kb(r): r for r in fd}, lambda r: (float(r['psnr_dfwin']), float(r['ssim_dfwin']), float(r['psnr_dfwin_id']), float(r['ssim_dfwin_id'])))
    rc = load(f'{BASE}/redcnn/results_rc_heldout_{arch}/per_slice.csv')
    if rc:
        out['RED-CNN'] = ({kb(r): r for r in rc}, lambda r: (float(r['psnr']), float(r['ssim']), float(r['psnr_id']), float(r['ssim_id'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figs'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    M = methods_for('matched', a.full)
    common = set.intersection(*(set(m[0]) for m in M.values()))
    order = [m for m in ['CoreDiff', 'RED-CNN', 'FoundDiff', 'Dose-Flow'] if m in M]
    print('methods', order, 'common items', len(common))

    def curve(an, name, i):
        rows, f = M[name] if name != 'Identity' else M['Dose-Flow']
        vals = []
        for d in DOSES:
            ks = [k for k in common if (an is None or k[0] == an) and k[3] == d]
            vals.append(np.mean([f(rows[k])[i + (2 if name == 'Identity' else 0)] for k in ks]))
        return np.array(vals)

    # Fig 1: PSNR/SSIM vs dose per anatomy
    fig, axs = plt.subplots(2, 2, figsize=(6.9, 4.6), sharex=True)
    for j, an in enumerate(['abdomen', 'lungs']):
        for i, lab in enumerate(['PSNR (dB)', 'SSIM']):
            ax = axs[i, j]
            for name in ['Identity'] + order:
                ax.plot(DOSES, curve(an, name, i), color=COL[name], lw=1.8 if name == 'Dose-Flow' else 1.3,
                        ls='--' if name == 'Identity' else '-', marker='o', ms=3, label=LABEL[name],
                        zorder=3 if name == 'Dose-Flow' else 2)
            ax.axvspan(0, 5, color='#f1f1ee', zorder=0)
            if i == 0:
                ax.set_title(f'{"Abdomen" if an == "abdomen" else "Chest"} (held-out, 5 patients)', fontsize=8.5)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 1:
                ax.set_xlabel('Source dose (% of routine)')
            ax.set_xticks(DOSES); ax.set_xticklabels([str(d) for d in DOSES])
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(order) + 1, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f'{a.out}/fig_dose_curves.pdf'); plt.close(fig)

    # Fig 2: gain over identity, pooled
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for name in order:
        rows, f = M[name]
        g = [np.mean([f(rows[k])[0] - f(rows[k])[2] for k in common if k[3] == d]) for d in DOSES]
        ax.plot(DOSES, g, color=COL[name], lw=1.8 if name == 'Dose-Flow' else 1.3, marker='o', ms=3, label=LABEL[name])
    ax.axhline(0, color=COL['Identity'], lw=1, ls='--'); ax.text(88, 0.4, 'identity', fontsize=6.5, color='#52514e', ha='right')
    ax.axvspan(0, 5, color='#f1f1ee', zorder=0)
    ax.set_xlabel('Source dose (% of routine)'); ax.set_ylabel('PSNR gain over identity (dB)')
    ax.set_xticks(DOSES); ax.set_xticklabels([str(d) for d in DOSES]); ax.legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_gain.pdf'); plt.close(fig)

    # Fig 3: downward matrices
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.9))
    for ax, tag, vmax in zip(axs, ['matched', 'independent'], [8.5, 1.7]):
        r = load(f'{REPO}/evaluation_results/bestckpt_v8/best_{tag}_down.csv')
        srcs = sorted(set(int(x['source_dose']) for x in r)); tg = sorted(set(int(x['target_dose']) for x in r))
        Mx = np.full((len(srcs), len(tg)), np.nan)
        for i, s in enumerate(srcs):
            for j, t in enumerate(tg):
                v = [float(x['psnr']) - float(x['psnr_identity']) for x in r if int(x['source_dose']) == s and int(x['target_dose']) == t]
                if v:
                    Mx[i, j] = np.mean(v)
        im = ax.imshow(Mx, cmap='Blues', vmin=0, vmax=vmax, aspect='auto')
        ax.set_xticks(range(len(tg))); ax.set_xticklabels([str(t) for t in tg]); ax.set_yticks(range(len(srcs))); ax.set_yticklabels([str(s) for s in srcs])
        ax.set_xlabel('Target dose (%)'); ax.set_ylabel('Source dose (%)'); ax.set_title(f'{tag} noise', fontsize=8.5); ax.grid(False)
        for i in range(len(srcs)):
            for j in range(len(tg)):
                if not np.isnan(Mx[i, j]):
                    ax.text(j, i, f'{Mx[i, j]:+.1f}', ha='center', va='center', fontsize=5.5, color='white' if Mx[i, j] > 0.6 * vmax else '#0b0b0b')
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label('PSNR gain over identity (dB)', fontsize=7)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_downward.pdf'); plt.close(fig)

    # Fig 4: memorisation
    base = f'{REPO}/evaluation_results/doses_v8_ep120000/'
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for spec, lab, col, ls, mk in [('train_grid', 'Training patients, on-grid', '#eb6834', '-', 'o'),
                                   ('heldout_grid', 'Held-out patients, on-grid', '#2a78d6', '-', 'o'),
                                   ('train_offgrid', 'Training patients, off-grid', '#eb6834', '--', 's'),
                                   ('heldout_offgrid', 'Held-out patients, off-grid', '#2a78d6', '--', 's')]:
        r = load(base + spec + '.csv'); ds = sorted(set(int(x['source_dose']) for x in r))
        g = [np.mean([float(x['psnr']) - float(x['psnr_identity']) for x in r if int(x['source_dose']) == d]) for d in ds]
        ax.plot(ds, g, color=col, ls=ls, marker=mk, ms=3.2, lw=1.4, label=lab)
    ax.set_xlabel('Source dose (% of routine)'); ax.set_ylabel('PSNR gain over identity (dB)'); ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_memorisation.pdf'); plt.close(fig)
    print('figures written to', a.out)


if __name__ == '__main__':
    main()
