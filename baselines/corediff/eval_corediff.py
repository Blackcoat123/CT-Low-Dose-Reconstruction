"""Evaluate the released CoreDiff checkpoint on the Dose-Flow archives.

Scored with the same code as eval_founddiff.py so the two tables are directly
comparable: predictions are returned to Hounsfield units, clipped to the
[-1000, 2000] HU range FoundDiff represents, and scored with PSNR over a
3000 HU data range, 11x11 Gaussian-windowed SSIM, and RMSE in true HU, each
beside the identity baseline.

CoreDiff's own convention (HU clipped to [-1000, 1000], rescaled to [0,255],
data range taken per image) is reported alongside for continuity with the paper.

CoreDiff consumes three contiguous slices per sample, so the centre slice of
every triplet must have both neighbours on disk; the first and last slice of
each volume are skipped, exactly as utils/dataset.py does.
"""
import argparse
import csv
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.corediff.corediff_wrapper import Network
from models.corediff.diffusion_modules import Diffusion

CD_LO, CD_HI = -1024.0, 3072.0      # CoreDiff's normalisation window
FD_LO, FD_HI = -1000.0, 2000.0      # FoundDiff's, used for the comparable score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out_dir', default='results_corediff')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--T', type=int, default=10)
    p.add_argument('--n_iter', type=int, default=150000)
    p.add_argument('--start_adjust_iter', type=int, default=1)
    p.add_argument('--save_npy', action='store_true')
    return p.parse_args()


class TripletDataset(Dataset):
    """Paired LDCT/HDCT slices from the Dose-Flow archives, with slice context."""

    def __init__(self):
        root = os.environ['CD_TEST_ROOT']
        dose_env = os.environ.get('CD_DOSES', '').strip()
        want_d = [d.strip() for d in dose_env.split(',') if d.strip()] if dose_env else None
        reg_env = os.environ.get('CD_REGIONS', '').strip()
        want_r = [r.strip() for r in reg_env.split(',') if r.strip()] if reg_env else None
        per_patient = int(os.environ.get('CD_SLICES_PER_PATIENT', '0'))

        self.items = []
        for region in sorted(os.listdir(root)):
            rdir = os.path.join(root, region)
            if not os.path.isdir(rdir) or (want_r and region not in want_r):
                continue
            for patient in sorted(os.listdir(rdir)):
                pdir = os.path.join(rdir, patient)
                hdct = os.path.join(pdir, 'HDCT_npy')
                if not os.path.isdir(hdct):
                    continue
                doses = [d for d in os.listdir(pdir)
                         if d.endswith('%') and d != '100%'
                         and os.path.isdir(os.path.join(pdir, d))]
                doses.sort(key=lambda d: float(d[:-1]))
                if want_d is not None:
                    doses = [d for d in doses if d in want_d]
                for dose in doses:
                    names = sorted(os.listdir(os.path.join(pdir, dose)))
                    # Slice number from the filename.  A "neighbour" must be the
                    # genuinely adjacent slice, not merely the adjacent entry in the
                    # listing -- archives built from a subsample have gaps, and taking
                    # positional neighbours there would feed the model a triplet
                    # spanning tens of millimetres.
                    def _num(n):
                        m = re.findall(r'(\d+)', n)
                        return int(m[-1]) if m else -1
                    nums = [_num(n) for n in names]
                    if per_patient and len(names) > per_patient:
                        # Mirror PDFDataset's even spacing over the FULL listing so the
                        # chosen slices coincide with the FoundDiff runs, then drop any
                        # that lack a neighbour (CoreDiff needs a contiguous triplet).
                        step = len(names) / float(per_patient)
                        centres = [int(i * step) for i in range(per_patient)]
                        centres = [i for i in centres if 1 <= i <= len(names) - 2]
                    else:
                        centres = list(range(1, len(names) - 1))
                    centres = [i for i in centres
                               if nums[i - 1] == nums[i] - 1 and nums[i + 1] == nums[i] + 1]
                    for i in centres:
                        self.items.append((pdir, dose, names, i, region, patient))
        print('[TripletDataset] %s -> %d triplets' % (root, len(self.items)), flush=True)

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _norm(hu):
        return (np.clip(hu, CD_LO, CD_HI) - CD_LO) / (CD_HI - CD_LO)

    def __getitem__(self, idx):
        pdir, dose, names, i, region, patient = self.items[idx]
        ctx = []
        for j in (i - 1, i, i + 1):
            hu = np.load(os.path.join(pdir, dose, names[j])).astype(np.float32)
            ctx.append(self._norm(hu))
        src = np.stack(ctx, 0)
        tgt = self._norm(np.load(os.path.join(pdir, 'HDCT_npy', names[i])).astype(np.float32))[None]
        return torch.from_numpy(src).float(), torch.from_numpy(tgt).float()

    def meta(self, idx):
        pdir, dose, names, i, region, patient = self.items[idx]
        return {'region': region, 'patient': patient, 'dose': dose, 'slice': names[i]}

    def name(self, idx):
        m = self.meta(idx)
        return '%s_%s_%s_%s' % (m['region'], m['patient'], m['dose'].replace('%', 'pct'), m['slice'])


def gaussian_window(size=11, sigma=1.5):
    c = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    k = torch.exp(-(c ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :])[None, None, ...]


def ssim_windowed(pred, target, window, max_val=1.0):
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    pad = window.shape[-1] // 2
    mu_p = F.conv2d(pred, window, padding=pad)
    mu_t = F.conv2d(target, window, padding=pad)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sp = F.conv2d(pred * pred, window, padding=pad) - mu_p2
    st = F.conv2d(target * target, window, padding=pad) - mu_t2
    spt = F.conv2d(pred * target, window, padding=pad) - mu_pt
    num = (2 * mu_pt + c1) * (2 * spt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sp + st + c2)
    return float((num / den)[..., pad:-pad, pad:-pad].mean())


def cd_to_hu(x01):
    return x01 * (CD_HI - CD_LO) + CD_LO


def fd_scale(hu):
    """HU into FoundDiff's [0,1] window, so both models score identically."""
    return ((hu - FD_LO) / (FD_HI - FD_LO)).clamp(0.0, 1.0)


def cd_native(hu):
    """CoreDiff's own scoring window: HU clipped to [-1000,1000] -> [0,1]."""
    return ((hu.clamp(-1000.0, 1000.0) + 1000.0) / 2000.0)


@torch.no_grad()
def metrics(pred_hu, target_hu, window):
    a_all, b_all = fd_scale(pred_hu), fd_scale(target_hu)
    c_all, d_all = cd_native(pred_hu), cd_native(target_hu)
    out = []
    for i in range(pred_hu.shape[0]):
        a, b = a_all[i:i + 1].float(), b_all[i:i + 1].float()
        mse = F.mse_loss(a, b).clamp(min=1e-12)
        c, d = c_all[i:i + 1].float(), d_all[i:i + 1].float()
        mse_cd = F.mse_loss(c, d).clamp(min=1e-12)
        out.append({
            'psnr': float(10.0 * torch.log10(1.0 / mse)),
            'ssim': ssim_windowed(a, b, window),
            'rmse_hu': float(mse.sqrt()) * (FD_HI - FD_LO),
            'psnr_cdwin': float(10.0 * torch.log10(1.0 / mse_cd)),
            'ssim_cdwin': ssim_windowed(c, d, window),
        })
    return out


def summarise(rows, key_fn, label, fh):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    fh.write('\n%s\n' % label)
    fh.write('%-20s %6s | %9s %8s %9s | %9s %8s %9s | %8s %8s %9s\n' % (
        'group', 'n', 'PSNR_HU', 'SSIM', 'RMSE_HU',
        'PSNRid_HU', 'SSIMid', 'RMSEid_HU', 'dPSNR', 'dSSIM', 'dRMSE_HU'))
    fh.write('-' * 124 + '\n')

    def sk(k):
        tail = k.split('/')[-1]
        return (k.split('/')[0], float(tail[:-1])) if tail.endswith('%') else (k, 0.0)

    for k in sorted(groups, key=sk):
        g = groups[k]
        m = lambda key: float(np.mean([r[key] for r in g]))
        fh.write('%-20s %6d | %9.3f %8.4f %9.2f | %9.3f %8.4f %9.2f | %+8.3f %+8.4f %+9.2f\n' % (
            k, len(g), m('psnr'), m('ssim'), m('rmse_hu'),
            m('psnr_id'), m('ssim_id'), m('rmse_hu_id'),
            m('psnr') - m('psnr_id'), m('ssim') - m('ssim_id'),
            m('rmse_hu') - m('rmse_hu_id')))
    fh.flush()


def main():
    args = parse_args()
    torch.manual_seed(10)
    np.random.seed(10)
    os.makedirs(args.out_dir, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = Diffusion(denoise_fn=Network(in_channels=3, context=True),
                      image_size=512, timesteps=args.T, context=True).to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=False))
    model.eval()
    print('loaded %s' % args.ckpt, flush=True)

    ds = TripletDataset()
    if len(ds) == 0:
        sys.exit('ERROR: empty dataset -- check CD_TEST_ROOT')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        pin_memory=True, num_workers=int(os.environ.get('CD_WORKERS', '3')))
    window = gaussian_window().to(dev)

    rows, idx, t0 = [], 0, time.time()
    for src, tgt in loader:
        src, tgt = src.to(dev), tgt.to(dev)
        gen, _, _ = model.sample(batch_size=src.shape[0], img=src, t=args.T,
                                 sampling_routine='ddim', n_iter=args.n_iter,
                                 start_adjust_iter=args.start_adjust_iter)
        pred_hu = cd_to_hu(gen.clamp(0, 1))
        tgt_hu = cd_to_hu(tgt)
        ident_hu = cd_to_hu(src[:, 1:2])          # centre slice, untouched

        mm = metrics(pred_hu, tgt_hu, window)
        mi = metrics(ident_hu, tgt_hu, window)
        for j in range(src.shape[0]):
            rec = dict(ds.meta(idx))
            rec.update(mm[j])
            rec.update({k + '_id': v for k, v in mi[j].items()})
            rows.append(rec)
            if args.save_npy:
                np.save(os.path.join(args.out_dir, ds.name(idx)),
                        gen[j, 0].detach().cpu().numpy())
            idx += 1
        if idx % (args.batch_size * 20) < args.batch_size:
            el = time.time() - t0
            print('  %d/%d  %.2fs/slice  eta %.1f min'
                  % (idx, len(ds), el / idx, (len(ds) - idx) * el / idx / 60), flush=True)

    with open(os.path.join(args.out_dir, 'per_slice.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    txt = os.path.join(args.out_dir, 'summary.txt')
    with open(txt, 'w') as fh:
        fh.write('CoreDiff (released ema_model-150000, Mayo2016 25%% dose, %d DDIM steps)\n' % args.T)
        fh.write('test root: %s\n' % os.environ['CD_TEST_ROOT'])
        fh.write('%d triplets, %d patients.\n' % (len(rows), len(set(r['patient'] for r in rows))))
        fh.write('METRICS IN HOUNSFIELD UNITS, scored identically to the FoundDiff tables:\n')
        fh.write('  PSNR data range 3000 HU, both images clipped to HU [-1000, 2000];\n')
        fh.write('  SSIM 11x11 Gaussian-windowed, valid region; RMSE in true HU.\n')
        fh.write('  *id = identity baseline (the low-dose centre slice, untouched).\n')
        summarise(rows, lambda r: 'ALL', 'OVERALL', fh)
        summarise(rows, lambda r: r['dose'], 'BY DOSE', fh)
        summarise(rows, lambda r: r['region'], 'BY REGION', fh)
        summarise(rows, lambda r: '%s/%s' % (r['region'], r['dose']), 'BY REGION x DOSE', fh)
    print(open(txt).read())


if __name__ == '__main__':
    main()
