"""Evaluate the released RED-CNN checkpoint on the Dose-Flow held-out archives.

Scored with the same code as CoreDiff/eval_corediff.py and FoundDiff/eval_founddiff.py
so the tables are directly comparable: predictions are returned to Hounsfield
units, clipped to HU [-1000, 2000], and scored with PSNR over a 3000 HU data
range, 11x11 Gaussian-windowed SSIM (valid region) and RMSE in HU, each beside
the identity baseline (the low-dose input scored unchanged).

RED-CNN (Chen et al., 2017) is the classic supervised CNN baseline.  The
checkpoint in save/REDCNN_100000iter.ckpt follows SSinyu's implementation,
trained on the 2016 Mayo abdomen quarter-dose data with inputs normalised as
(HU + 1024) / 4096.

    RC_TEST_ROOT=/home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched \
    python eval_redcnn.py --out_dir results_rc_heldout_matched
"""
import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NORM_LO, NORM_HI = -1024.0, 3072.0     # RED-CNN's training normalisation
FD_LO, FD_HI = -1000.0, 2000.0         # comparable-score window (FoundDiff/CoreDiff tables)


class RED_CNN(nn.Module):
    def __init__(self, out_ch=96):
        super().__init__()
        self.conv1 = nn.Conv2d(1, out_ch, 5)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 5)
        self.conv3 = nn.Conv2d(out_ch, out_ch, 5)
        self.conv4 = nn.Conv2d(out_ch, out_ch, 5)
        self.conv5 = nn.Conv2d(out_ch, out_ch, 5)
        self.tconv1 = nn.ConvTranspose2d(out_ch, out_ch, 5)
        self.tconv2 = nn.ConvTranspose2d(out_ch, out_ch, 5)
        self.tconv3 = nn.ConvTranspose2d(out_ch, out_ch, 5)
        self.tconv4 = nn.ConvTranspose2d(out_ch, out_ch, 5)
        self.tconv5 = nn.ConvTranspose2d(out_ch, 1, 5)
        self.relu = nn.ReLU()

    def forward(self, x):
        r1 = x
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out)); r2 = out
        out = self.relu(self.conv3(out))
        out = self.relu(self.conv4(out)); r3 = out
        out = self.relu(self.conv5(out))
        out = self.tconv1(out); out = out + r3
        out = self.tconv2(self.relu(out))
        out = self.tconv3(self.relu(out)); out = out + r2
        out = self.tconv4(self.relu(out))
        out = self.tconv5(self.relu(out)); out = out + r1
        return self.relu(out)


def gaussian_window(size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    k = torch.exp(-(coords ** 2) / (2 * sigma ** 2)); k = k / k.sum()
    return (k[:, None] * k[None, :])[None, None, ...]


def ssim_windowed(pred, target, window, max_val=1.0):
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    pad = window.shape[-1] // 2
    mu_p = F.conv2d(pred, window, padding=pad); mu_t = F.conv2d(target, window, padding=pad)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sig_p = F.conv2d(pred * pred, window, padding=pad) - mu_p2
    sig_t = F.conv2d(target * target, window, padding=pad) - mu_t2
    sig_pt = F.conv2d(pred * target, window, padding=pad) - mu_pt
    num = (2 * mu_pt + c1) * (2 * sig_pt + c2); den = (mu_p2 + mu_t2 + c1) * (sig_p + sig_t + c2)
    return float((num / den)[..., pad:-pad, pad:-pad].mean())


def psnr(pred, target, max_val=1.0):
    mse = F.mse_loss(pred, target).clamp(min=1e-12)
    return float(10.0 * torch.log10(max_val ** 2 / mse))


def score_hu(pred_hu, tgt_hu, window):
    """PSNR/SSIM in the [-1000,2000] HU window scaled to [0,1]; RMSE in true HU."""
    p = ((pred_hu.clamp(FD_LO, FD_HI) - FD_LO) / (FD_HI - FD_LO))
    t = ((tgt_hu.clamp(FD_LO, FD_HI) - FD_LO) / (FD_HI - FD_LO))
    rmse = float(torch.sqrt(F.mse_loss(pred_hu.clamp(FD_LO, FD_HI), tgt_hu.clamp(FD_LO, FD_HI))))
    return psnr(p, t), ssim_windowed(p, t, window), rmse


def collect(root, per_patient, want_doses, want_regions):
    items = []
    for region in sorted(os.listdir(root)):
        rdir = os.path.join(root, region)
        if not os.path.isdir(rdir) or (want_regions and region not in want_regions):
            continue
        for patient in sorted(os.listdir(rdir)):
            pdir = os.path.join(rdir, patient)
            hdct = os.path.join(pdir, 'HDCT_npy')
            if not os.path.isdir(hdct):
                continue
            doses = sorted((d for d in os.listdir(pdir) if d.endswith('%') and d != '100%'),
                           key=lambda d: float(d[:-1]))
            if want_doses:
                doses = [d for d in doses if d in want_doses]
            names = sorted(os.listdir(hdct))
            if per_patient and len(names) > per_patient:
                step = len(names) / float(per_patient)
                names = [names[int(i * step)] for i in range(per_patient)]
            for dose in doses:
                for n in names:
                    if os.path.exists(os.path.join(pdir, dose, n)):
                        items.append((region, patient, dose, n, os.path.join(pdir, dose, n), os.path.join(hdct, n)))
    return items


def fmt_table(rows, key_fn, title):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    out = [title, f"{'group':24s} {'n':>5s} | {'PSNR_HU':>8s} {'SSIM':>7s} {'RMSE_HU':>8s} | {'PSNRid_HU':>9s} {'SSIMid':>7s} {'RMSEid_HU':>9s} | {'dPSNR':>7s} {'dSSIM':>7s} {'dRMSE_HU':>8s}",
           '-' * 124]
    for g in sorted(groups, key=lambda s: (s.split('/')[0], float(s.split('/')[-1].rstrip('%')) if s.split('/')[-1].rstrip('%').replace('.', '').isdigit() else -1)):
        rs = groups[g]
        m = lambda k: float(np.mean([r[k] for r in rs]))
        out.append(f"{g:24s} {len(rs):5d} | {m('psnr'):8.3f} {m('ssim'):7.4f} {m('rmse_hu'):8.2f} | {m('psnr_id'):9.3f} {m('ssim_id'):7.4f} {m('rmse_hu_id'):9.2f} | {m('psnr')-m('psnr_id'):+7.3f} {m('ssim')-m('ssim_id'):+7.4f} {m('rmse_hu')-m('rmse_hu_id'):+8.2f}")
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'save', 'REDCNN_100000iter.ckpt'))
    ap.add_argument('--out_dir', default='results_redcnn')
    ap.add_argument('--batch_size', type=int, default=8)
    args = ap.parse_args()
    root = os.environ['RC_TEST_ROOT']
    want_d = [d.strip() for d in os.environ.get('RC_DOSES', '').split(',') if d.strip()] or None
    want_r = [r.strip() for r in os.environ.get('RC_REGIONS', '').split(',') if r.strip()] or None
    per_patient = int(os.environ.get('RC_SLICES_PER_PATIENT', '0'))

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = RED_CNN().to(dev)
    sd = torch.load(args.ckpt, map_location='cpu')
    net.load_state_dict(sd, strict=True); net.eval()
    print(f"loaded {args.ckpt} ({sum(p.numel() for p in net.parameters()):,} params) on {dev}")

    items = collect(root, per_patient, want_d, want_r)
    print(f"[RED-CNN] {root} -> {len(items)} slices")
    window = gaussian_window().to(dev)
    rows = []; t0 = time.time()
    with torch.no_grad():
        for b in range(0, len(items), args.batch_size):
            batch = items[b:b + args.batch_size]
            ld = torch.from_numpy(np.stack([np.load(it[4]).astype(np.float32) for it in batch]))[:, None].to(dev)
            hd = torch.from_numpy(np.stack([np.load(it[5]).astype(np.float32) for it in batch]))[:, None].to(dev)
            x = (ld.clamp(NORM_LO, NORM_HI) - NORM_LO) / (NORM_HI - NORM_LO)
            pred = net(x) * (NORM_HI - NORM_LO) + NORM_LO
            for i, it in enumerate(batch):
                p, s, r = score_hu(pred[i:i + 1], hd[i:i + 1], window)
                pi, si, ri = score_hu(ld[i:i + 1], hd[i:i + 1], window)
                rows.append(dict(region=it[0], patient=it[1], dose=it[2], slice=it[3],
                                 psnr=p, ssim=s, rmse_hu=r, psnr_id=pi, ssim_id=si, rmse_hu_id=ri))
            if (b // args.batch_size) % 20 == 0:
                el = time.time() - t0; done = b + len(batch)
                print(f"  {done}/{len(items)}  {el/done:.3f}s/slice  eta {(len(items)-done)*el/done/60:.1f} min", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'per_slice.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    head = (f"RED-CNN (released REDCNN_100000iter, Mayo2016 25% dose, single pass)\ntest root: {root}\n"
            f"{len(rows)} slices, {len(set(r['patient'] for r in rows))} patients.\n"
            "METRICS IN HOUNSFIELD UNITS, scored identically to the CoreDiff/FoundDiff tables:\n"
            "  PSNR data range 3000 HU, both images clipped to HU [-1000, 2000];\n"
            "  SSIM 11x11 Gaussian-windowed, valid region; RMSE in true HU.\n"
            "  *id = identity baseline (the low-dose input, untouched).\n\n")
    text = head + fmt_table(rows, lambda r: 'ALL', 'OVERALL') + '\n' + fmt_table(rows, lambda r: r['dose'], 'BY DOSE') + '\n' \
        + fmt_table(rows, lambda r: r['region'], 'BY REGION') + '\n' + fmt_table(rows, lambda r: f"{r['region']}/{r['dose']}", 'BY REGION x DOSE')
    open(os.path.join(args.out_dir, 'summary.txt'), 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
