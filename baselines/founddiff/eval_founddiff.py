"""Evaluate the released FoundDiff checkpoint on the Dose-Flow held-out test set.

Trainer.test() in src/DADiff.py cannot be reused: it slices its metric list with
hard-coded counts (290/637/159 slices for abdomen/lung/head) that belong to the
authors' own Mayo split.  This script keeps FoundDiff's model construction and
sampling path byte-for-byte, but iterates our split and groups the metrics by
region and dose, alongside the identity baseline (the score of returning the
low-dose input unchanged).
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

import torch.nn.functional as F

from src.DADiff import ResidualDiffusion, Trainer, UnetRes, set_seed

# FoundDiff normalises HU -> [0,1] over [-1000, 2000] (data/transforms.Normalize).
# The Dose-Flow evaluator windows over level -500 / width 3000, i.e. HU
# [-2000, 1000].  Both are 3000 HU wide, so PSNR on the two scales is directly
# comparable; only the clipped tails differ.  We report both.
FD_LO, FD_HI = -1000.0, 2000.0          # FoundDiff's native scale
DF_LO, DF_HI = -2000.0, 1000.0          # Dose-Flow evaluator's window


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', type=str, default='FoundDiff')
    p.add_argument('--epoch', type=int, default=400)
    p.add_argument('--sampling_timesteps', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--out_dir', type=str, default='results_heldout')
    p.add_argument('--save_npy', action='store_true')
    return p.parse_args()


def gaussian_window(size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    k = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return (k[:, None] * k[None, :])[None, None, ...]


def ssim_windowed(pred, target, window, max_val=1.0):
    """Standard 11x11 Gaussian-windowed SSIM, cropped to the valid region.

    src.util.compute_ssim cannot be used: it calls kornia's filter2d with a 4D
    kernel, which kornia >= 0.8 rejects.  This is the same implementation the
    Dose-Flow evaluator uses, which agrees with skimage's
    structural_similarity(gaussian_weights=True, sigma=1.5,
    use_sample_covariance=False) to ~1e-6.
    """
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    pad = window.shape[-1] // 2
    mu_p = F.conv2d(pred, window, padding=pad)
    mu_t = F.conv2d(target, window, padding=pad)
    mu_p2, mu_t2, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t
    sig_p = F.conv2d(pred * pred, window, padding=pad) - mu_p2
    sig_t = F.conv2d(target * target, window, padding=pad) - mu_t2
    sig_pt = F.conv2d(pred * target, window, padding=pad) - mu_pt
    num = (2 * mu_pt + c1) * (2 * sig_pt + c2)
    den = (mu_p2 + mu_t2 + c1) * (sig_p + sig_t + c2)
    return float((num / den)[..., pad:-pad, pad:-pad].mean())


def to_hu(x01):
    """FoundDiff's [0,1] tensor back to Hounsfield units."""
    return x01 * (FD_HI - FD_LO) + FD_LO


def df_window(hu):
    """Hounsfield units into the Dose-Flow evaluator's [0,1] window."""
    return ((hu - DF_LO) / (DF_HI - DF_LO)).clamp(0.0, 1.0)


@torch.no_grad()
def per_slice_metrics(pred, target, window):
    """PSNR / SSIM / RMSE per item of a (B,1,H,W) batch, on both scales."""
    pred_df, target_df = df_window(to_hu(pred)), df_window(to_hu(target))
    out = []
    for i in range(pred.shape[0]):
        a, b = pred[i:i + 1].float(), target[i:i + 1].float()
        mse = F.mse_loss(a, b).clamp(min=1e-12)
        c, d = pred_df[i:i + 1].float(), target_df[i:i + 1].float()
        mse_df = F.mse_loss(c, d).clamp(min=1e-12)
        out.append({
            'psnr': float(10.0 * torch.log10(1.0 / mse)),
            'ssim': ssim_windowed(a, b, window),
            'rmse': float(mse.sqrt()),
            # normalized [0,1] spans FD_HI-FD_LO = 3000 HU, so RMSE scales linearly
            'rmse_hu': float(mse.sqrt()) * (FD_HI - FD_LO),
            'psnr_dfwin': float(10.0 * torch.log10(1.0 / mse_df)),
            'ssim_dfwin': ssim_windowed(c, d, window),
        })
    return out


def summarise_hu(rows, key_fn, label, fh):
    """Summary in Hounsfield units.

    The network's representable range is HU [-1000, 2000]; both prediction and
    target are clipped to it, so RMSE_HU is a true HU error and PSNR_HU uses a
    data range of 3000 HU (which makes it numerically identical to PSNR on the
    normalized [0,1] scale).
    """
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)

    fh.write('\n%s\n' % label)
    fh.write('%-20s %6s | %9s %8s %9s | %9s %8s %9s | %8s %8s %9s\n' % (
        'group', 'n',
        'PSNR_HU', 'SSIM', 'RMSE_HU',
        'PSNRid_HU', 'SSIMid', 'RMSEid_HU',
        'dPSNR', 'dSSIM', 'dRMSE_HU'))
    fh.write('-' * 124 + '\n')

    def sort_key(k):
        tail = k.split('/')[-1]
        return (k.split('/')[0], float(tail[:-1])) if tail.endswith('%') else (k, 0.0)

    for k in sorted(groups, key=sort_key):
        g = groups[k]
        m = lambda key: float(np.mean([r[key] for r in g]))
        psnr, ssim, rmse = m('psnr'), m('ssim'), m('rmse_hu')
        ipsnr, issim, irmse = m('psnr_id'), m('ssim_id'), m('rmse_hu_id')
        fh.write('%-20s %6d | %9.3f %8.4f %9.2f | %9.3f %8.4f %9.2f | %+8.3f %+8.4f %+9.2f\n' % (
            k, len(g), psnr, ssim, rmse, ipsnr, issim, irmse,
            psnr - ipsnr, ssim - issim, rmse - irmse))
    fh.flush()


def summarise(rows, key_fn, label, fh):
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)

    fh.write('\n%s\n' % label)
    fh.write('%-20s %6s | %7s %7s %7s | %7s %7s | %7s %7s | %7s %7s\n' % (
        'group', 'n',
        'PSNR', 'SSIM', 'RMSE',
        'PSNRid', 'SSIMid',
        'dPSNR', 'dSSIM',
        'PSNRw', 'PSNRwid'))
    fh.write('-' * 116 + '\n')

    def sort_key(k):
        tail = k.split('/')[-1]
        return (k.split('/')[0], float(tail[:-1])) if tail.endswith('%') else (k, 0.0)

    for k in sorted(groups, key=sort_key):
        g = groups[k]
        m = lambda key: float(np.mean([r[key] for r in g]))
        psnr, ssim, rmse = m('psnr'), m('ssim'), m('rmse')
        ipsnr, issim = m('psnr_id'), m('ssim_id')
        wpsnr, wipsnr = m('psnr_dfwin'), m('psnr_dfwin_id')
        fh.write('%-20s %6d | %7.3f %7.4f %7.5f | %7.3f %7.4f | %+7.3f %+7.4f | %7.3f %7.3f\n' % (
            k, len(g), psnr, ssim, rmse, ipsnr, issim,
            psnr - ipsnr, ssim - issim, wpsnr, wipsnr))
    fh.flush()


def main():
    args = parse_args()
    set_seed(10)

    checkpoint_folder = 'checkpoints/' + args.name
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- model: identical construction to train.py -------------------------
    condition, input_condition, input_condition_mask = True, False, False
    num_unet, objective, test_res_or_noise = 1, 'pred_res', 'res'

    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=num_unet,
        condition=condition,
        input_condition=input_condition,
        objective=objective,
        test_res_or_noise=test_res_or_noise,
    )
    diffusion = ResidualDiffusion(
        model,
        image_size=512,
        timesteps=1000,
        sampling_timesteps=args.sampling_timesteps,
        objective=objective,
        loss_type='l2',
        condition=condition,
        sum_scale=0.01,
        input_condition=input_condition,
        input_condition_mask=input_condition_mask,
        test_res_or_noise=test_res_or_noise,
    )

    class _Opt:
        is_train = False
    trainer = Trainer(
        _Opt(), diffusion, '',
        train_batch_size=1,
        num_samples=1,
        train_lr=2e-4,
        train_num_steps=1,
        gradient_accumulate_every=2,
        ema_decay=0.995,
        amp=False,
        convert_image_to='RGB',
        condition=condition,
        save_and_sample_every=1000,
        equalizeHist=False,
        crop_patch=False,
        generation=True,
        num_unet=num_unet,
        checkpoint_folder=checkpoint_folder,
        is_train=False,
        train_logger=None,
    )
    trainer.load(args.epoch)
    device = trainer.device
    # Trainer only prepares self.model through accelerate; self.ema is built
    # before that and its `.to(self.device)` in load() is commented out, so the
    # EMA weights (and the diffusion buffers read via self.betas.device) would
    # otherwise stay on CPU while the inputs are on the GPU.
    trainer.ema.to(device)
    ema_model = trainer.ema.ema_model
    ema_model.eval()

    ds = trainer.sample_dataset
    if len(ds) == 0:
        sys.exit('ERROR: test dataset is empty -- check FD_TEST_ROOT')
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        pin_memory=True,
                        num_workers=int(os.environ.get('FD_WORKERS', '3')))

    window = gaussian_window().to(device)

    print('evaluating %d slices, batch=%d, sampling_timesteps=%d'
          % (len(ds), args.batch_size, args.sampling_timesteps), flush=True)

    rows = []
    idx = 0
    t0 = time.time()
    for target, source in loader:
        target = target.to(device)
        source = source.to(device)

        pred = ema_model.sample([source], batch_size=source.shape[0], last=True)[-1]
        pred = pred.clamp(0, 1)

        model_m = per_slice_metrics(pred, target, window)
        ident_m = per_slice_metrics(source, target, window)

        for j in range(source.shape[0]):
            meta = ds.meta(idx)
            rec = {
                'region': meta['region'], 'patient': meta['patient'],
                'dose': meta['dose'], 'slice': meta['slice'],
            }
            rec.update(model_m[j])
            rec.update({k + '_id': v for k, v in ident_m[j].items()})
            rows.append(rec)
            if args.save_npy:
                np.save(os.path.join(args.out_dir, ds.load_name(idx)),
                        pred[j, 0].detach().cpu().numpy())
            idx += 1

        if idx % (args.batch_size * 10) < args.batch_size:
            el = time.time() - t0
            print('  %d/%d  %.2fs/slice  eta %.1f min'
                  % (idx, len(ds), el / max(idx, 1), (len(ds) - idx) * el / max(idx, 1) / 60),
                  flush=True)

    csv_path = os.path.join(args.out_dir, 'per_slice.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    txt_path = os.path.join(args.out_dir, 'summary.txt')
    with open(txt_path, 'w') as fh:
        fh.write('FoundDiff (model-%d, %d DDIM steps) on %s\n'
                 % (args.epoch, args.sampling_timesteps,
                    os.environ.get('FD_TEST_ROOT', ds.DEFAULT_ROOT)))
        fh.write('%d slices, %d patients.\n'
                 % (len(rows), len(set(r['patient'] for r in rows))))
        fh.write('PSNR/SSIM/RMSE are on FoundDiff\'s own scale: HU [-1000,2000] -> [0,1], '
                 'max_val=1.0.\n')
        fh.write('PSNRw is the same prediction re-scored in the Dose-Flow evaluator\'s '
                 'window (HU [-2000,1000] -> [0,1]) for a like-for-like comparison with\n'
                 'evaluation_results/*/matched_*.csv.  Both windows are 3000 HU wide.\n')
        fh.write('SSIM is 11x11 Gaussian-windowed, valid region only (agrees with skimage '
                 'to ~1e-6).\n')
        fh.write('*id columns are the identity baseline: the low-dose input scored '
                 'unchanged against the full-dose target.  dPSNR/dSSIM are the model\'s '
                 'gain over it.\n')

        fh.write('\n' + '=' * 124 + '\n')
        fh.write('METRICS IN HOUNSFIELD UNITS  (PSNR data range = 3000 HU, '
                 'both images clipped to HU [-1000, 2000])\n')
        fh.write('=' * 124 + '\n')
        summarise_hu(rows, lambda r: 'ALL', 'OVERALL', fh)
        summarise_hu(rows, lambda r: r['dose'], 'BY DOSE', fh)
        summarise_hu(rows, lambda r: r['region'], 'BY REGION', fh)
        summarise_hu(rows, lambda r: '%s/%s' % (r['region'], r['dose']), 'BY REGION x DOSE', fh)

        fh.write('\n' + '=' * 124 + '\n')
        fh.write('SAME RUN ON THE NORMALIZED [0,1] SCALE (for continuity with the '
                 'held-out tables)\n')
        fh.write('=' * 124 + '\n')
        summarise(rows, lambda r: 'ALL', 'OVERALL', fh)
        summarise(rows, lambda r: r['dose'], 'BY DOSE', fh)
        summarise(rows, lambda r: r['region'], 'BY REGION', fh)
        summarise(rows, lambda r: '%s/%s' % (r['region'], r['dose']), 'BY REGION x DOSE', fh)

    print(open(txt_path).read())
    print('wrote %s and %s' % (csv_path, txt_path))


if __name__ == '__main__':
    main()
