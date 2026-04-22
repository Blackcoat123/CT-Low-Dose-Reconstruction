# FoundDiff

This repository now contains two parallel conditioning pipelines for low-dose CT denoising:

- the original reference path: `train.py` + `src/DADiff.py` + the legacy CLIP-conditioned diffusion setup
- a new modular path that supports both residual diffusion and rectified flow with either DA-CLIP or the custom MedSAM/ViT pretraining stack

The legacy reference path remains available. The new work is additive and lives in separate modules and entry scripts.

## What Was Added

### New modular conditioning + pipeline modules

- `src/da_conditioning.py`
  - shared conditioning contract
  - `ConditioningOutput(score, ea, ed)`
  - optional trainable projection heads for embedding alignment
- `src/da_clip.py`
  - DA-CLIP wrapper
  - exposes `Ea` and `Ed` cleanly from the existing CLIP checkpoint
- `src/da_pretrained.py`
  - MedSAM + ViT conditioning wrapper built around the custom pretraining stack from `pretrain.py`
  - includes a CPU-safe MedSAM image-encoder loader for the new modular path
- `src/da_backbone.py`
  - reusable conditioned U-Net backbone used by both diffusion and flow
  - keeps the DA-Diff conditioning layout with `Ed` in the time/prompt path and `Ea` as cross-attention context
- `src/da_diffusion.py`
  - modular residual-diffusion pipeline mirroring the behavior of `src/DADiff.py`
- `src/daflow.py`
  - rectified-flow implementation for the same conditioned backbone
- `src/pipeline_trainer.py`
  - shared trainer/evaluation loop for the new entry scripts

### New dataset adapter

- `data/pdf_dataset_adapter.py`
  - wraps the existing `data/pdf_dataset.py`
  - exposes:
    - `target`
    - `input`
    - `dose_label`
    - `dose_value`
    - `body_part`
    - `patient_id`
    - `dose_dir`
    - `sample_name`

### New training entry scripts

- `medsem-flow.py`
  - custom pretrained conditioner from `pretrain.py`
  - flow-based denoising via `src/daflow.py`
- `medsem-diff.py`
  - custom pretrained conditioner from `pretrain.py`
  - residual diffusion via `src/da_diffusion.py`
- `clip-flow.py`
  - DA-CLIP conditioner from `src/da_clip.py`
  - flow-based denoising via `src/daflow.py`

## What Was Changed

### Legacy reference path kept intact

The following reference path is still present and usable:

- `train.py`
- `src/DADiff.py`
- the original CLIP + diffusion setup

The new work does not replace that path. It adds a clean, swappable pipeline alongside it.

### Modular restructuring

The new path separates the project into:

- conditioning
- backbone
- pipeline math
- trainer
- dataset adapter
- script entrypoints

This makes it possible to swap:

- CLIP vs custom MedSAM/ViT conditioning
- diffusion vs flow denoising

without changing the original training script.

### Minimal compatibility fixes

To keep the new stack runnable in `myenv`, two small compatibility fixes were also applied:

- `data/transforms.py`
  - `skimage` imports were made optional so dataset loading does not fail when `scikit-image` is absent
- `src/pipeline_trainer.py`
  - the new trainer no longer depends on the legacy `src/util.py` / `kornia` metric stack
  - lightweight local PSNR / SSIM / RMSE helpers are used instead

## Architecture Notes

### How `src/daflow.py` mirrors `src/DADiff.py`

The new flow pipeline keeps the same conditioning concepts used in DA-Diff:

- `Ed`
  - fed into the prompt / timestep modulation path
- `Ea`
  - reshaped as context and passed into the same cross-attention-style interface
- shared conditioned U-Net backbone
  - implemented in `src/da_backbone.py`

So the backbone and conditioning structure stay aligned with DA-Diff, while the generative objective changes.

### Diffusion vs flow

Residual diffusion in `src/da_diffusion.py`:

- follows the residual noising formulation used by DA-Diff
- predicts residuals
- supports DDPM-style and DDIM-style sampling

Rectified flow in `src/daflow.py`:

- starts from `x0 = x_input + sqrt(sum_scale) * eps`
- sets `x1 = x_start`
- samples `t ~ Uniform(0, 1)`
- trains on velocity:
  - `x_t = (1 - t) * x0 + t * x1`
  - target `v = x1 - x0`
- samples with fixed-step Euler integration from `t=0` to `t=1`

## Embedding Alignment

### Verified dimensions

The supplied checkpoints match the dimensions expected by DA-Diff:

- DA-CLIP path
  - `Ed = 1024`
  - `Ea = 256`
- custom pretraining path
  - `medclip_head1 -> Ed = 1024`
  - `attn_pool -> Ea = 256`

### Projection head result

For the provided checkpoints:

- no projection head is active
- alignment mode is `identity`

### Projection head implementation

Alignment is implemented in `src/da_conditioning.py`:

- if dimensions match:
  - `nn.Identity()`
- if dimensions mismatch in future checkpoints:
  - a trainable `nn.Linear(in_dim, out_dim)` is created
  - Xavier-uniform weight init
  - zero bias init

Only the projection layer would be newly trained in the mismatch case. The original pretrained weights remain frozen.

## Checkpoint Defaults

The new scripts use these defaults unless overridden:

- DA-CLIP head checkpoint:
  - `checkpoints/daclip_clip_train/best_model.pth`
- CLIP backbone:
  - `/home/teaching/.cache/clip/RN50.pt`
- custom pretraining checkpoint:
  - `pretrain_output/pretrain_best_ep007.pth`
- MedSAM checkpoint:
  - `/DATA/grp9/models/FoundDiff/medsam_vit_b.pth`

## How To Run

Activate the tested environment:

```bash
source /DATA/grp9/miniconda3/etc/profile.d/conda.sh
conda activate myenv
```

### 1. MedSEM + Flow

```bash
python medsem-flow.py \
  --name medsem_flow_run \
  --is_train
```

### 2. MedSEM + Diffusion

```bash
python medsem-diff.py \
  --name medsem_diff_run \
  --is_train
```

### 3. DA-CLIP + Flow

```bash
python clip-flow.py \
  --name clip_flow_run \
  --is_train
```

### Optional checkpoint overrides

```bash
python medsem-flow.py \
  --name medsem_flow_run \
  --is_train \
  --pretrain_ckpt /path/to/pretrain_best_ep007.pth \
  --medsam_ckpt /path/to/medsam_vit_b.pth
```

```bash
python clip-flow.py \
  --name clip_flow_run \
  --is_train \
  --daclip_ckpt /path/to/best_model.pth \
  --clip_backbone_path /path/to/RN50.pt
```

## Testing Notes

### Smoke-test environment

All final smoke tests were run in:

- `myenv`

### Commands that were run

```bash
source /DATA/grp9/miniconda3/etc/profile.d/conda.sh && conda activate myenv && timeout 180 python -u clip-flow.py --name smoke_clip_flow_myenv --is_train --train_num_steps 1 --train_batch_size 1 --num_workers 0 --save_and_sample_every 0 --test_every 0 --log_every 1 --image_size 128
```

```bash
source /DATA/grp9/miniconda3/etc/profile.d/conda.sh && conda activate myenv && timeout 180 python -u medsem-diff.py --name smoke_medsem_diff_myenv --is_train --train_num_steps 1 --train_batch_size 1 --num_workers 0 --save_and_sample_every 0 --test_every 0 --log_every 1 --image_size 128 --sampling_timesteps 2
```

```bash
source /DATA/grp9/miniconda3/etc/profile.d/conda.sh && conda activate myenv && timeout 180 python -u medsem-flow.py --name smoke_medsem_flow_myenv --is_train --train_num_steps 1 --train_batch_size 1 --num_workers 0 --save_and_sample_every 0 --test_every 0 --log_every 1 --image_size 128
```

### Result

All three scripts completed:

- dataset construction
- model initialization
- forward pass
- backward pass
- optimizer step
- finite loss logging
- checkpoint save

Generated smoke outputs:

- `checkpoints/smoke_clip_flow_myenv/train.log`
- `checkpoints/smoke_clip_flow_myenv/sample/model-1.pt`
- `checkpoints/smoke_medsem_diff_myenv/train.log`
- `checkpoints/smoke_medsem_diff_myenv/sample/model-1.pt`
- `checkpoints/smoke_medsem_flow_myenv/train.log`
- `checkpoints/smoke_medsem_flow_myenv/sample/model-1.pt`

### Bugs encountered and fixes applied

1. MedSAM checkpoint loading was not CPU-safe in the original `segment_anything` builder.

- issue:
  - the package loader used `torch.load(...)` without `map_location='cpu'`
  - this broke CPU fallback and made initialization brittle
- fix:
  - `src/da_pretrained.py` now builds only the MedSAM image encoder and loads `image_encoder.*` weights with a CPU-safe checkpoint loader

2. `myenv` did not include `scikit-image`.

- issue:
  - dataset transforms could fail on import
- fix:
  - `data/transforms.py` now treats `skimage` as optional

3. `myenv` did not include `kornia`.

- issue:
  - the new trainer originally inherited metric dependencies from the legacy utility stack
- fix:
  - `src/pipeline_trainer.py` now uses local PSNR / SSIM / RMSE helpers instead of depending on `kornia`

### Remaining notes

- `segment_anything` is required for the MedSEM scripts
- `myenv` already contains the required package set for the tested runs
- the VMamba selective scan CUDA extension was not available during testing, so the code used the slower Python fallback path from `src/emamba2.py`
