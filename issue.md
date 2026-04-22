# `B` Collapse to Zero in `pdf_dataset.py`

## Summary

This issue was caused by applying the same HU-style normalization to both:

- `A` = LDCT input
- `B` = HDCT target

In `PDFDataset`, raw LDCT files are HU-like, but raw HDCT files in this dataset are already stored in `[0, 1]`.

Because the shared normalization in `FoundDiff/data/transforms.py` subtracts `1024` and then rescales with `min_value = -1000`, `max_value = 2000`, the HDCT tensor `B` was driven completely below zero and then clipped to zero everywhere.

That is why:

- `A` stayed nonzero after `__getitem__`
- `B` became all zeros after `__getitem__`
- the saved `B_png` images were completely black

This report documents the cause, the evidence, and the implemented fix.

## Code Paths Involved

### 1. Pairing and tensor assignment in `PDFDataset`

In [pdf_dataset.py](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L106):

- `q_path` is loaded from `sample_pair['ldct_path']`
- `f_path` is loaded from `sample_pair['ndct_path']`
- `q_data = np.load(q_path).astype(np.float32)` at [pdf_dataset.py:111](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L111)
- `f_data = np.load(f_path).astype(np.float32)` at [pdf_dataset.py:112](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L112)

Then in the same function:

- `A = q_data` at [pdf_dataset.py:126](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L126)
- `B = f_data` at [pdf_dataset.py:127](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L127)
- the dataset returns `return [B, A]` at [pdf_dataset.py:133](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L133)

So `B` always comes from the matching `HDCT_npy` slice.

### 2. Shared transform application that activated the issue

In [pdf_dataset.py](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L119):

- `q_data = self.transforms[0](q_data)` at [pdf_dataset.py:120](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L120)
- `f_data = self.transforms[1](f_data)` at [pdf_dataset.py:121](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L121)

This is the central handoff point where the transform pipelines affect `A` and `B`.

### 3. Normalization function that created the zeroing

The actual destructive logic is in [transforms.py](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L572):

- `m = m - 1024` at [transforms.py:583](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L583)
- `norm_0_1 = (m - self.min_value) / self.value_range` at [transforms.py:586](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L586)
- `np.clip(norm_0_1, 0, 1)` at [transforms.py:587](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L587)

The transform parameters used in `pdf_dataset.py` are:

- `min_value = -1000` at [pdf_dataset.py:210](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L210)
- `max_value = 2000` at [pdf_dataset.py:211](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L211)

### 4. `ToTensor` is not causing the issue

The conversion step in [transforms.py](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L618):

- only checks dimensionality at [transforms.py:628](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L628)
- optionally expands a channel dimension at [transforms.py:631](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L631)
- converts to `torch.Tensor` at [transforms.py:634](/DATA/grp9/models/model1/FoundDiff/data/transforms.py#L634)

`ToTensor` does not zero the image. It only wraps the already transformed NumPy array into a tensor.

### 5. Debug PNG saving is not causing the issue

The PNG save logic is in [pdf_dataset.py](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L135):

- `_to_vis_uint8()` computes min/max at [pdf_dataset.py:143](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L143)
- if the image is constant, it returns zeros at [pdf_dataset.py:145](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L145)
- `_save_pair_pngs()` writes `A_png` and `B_png` at [pdf_dataset.py:162](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L162)

This code correctly renders a constant-zero `B` as black, but it does not create the collapse. It only exposes it.

## How the Issue Happened

### Raw data conventions are mixed

Observed from the current dataset:

- `HDCT_npy` files are already in `[0, 1]`
- LDCT dose folders like `50%`, `25%`, `10%`, `5%` are HU-like

Multi-file evidence from 20 sampled files per folder:

- `HDCT_npy`: min range `(0.0, 0.0)`, max range `(1.0, 1.0)`, mean range `(0.1465, 0.2219)`
- `50%`: min range `(-1244.9962, -1164.7473)`, max range `(1072.8998, 1774.6558)`
- `25%`: min range `(-1371.7224, -1230.6737)`, max range `(1123.6227, 1835.4685)`
- `10%`: min range `(-1637.0330, -1397.5999)`, max range `(1204.0870, 1756.2573)`
- `5%`: min range `(-2282.8608, -1578.6113)`, max range `(1283.7794, 2083.5889)`

So the raw storage conventions are not the same.

### Short proof of why `B` became all zeros

Before the fix, `B` used the same normalization path as `A`.

For `B in [0, 1]`, the normalization computes:

1. `m = B - 1024`
2. `norm_0_1 = (m - (-1000)) / 3000`
3. `norm_0_1 = (B - 24) / 3000`

Since `B in [0,1]`, then:

- `B - 24` is always negative
- therefore `(B - 24) / 3000` is always negative
- `np.clip(..., 0, 1)` makes every voxel exactly `0`

So the whole HDCT tensor becomes zero.

## Reproduced Evidence Before the Fix

Single-sample evidence for dataset index `0`:

- sample:
  - `ldct_path = /DATA/grp9/models/model1/FoundDiff/mayo_dataset/abdomen/L004/50%/slice_0000.npy`
  - `ndct_path = /DATA/grp9/models/model1/FoundDiff/mayo_dataset/abdomen/L004/HDCT_npy/slice_0000.npy`

Raw values:

- raw `A`: min `-1168.68798828125`, max `1244.9884033203125`, mean `-595.3899536132812`, std `476.5650634765625`
- raw `B`: min `0.0`, max `1.0`, mean `0.19709248840808868`, std `0.21336829662322998`

Transformed values before the fix:

- transformed `A`: min `0.0`, max `0.40699613094329834`, mean `0.008451933041214943`, std `0.02459859475493431`
- transformed `B`: min `0.0`, max `0.0`, mean `0.0`, std `0.0`

This proves:

- `A` remained usable
- `B` was destroyed by the dataset transform path

## Implemented Fix

The fix was intentionally scoped to `FoundDiff/data/pdf_dataset.py`.

### What changed

`A` keeps the original HU normalization path:

- `train_raw_transformer` at [pdf_dataset.py:214](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L214)
- `val_raw_transformer` at [pdf_dataset.py:227](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L227)

`B` no longer uses HU normalization in `PDFDataset`:

- `train_label_transformer` at [pdf_dataset.py:221](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L221)
- `val_label_transformer` at [pdf_dataset.py:232](/DATA/grp9/models/model1/FoundDiff/data/pdf_dataset.py#L232)

The label branch now:

- preserves train-time spatial augmentation parity with `RandomFlip` and `RandomRotate90`
- skips `Normalize`
- keeps `ToTensor(expand_dims=False)`

### Why the fix is safe

- it only changes `PDFDataset`
- it does not modify `FoundDiff/data/transforms.py`
- it does not change `dose_dataset.py` or `mayo16_dataset.py`
- it preserves `return [B, A]`
- it preserves `stride = 2`
- it preserves train/test loader interfaces

## Evidence After the Fix

### Single-sample post-fix evidence

Using the same dataset index `0`:

- transformed `A`: min `0.0`, max `0.40699613094329834`, mean `0.008451933041214943`, std `0.02459859475493431`, shape `(1, 512, 512)`
- transformed `B`: min `0.0`, max `1.0`, mean `0.19709248840808868`, std `0.21336868405342102`, shape `(1, 512, 512)`

So:

- `A` stayed on the previous path
- `B` no longer collapses to zero

### Multi-sample post-fix sanity check

First 5 dataset samples after the fix:

1. `abdomen_L004_50%_slice_0000.npy`
   - `A`: min `0.0`, max `0.40699613094329834`, mean `0.008451933041214943`, std `0.02459859475493431`
   - `B`: min `0.0`, max `1.0`, mean `0.19709248840808868`, std `0.21336868405342102`
2. `abdomen_L004_50%_slice_0002.npy`
   - `A`: min `0.0`, max `0.37895214557647705`, mean `0.008296257816255093`, std `0.024212941527366638`
   - `B`: min `0.0`, max `1.0`, mean `0.19010281562805176`, std `0.21025772392749786`
3. `abdomen_L004_50%_slice_0004.npy`
   - `A`: min `0.0`, max `0.5835519433021545`, mean `0.008168108761310577`, std `0.025063784793019295`
   - `B`: min `0.0`, max `1.0`, mean `0.14645659923553467`, std `0.16668179631233215`
4. `abdomen_L004_50%_slice_0006.npy`
   - `A`: min `0.0`, max `0.41822049021720886`, mean `0.007385917007923126`, std `0.023373659700155258`
   - `B`: min `0.0`, max `1.0`, mean `0.1727217435836792`, std `0.19879810512065887`
5. `abdomen_L004_50%_slice_0008.npy`
   - `A`: min `0.0`, max `0.3557004928588867`, mean `0.006657855119556189`, std `0.021745268255472183`
   - `B`: min `0.0`, max `1.0`, mean `0.20350612699985504`, std `0.230036661028862`

This shows the fix is stable across multiple samples.

### PNG verification after the fix

The dataset now writes:

- `pdf_png/A_png/...`
- `pdf_png/B_png/...`

Verified sample:

- `A_png/test_abdomen_L004_50%_slice_0000_A.png`
  - min `0`, max `255`, mean `5.207378387451172`
- `B_png/test_abdomen_L004_50%_slice_0000_B.png`
  - min `0`, max `255`, mean `49.75558853149414`

Before the fix, `B_png` for this sample was black because transformed `B` was constant zero.

After the fix, `B_png` is no longer black and now reflects the HDCT anatomy encoded in the stored `[0,1]` target.

## Training Consequence for Legacy Checkpoints

The dataset bug did not only affect visualization. It affected the actual training target for checkpoints trained before the fix.

### Where the broken target entered training

`Trainer` builds the training dataset from `PDFDataset` in [DADiff.py:1598](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1598):

- `ds = PDFDataset(phase='train512', **self.dataset_kwargs)`

Inside the diffusion forward path, both tensors are remapped from `[0,1]` to `[-1,1]` at [DADiff.py:1508](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1508):

- `img = normalize_to_neg_one_to_one(img)` at [DADiff.py:1512](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1512)

The training loss then interprets:

- `x_input = imgs[1]` at [DADiff.py:1420](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1420)
- `x_start = imgs[0]` at [DADiff.py:1421](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1421)

and defines the residual target as:

- `x_res = x_input - x_start` at [DADiff.py:1427](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1427)

With `objective='pred_res'`, the model is trained directly on that residual target at [DADiff.py:1476](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1476).

### Why this corrupted the learned objective

Before the dataset fix:

- `B` became `0` in dataset space
- after `normalize_to_neg_one_to_one`, `x_start` became constant `-1`

So training saw:

- `x_res = x_input - x_start`
- `x_res = x_input - (-1)`
- `x_res = x_input + 1`

That is not the true clean-image residual.

So the model was not trained to predict:

- `real_residual = x_input - real_clean_ct`

It was trained to predict:

- `broken_residual = x_input + 1`

for that broken target path.

### Why legacy checkpoints can still show anatomy at test time

At inference, the reconstruction still uses:

- `x_start = x_input - pred_res` at [DADiff.py:1217](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1217)

and sampling starts from the input image with small added noise:

- `img = x_input + sqrt(sum_scale) * noise` at [DADiff.py:1308](/DATA/grp9/models/model1/FoundDiff/src/DADiff.py#L1308)

This means legacy checkpoints can still produce outputs that look anatomically structured, because the sampler is initialized from the LDCT input itself.

That visible anatomy does **not** prove that the model learned the correct clean target.

### Practical consequence

Legacy checkpoints trained before the `PDFDataset` fix, including `model-80.pt` if it was trained from this broken path:

- are useful only for diagnosis
- cannot be made trustworthy by a short testing-only change
- should not be used as final denoising models

The correct operational choice is:

- retrain from scratch using the fixed `pdf_dataset.py`
- evaluate only post-fix checkpoints for final-quality results

## Alternative Resolution Options

### Implemented resolution

- keep `A` on the HU normalization path
- treat `B` in `PDFDataset` as already normalized `[0,1]`
- remove HU normalization from the label branch only

### Other possible long-term solutions

- standardize all stored Mayo `.npy` files to a single convention before training
- add explicit metadata or detection logic for value conventions
- split normalization behavior by folder type instead of dataset branch

These were not implemented here because they would widen scope and affect more datasets or storage assumptions.

## Final Conclusion

The original black `B_png` images were not caused by PNG saving.

They were caused by:

1. mixed raw data conventions between LDCT and HDCT
2. shared transform application in `PDFDataset.__getitem__`
3. the HU-style normalization in `Normalize.__call__`

This is why `A` stayed nonzero while `B` became all zeros.

The implemented `pdf_dataset.py` fix resolves the issue for this dataset by keeping `A` unchanged and treating `B` as already normalized `[0,1]`.

For checkpoints trained before this fix:

- the training itself was wrong, not just the visualization
- no short test-time patch can make those legacy weights truly correct
- retraining the full model is required for trustworthy final outputs
