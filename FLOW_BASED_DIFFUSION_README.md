# Flow-Based Diffusion README

This document explains the flow-based denoising pipeline in this repo in detail:

- what file starts the run
- what data moves through each module
- what math is implemented
- where conditioning enters
- how training and sampling differ
- where evaluation happens

The main flow-based path covered here is:

- `medsem-flow.py`
- `src/pipeline_trainer.py`
- `src/daflow.py`
- `src/da_backbone.py`
- `src/da_conditioning.py`
- `src/da_pretrained.py`
- `data/pdf_dataset.py`
- `data/pdf_dataset_adapter.py`
- `test_medsem_flow_checkpoint.py`

This README focuses on the flow model. It does not fully unpack every internal detail of `src/emamba2.py`, `pretrain.py`, or the older diffusion path in `src/DADiff.py`.

## 1. Big Picture

This code is a conditional image-to-image restoration model built with a rectified-flow style objective.

At a high level:

1. The dataset gives a pair:
   - `input`: low-dose CT
   - `target`: high-dose CT
2. The model creates a noisy starting point `x0` by adding small random noise to the low-dose input.
3. It chooses a random scalar time `t` in `[0, 1]`.
4. It mixes `x0` and `x1` linearly to create an intermediate point `xt`.
5. The neural network predicts a velocity field that should move `xt` toward the clean target.
6. During sampling, the model starts from `x0` and integrates this velocity forward with Euler steps.

So this is not a standard DDPM that predicts Gaussian noise at many discrete timesteps. It is closer to a straight-line transport model:

```text
x0 = noisy version of the input image
x1 = target image
xt = (1 - t) * x0 + t * x1
target_velocity = x1 - x0
```

The network learns to predict `target_velocity` from `xt`, `x_input`, and conditioning features.

## 2. End-to-End Call Graph

The normal training path is:

```text
medsem-flow.py
  -> build_conditioner("medsem")
  -> ConditionedUnetRes(...)
  -> RectifiedFlowPipeline(...)
  -> PipelineTrainer(...)
  -> trainer.train()
```

Inside one training step:

```text
PipelineTrainer.train()
  -> next(train_loader)
  -> pipeline([target, input])
  -> RectifiedFlowPipeline.forward()
  -> model(x_in, time, condition_image)
  -> ConditionedUnetRes.forward()
  -> ConditionedUnet.forward()
  -> conditioner(condition_image)
  -> loss = MSE(pred_velocity, target_velocity)
  -> optimizer.step()
```

The normal evaluation path is:

```text
PipelineTrainer.evaluate()
  -> pipeline.sample([input], last=True)
  -> RectifiedFlowPipeline.sample()
  -> repeated model velocity predictions
  -> final prediction
  -> PSNR / SSIM / RMSE
```

The explicit checkpoint test path is:

```text
test_medsem_flow_checkpoint.py
  -> build model + trainer
  -> trainer.load(epoch)
  -> evaluate_and_save_outputs(...)
```

## 3. File-by-File Overview

### `medsem-flow.py`

This is the main entrypoint for the MedSEM-conditioned flow model.

Responsibilities:

- parse CLI arguments
- build the conditioner
- build the backbone
- wrap it inside the flow pipeline
- hand everything to the trainer

Main objects created here:

- `conditioner = build_conditioner("medsem", ...)`
- `model = ConditionedUnetRes(...)`
- `pipeline = RectifiedFlowPipeline(...)`
- `trainer = PipelineTrainer(...)`

Important arguments:

- `--is_train`: switches between train and test mode
- `--resume_epoch`: load an earlier checkpoint before continuing training
- `--flow_sampling_steps`: how many Euler steps to use during sampling
- `--sum_scale`: how much noise to add to the conditional input to create `x0`
- `--test_every`, `--test_max_items`, `--test_plot_limit`: evaluation control

Important detail:

- `train_lr` is currently fixed and passed into plain Adam. There is no scheduler in this path.

### `src/pipeline_trainer.py`

This file is the training and evaluation orchestrator.

Responsibilities:

- create train and test data loaders
- move tensors to device
- own the optimizer
- run the training loop
- save checkpoints and preview images
- run evaluation and compute metrics

Main components:

- `set_seed()`: reproducibility setup
- `build_logger()`: file + console logging
- `PipelineTrainer.__init__()`: object setup
- `train()`: optimization loop
- `evaluate()`: metric loop
- `save()` / `load()`: checkpoint I/O

### `src/daflow.py`

This is the actual rectified-flow pipeline wrapper.

Responsibilities:

- normalize tensors to `[-1, 1]`
- define the training objective
- define the sampling procedure

Core methods:

- `forward()`: training-time loss computation
- `sample()`: inference-time Euler integration
- `_predict_velocity()`: shared helper that calls the network

### `src/da_backbone.py`

This is the neural network that predicts velocity.

Responsibilities:

- define the U-Net-like encoder-decoder
- inject time information
- inject conditioning information
- produce a velocity field with the same shape as the target image

Main classes:

- `ConditionedUnetRes`
- `ConditionedUnet`
- `MambaBlock`
- `ResnetBlock`
- `TransposedAttention`

### `src/da_conditioning.py`

This is a small abstraction layer around conditioning backends.

Responsibilities:

- define the output format of a conditioner
- optionally project raw conditioner dimensions into expected backbone dimensions
- choose between conditioner implementations

Main pieces:

- `ConditioningOutput`
- `BaseConditioner`
- `build_conditioner()`

### `src/da_pretrained.py`

This is the MedSEM-based conditioner implementation.

Responsibilities:

- load MedSAM image encoder
- load pretrained attention pooling
- load pretrained ViT head
- convert an input image into two feature vectors:
  - `ea`
  - `ed`

### `data/pdf_dataset.py`

This is the low-level dataset builder.

Responsibilities:

- walk the local Mayo dataset directories
- build low-dose / high-dose pairs
- apply transforms
- optionally write debug PNGs

### `data/pdf_dataset_adapter.py`

This wraps `PDFDataset` into the dict format used by the trainer.

It turns each sample into:

```python
{
    "target": ...,
    "input": ...,
    "dose_label": ...,
    "dose_value": ...,
    "body_part": ...,
    "patient_id": ...,
    "dose_dir": ...,
    "sample_name": ...,
    "ldct_path": ...,
    "hdct_path": ...,
}
```

### `test_medsem_flow_checkpoint.py`

This is a standalone checkpoint evaluation script.

Responsibilities:

- build the same MedSEM flow model
- load a requested checkpoint
- run evaluation without depending on `trainer.test()`
- save `input.npy`, `target.npy`, and `pred.npy` per sample

## 4. Data Pipeline

### 4.1 How sample pairs are built

`PDFDataset._collect_pairs()` scans:

- body parts: `abdomen`, `lungs`
- patients under each body part
- one high-dose folder: `HDCT_npy`
- several low-dose folders: `50%`, `25%`, `20%`, `10%`, `5%`

For every low-dose `.npy` file, it looks for a matching file name inside `HDCT_npy`.

The stored pair is:

```text
ldct_path -> low-dose image
ndct_path -> matched high-dose image
```

The dataset stride is set to `2`, so it only keeps every second low-dose slice:

```text
ldct_paths = sorted(...)[::self.stride]
```

### 4.2 What the dataset returns

In `PDFDataset.__getitem__()`:

- `q_data` is loaded from low-dose CT
- `f_data` is loaded from high-dose CT
- if necessary, a channel dimension is added
- transforms are applied separately to low-dose and high-dose

Then:

```text
A = q_data   # low-dose
B = f_data   # high-dose
return [B, A]
```

So the training pipeline always sees:

- `imgs[0]` = target = high-dose
- `imgs[1]` = input = low-dose

### 4.3 Transforms

Training transforms:

- random flip
- random rotate by multiples of 90 degrees
- percentile normalization
- conversion to tensor

Validation transforms:

- percentile normalization
- conversion to tensor

Important detail:

- input and target are normalized independently by `PercentileNormalizer`
- metrics are later computed on these normalized images, not on raw HU values

### 4.4 Hidden side effect during data loading

`PDFDataset.__getitem__()` also writes debug PNGs through `_save_pair_pngs()`.

That means every sample load does extra disk I/O:

- `pdf_png/A_png/...`
- `pdf_png/B_png/...`

This is useful for inspection, but it is not a pure in-memory dataset. It can slow down training and evaluation.

## 5. Rectified Flow Math in `src/daflow.py`

This file is the heart of the flow-based method.

### 5.1 Normalization helpers

The pipeline uses:

```python
normalize_to_neg_one_to_one(img) = img * 2 - 1
unnormalize_to_zero_to_one(img) = (img + 1) * 0.5
```

So the backbone operates in `[-1, 1]`.

### 5.2 Training objective

Inside `RectifiedFlowPipeline.forward()`:

#### Step A: define endpoints

```python
x1 = normalize(target)
x_input = normalize(input)
eps = torch.randn_like(x1)
x0 = x_input + sqrt(sum_scale) * eps
```

Interpretation:

- `x1` is the clean target endpoint
- `x0` is not pure Gaussian noise
- instead, `x0` is the conditional input image plus a small amount of noise

This is very important.

This model is not learning to generate a CT from scratch from white noise. It is learning a conditional transport from a noisy version of the low-dose image to the high-dose image.

#### Step B: sample a random time

```python
t ~ Uniform(0, 1)
```

Each image in the batch gets one random scalar `t`.

#### Step C: create the line interpolation point

```python
xt = (1 - t) * x0 + t * x1
```

This means the model is trained on random points along the straight line segment between `x0` and `x1`.

#### Step D: define the supervision target

```python
target_velocity = x1 - x0
```

Because the path is linear, the ideal velocity is constant along the path.

#### Step E: predict the velocity

```python
pred_velocity = model([xt, x_input], t)
```

More precisely, `_predict_velocity()` concatenates `xt` and `x_input`:

```python
x_in = torch.cat((xt, x_input), dim=1)
```

For this project:

- `xt` has 1 channel
- `x_input` has 1 channel
- concatenated input has 2 channels

#### Step F: compute loss

```python
loss = MSE(pred_velocity, target_velocity)
```

This is the training target for the entire flow model.

### 5.3 Why this is called flow-based diffusion here

It keeps some diffusion-like ideas:

- add noise to create a starting state
- use a time variable
- denoise by a learned iterative process

But mathematically it is closer to a rectified flow / probability flow style objective:

- it predicts velocity, not epsilon
- it trains on continuous interpolation points
- sampling is Euler integration of an ODE-like field

## 6. Sampling in `src/daflow.py`

Sampling happens in `RectifiedFlowPipeline.sample()`.

### 6.1 Start from a noisy conditional input

```python
x_input = normalize(input)
x0 = x_input + sqrt(sum_scale) * randn_like(x_input)
current = x0
dt = 1 / sampling_steps
```

So sampling begins from a perturbed version of the low-dose image, not from pure noise.

### 6.2 Precompute conditioning

```python
conditioning = self.model.encode_conditioning(x_input)
```

This is an efficiency improvement.

Without it, the expensive MedSEM conditioner would run every sampling step. Here it runs once, then gets reused.

### 6.3 Euler integration loop

For each step:

```python
t_value = step / sampling_steps
velocity = model(current, x_input, t_value, conditioning)
current = current + velocity * dt
current = clamp(current, -1, 1)
```

Interpretation:

- ask the model which direction to move the current image
- take one Euler step in that direction
- repeat

At the end:

- if `last=True`, return only the start and final prediction
- otherwise, return the whole trajectory

## 7. The Backbone in `src/da_backbone.py`

This file contains the network that predicts velocity.

## 7.1 Top-level structure

The model used by the flow pipeline is:

```text
ConditionedUnetRes
  -> one ConditionedUnet
```

In the current config:

- `channels = 1`
- `num_unet = 1`
- `self_condition = False`
- `dim = 64`
- `dim_mults = (1, 2, 4, 8)`

So only one conditioned U-Net is active.

## 7.2 Input channels

`ConditionedUnet` computes:

```python
input_channels = channels + channels * (1 if self_condition else 0) + channels
```

With current settings:

- `channels = 1`
- `self_condition = False`

So:

```text
input_channels = 1 + 0 + 1 = 2
```

That matches the concatenation in `src/daflow.py`:

- one channel for `xt`
- one channel for `x_input`

## 7.3 Time embedding

Time enters through:

1. `SinusoidalPosEmb`
2. linear layers
3. `MambaBlock` modulation

This means the network does not just see the current image state, it also knows where it is along the flow trajectory.

## 7.4 Conditioner usage

Conditioning enters in two different ways.

### Path A: `ea` becomes `context`

Inside `ConditionedUnet.forward()`:

```python
conditioning = self.conditioner(condition_image)
context = conditioning.ea.unsqueeze(1)
```

So `ea` becomes a one-token context tensor of shape roughly:

```text
[B, 1, 256]
```

This context is passed into every `MambaBlock`.

### Path B: `ed` modifies the time embedding

Still in `ConditionedUnet.forward()`:

```python
prompt_embedding = softmax(self.text_mlp(conditioning.ed), dim=1) * self.prompt
time_emb = time_emb + self.prompt_mlp(prompt_embedding)
```

So `ed` changes the time embedding itself.

That means conditioning is injected both:

- as context for the Mamba path
- as an additive modification to the time representation

## 7.5 Encoder-decoder path

The U-Net-like structure is:

```text
init_conv
  -> downs:
       MambaBlock
       ResnetBlock
       Downsample
  -> mid_block
  -> mid_attn
  -> ups:
       concat skip
       ResnetBlock
       MambaBlock
       Upsample
  -> final_res_block
  -> final_conv
```

Skip connections are stored in `hidden_states`.

At the end, the model outputs a single-channel tensor with the same spatial size as the target. That tensor is interpreted as the predicted velocity field.

## 7.6 What `MambaBlock` is doing

Each `MambaBlock` combines:

- adaptive layer norm modulation from time embedding
- an `SS2D` state-space module
- an attention-like block

Inside `MambaBlock.forward()`:

1. Normalize and modulate the features using time embedding.
2. Pass them through `self.mamba(...)`.
3. Pass them through `self.attn_block(...)`.
4. Add both paths back residually.

Important subtlety:

- `CrossAttention` exists in this file
- but all `MambaBlock` instances are created with `cross=False`
- therefore `self.attn_block` is actually `TransposedAttention`, not cross-attention

So in the current flow model:

- the explicit attention block is self-style attention over feature maps
- the external MedSEM context is mainly injected through:
  - `SS2D.forward(x, c)`
  - the `ed` -> prompt/time path

## 8. Conditioning Stack

The conditioner is built by `build_conditioner("medsem")`.

### 8.1 `src/da_conditioning.py`

`ConditioningOutput` has three fields:

- `score`
- `ea`
- `ed`

For the MedSEM conditioner:

- `score` is `None`
- `ea` and `ed` are the real outputs

`BaseConditioner` also supports dimension projection:

- raw conditioner dimensions can be projected to what the backbone expects
- in the current MedSEM path, raw dims already match expected dims:
  - `ea`: 256
  - `ed`: 1024

### 8.2 `src/da_pretrained.py`

`DAPretrainedConditioner` uses three frozen components:

1. `CpuSafeMedSAMEncoder`
2. `MultiHeadSpatialPool`
3. `FrozenViTWithTrainableHeads`

Their jobs are:

- MedSAM encoder:
  - turn the input image into dense spatial features
- attention pool:
  - compress MedSAM features into `raw_ea`
- ViT head:
  - produce `raw_ed`

The conditioner then wraps them into:

```python
ConditioningOutput(score=None, ea=..., ed=...)
```

### 8.3 Conditioner preprocessing

Before feature extraction, `_prepare_images()`:

- forces 1 channel
- converts to float
- if values are in `[-1, 1]`, maps them to `[0, 1]`
- if values are in `[0, 1]`, multiplies by `255`

So the conditioner expects image-like intensity input, not latent features.

### 8.4 Why conditioning is expensive

The conditioner includes:

- a MedSAM image encoder at `1024 x 1024`
- attention pooling
- a ViT head

That is why precomputing conditioning once per sample during sampling is a big speed improvement.

## 9. Training Step Walkthrough

Here is one exact training step from start to finish.

### Step 1: load a batch

`PipelineTrainer.train()` calls:

```python
batch = self._to_device(next(self.train_loader))
```

After this, the important tensors are:

- `batch["target"]`: high-dose CT, shape `[B, 1, H, W]`
- `batch["input"]`: low-dose CT, shape `[B, 1, H, W]`

### Step 2: call the flow pipeline

```python
losses = self.pipeline([batch["target"], batch["input"]])
```

This enters `RectifiedFlowPipeline.forward()`.

### Step 3: build training targets inside the flow pipeline

The flow pipeline:

- normalizes input and target
- creates noisy `x0`
- samples random `t`
- builds `xt`
- computes `target_velocity`

### Step 4: call the backbone

`_predict_velocity()` concatenates:

```python
x_in = cat(xt, x_input)
```

Then calls:

```python
self.model(x_in, t * time_scale, x_input)
```

So the backbone gets:

- the current interpolation state `xt`
- the original condition image `x_input`
- the time scalar `t`

### Step 5: conditioner runs

Inside `ConditionedUnet.forward()`:

```python
conditioning = self.conditioner(condition_image)
```

This computes MedSEM features from the low-dose input image.

### Step 6: U-Net computes velocity

The conditioned U-Net processes the concatenated image input with:

- time embedding
- Mamba blocks
- spatial attention
- conditioning features

It returns one image-shaped tensor:

```text
pred_velocity: [B, 1, H, W]
```

### Step 7: compute loss and update

Back in the trainer:

```python
total_loss.backward()
clip_grad_norm_(...)
optimizer.step()
```

So optimization is directly on velocity prediction error.

## 10. Sampling Walkthrough

This is the denoising path used during preview generation and evaluation.

### Step 1: choose an input image

The evaluation loop takes:

```python
input_image = batch["input"]
```

### Step 2: build the noisy start

`RectifiedFlowPipeline.sample()` creates:

```python
x0 = normalized_input + sqrt(sum_scale) * noise
```

This is the initial point of the trajectory.

### Step 3: precompute conditioning

```python
conditioning = self.model.encode_conditioning(x_input)
```

This avoids recomputing MedSEM features at each Euler step.

### Step 4: integrate forward

For `sampling_steps` iterations:

```python
velocity = model(current, x_input, t, conditioning)
current = current + velocity * dt
```

This is the learned denoising transport.

### Step 5: unnormalize and return

The final image is mapped back to `[0, 1]` and returned.

## 11. Evaluation Path

`PipelineTrainer.evaluate()` performs:

1. build test loader
2. call `pipeline.sample(...)`
3. compute:
   - PSNR
   - SSIM
   - RMSE
4. optionally save plot panels

The plots show:

- target
- input
- predicted output
- residual = input - prediction

Important detail:

- these metrics are computed on the normalized `[0, 1]` tensors
- they are not computed on raw HU-scale CT values

## 12. Standalone Checkpoint Testing

`test_medsem_flow_checkpoint.py` is useful when you want to evaluate a checkpoint directly.

It:

- rebuilds the MedSEM flow pipeline
- loads `model-{epoch}.pt`
- runs explicit evaluation
- saves per-sample arrays:
  - `input.npy`
  - `target.npy`
  - `pred.npy`

This is better for debugging because you can inspect exactly what the model produced for each evaluated sample.

## 13. Important Subtleties and Gotchas

### 13.1 This is not unconditional generation

The sampling start state is:

```text
input image + small random noise
```

not pure Gaussian noise.

So this model is best understood as conditional restoration, not free image synthesis.

### 13.2 The target is velocity, not noise

The network does not predict:

- epsilon
- x0
- residual directly

It predicts:

```text
velocity = x1 - x0
```

along the chosen straight-line path.

### 13.3 Conditioning is injected in two different channels

The MedSEM conditioner affects the model through:

- `ea` -> context -> Mamba path
- `ed` -> text/prompt MLP -> time embedding

This dual path is easy to miss if you only read the top-level training file.

### 13.4 CrossAttention exists but is not active in the current path

The code defines `CrossAttention`, but the current `MambaBlock` instances all use `cross=False`.

So the active attention block is `TransposedAttention`.

### 13.5 Dataset loading writes debug PNGs

Every sample load can write A/B debug PNGs to disk.

That means the dataset has side effects and can create extra overhead.

### 13.6 The test split is transform-based, not a true split

In the current dataset code:

- train and test phases change transforms
- but sample collection comes from the same pair pool

That means "test" in this pipeline is not a strict patient-held-out split by default.

## 14. Minimal Mental Model

If you want one short mental model for the whole system, use this:

```text
Take a low-dose CT.
Add a little noise to it.
Pick a random point between that noisy low-dose image and the clean high-dose target.
Ask the network which direction to move from that point.
Train the network so that direction equals the straight-line direction to the target.
At inference, keep asking for directions and integrate them forward for several steps.
Use MedSEM features from the low-dose image to guide the whole trajectory.
```

## 15. Recommended Reading Order

If you want to understand the code in the same order it executes, read in this sequence:

1. `medsem-flow.py`
2. `src/pipeline_trainer.py`
3. `data/pdf_dataset_adapter.py`
4. `data/pdf_dataset.py`
5. `src/daflow.py`
6. `src/da_conditioning.py`
7. `src/da_pretrained.py`
8. `src/da_backbone.py`
9. `test_medsem_flow_checkpoint.py`

If you want to understand the custom sequence/state-space block after that, then continue into:

10. `src/emamba2.py`

## 16. Short Summary

This repo's flow model is a MedSEM-conditioned rectified-flow denoiser for low-dose CT restoration.

- Data: low-dose / high-dose CT pairs
- Conditioning: MedSAM + pretrained pooling/ViT features
- Backbone: conditioned U-Net with Mamba-based blocks
- Training target: velocity from noisy conditional start to clean target
- Sampling: Euler integration of the learned velocity field

That is the full logical path of the flow-based diffusion code in this project.
