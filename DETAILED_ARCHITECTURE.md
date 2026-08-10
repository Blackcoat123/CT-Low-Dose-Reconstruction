# Detailed Architecture: Active Dose-Trajectory Pipeline

This file explains the active architecture driven by `medsem-dose-trajectory.py`. It is written as a single guide for understanding how the dataset, MedSEM conditioner, dose-conditioned U-Net, pipeline, trainer, losses, and evaluation path connect.

The active model is a direct dose-trajectory image translation system. It learns:

```text
same anatomy + same patient + same slice
lower real dose CT image -> higher real dose CT image
```

Training samples only real dose folders present in the dataset. A dose such as `68%` is not used during training unless a real `68%` folder exists and is included in `--available_doses`.

There is no Euler sampler in this active training path. A training step is a direct forward pass through the model, loss computation, and backpropagation. Extra model calls are used only for midpoint consistency when a real midpoint folder exists.

## One-Line Mental Model

```text
DoseTrajectoryDataset
    -> real aligned source/target/mid CT tensors
    -> DAPretrainedConditioner extracts anatomy and dose embeddings
    -> DoseConditionedUNet predicts target-dose CT from source CT
    -> DoseTrajectoryPipeline computes image, embedding, manifold, order, midpoint, and smoothness losses
    -> DoseTrajectoryTrainer backpropagates the weighted total loss
```

## Active Runtime Dependency Map

```mermaid
flowchart TD
    A["medsem-dose-trajectory.py"] --> B["data/dose_trajectory_dataset.py"]
    A --> C["src/da_conditioning.py"]
    C --> D["src/da_pretrained.py"]
    D --> E["pretrain.py"]
    D --> F["segment_anything MedSAM encoder"]
    A --> G["src/dose_trajectory_backbone.py"]
    G --> H["src/da_backbone.py"]
    H --> I["src/emamba2.py"]
    A --> J["src/dose_trajectory_pipeline.py"]
    J --> K["src/util.py"]
    A --> L["src/dose_trajectory_trainer.py"]
    L --> M["src/pipeline_trainer.py"]
    L --> B
    B --> N["data/transforms.py"]
```

## Complete System Overview

```mermaid
flowchart TD
    A["Start: python medsem-dose-trajectory.py"] --> B["parse_args()"]
    B --> C["set_seed(args.seed)"]
    C --> D["build_conditioner('medsem')"]
    D --> E["DAPretrainedConditioner"]
    E --> F["CpuSafeMedSAMEncoder"]
    E --> G["MultiHeadSpatialPool"]
    E --> H["FrozenViTWithTrainableHeads"]
    C --> I["DoseConditionedUNet"]
    B --> J["DoseTrajectoryLossWeights"]
    I --> K["DoseTrajectoryPipeline"]
    E --> K
    J --> K
    B --> L["parse_available_doses(args.available_doses)"]
    L --> K
    K --> M["DoseTrajectoryTrainer"]
    M --> N{"args.is_train?"}
    N -- "Yes" --> O["trainer.train()"]
    N -- "No" --> P["trainer.test()"]
    O --> Q["DoseTrajectoryDataset phase=train512"]
    P --> R["Load checkpoint, then evaluate()"]
    R --> S["DoseTrajectoryDataset phase=test with fixed pairs"]
```

## Core Files And Responsibilities

| File | Active role |
|---|---|
| `medsem-dose-trajectory.py` | Main entry script. It wires the complete system together. |
| `data/dose_trajectory_dataset.py` | Builds aligned source-target-midpoint samples from real dose folders. |
| `data/transforms.py` | Applies train/eval transforms, especially fixed HU normalization. |
| `src/da_conditioning.py` | Defines conditioner output format and factory function. |
| `src/da_pretrained.py` | Implements the MedSEM/DA pretrained conditioner used by this pipeline. |
| `pretrain.py` | Provides `MultiHeadSpatialPool` and `FrozenViTWithTrainableHeads`, loaded by the conditioner. |
| `src/dose_trajectory_backbone.py` | Defines `DoseConditionedUNet`, the image prediction network. |
| `src/da_backbone.py` | Provides shared CNN/Mamba building blocks used by the U-Net. |
| `src/emamba2.py` | Provides the `SS2D` state-space module inside each Mamba block. |
| `src/dose_trajectory_pipeline.py` | Runs model forward, embedding extraction, manifold bank updates, and all training losses. |
| `src/dose_trajectory_trainer.py` | Builds loaders, performs optimization, saves checkpoints, previews, and evaluation metrics. |
| `src/pipeline_trainer.py` | Provides shared helpers such as seeding, logging, metric utilities, and loader cycling. |
| `src/util.py` | Provides the SSIM function used inside the training loss. |

## Entry Script: `medsem-dose-trajectory.py`

This file is the active starting point. It does not contain the model internals itself. Its job is orchestration: parse options, create modules, connect them, and hand control to the trainer.

### `parse_args()`

Defines all command-line arguments used by the run:

| Argument group | Important args | Meaning |
|---|---|---|
| Run mode | `--name`, `--is_train`, `--epoch` | Output folder name, train/test mode, checkpoint step for evaluation. |
| Dataset | `--data_root`, `--available_doses`, `--eval_pairs`, `--disable_midpoint`, `--slice_stride` | Where aligned dose folders live and which real doses/pairs are allowed. |
| Training | `--train_num_steps`, `--train_batch_size`, `--train_lr`, `--num_workers`, `--resume_epoch` | Optimizer loop and dataloader settings. |
| Saving/testing | `--save_and_sample_every`, `--test_every`, `--test_after_step`, `--test_max_items`, `--test_plot_limit` | Checkpoint, preview, and evaluation intervals. |
| Pretrained modules | `--pretrain_ckpt`, `--medsam_ckpt` | Checkpoints used by the MedSEM conditioner. |
| Model | `--image_size`, `--model_dim`, `--disable_amp`, `--disable_checkpointing`, direct-output flag | Image size, U-Net width, precision, activation checkpointing, and output-head mode. |
| Loss weights | `--lambda_l1`, `--lambda_ssim`, `--lambda_dose`, `--lambda_consistency`, `--lambda_anatomy`, `--lambda_manifold`, `--lambda_order`, `--lambda_smooth` | Scalars used in the weighted total loss. |

### `main()`

The exact creation order is:

1. `args = parse_args()`
2. `set_seed(args.seed)`
3. `conditioner = build_conditioner("medsem", pretrain_ckpt=args.pretrain_ckpt, medsam_ckpt=args.medsam_ckpt)`
4. `model = DoseConditionedUNet(...)`
5. `weights = DoseTrajectoryLossWeights(...)`
6. `pipeline = DoseTrajectoryPipeline(model, conditioner, available_doses=..., loss_weights=..., manifold_momentum=...)`
7. `trainer = DoseTrajectoryTrainer(args, pipeline, pipeline_name="dose_trajectory")`
8. `trainer.train()` if `--is_train` is passed, otherwise `trainer.test()`

The entry script is therefore the root of the active architecture.

## Dataset File: `data/dose_trajectory_dataset.py`

This file turns a multi-dose CT folder structure into training samples.

### Expected Dataset Meaning

Each usable training item must refer to the same:

```text
anatomy_name
patient_id
slice_name
```

but at different real dose levels.

The dataset sample represents:

```text
source: lower-dose image
target: higher-dose image
mid: optional real in-between dose image
```

### Dose Parsing Helpers

| Function/class | What it does |
|---|---|
| `dose_key(value)` | Rounds a dose float to 6 decimals so dictionary keys are stable. |
| `parse_dose_name(name)` | Converts folder names to normalized doses. `HDCT_npy` becomes `1.0`; folders ending in `%` become percent divided by `100`. |
| `normalize_anatomy_name(name)` | Maps anatomy folder names into normalized labels such as `abdomen` and `lungs`. |
| `parse_available_doses(values)` | Parses CLI string like `5,10,20,100` into sorted normalized values like `0.05, 0.10, 0.20, 1.00`. |
| `parse_fixed_pairs(value)` | Parses eval pair strings such as `5-20,20-50` into normalized pairs. |
| `DoseTrajectoryBatch` | Typed dictionary describing the returned batch fields. |

### Anatomy Labels

The active anatomy label mapping is:

```text
abdomen / abdominal -> 0
lungs / lung / chest -> 1
anything else -> 2
```

The label is used mainly by the online manifold bank, so dose embedding anchors can be stored per anatomy class.

### Dataset Construction

`DoseTrajectoryDataset.__init__()` receives:

```text
phase
data_root
available_doses
fixed_pairs
include_midpoint
slice_stride
max_items
```

It then:

1. Stores the normalized `available_doses`.
2. Builds transforms with `_build_transforms(train="train" in phase)`.
3. Calls `_collect_groups()` to find aligned dose groups.
4. Optionally caps the number of groups with `max_items`.
5. If `fixed_pairs` is provided, calls `_build_fixed_items()` for deterministic evaluation items.

### Group Collection

`_collect_groups()` walks the dataset like this:

```text
data_root/
    anatomy_folder/
        patient_id/
            dose_folder/
                slice.npy
```

For each patient, `_dose_dirs_for_patient()` identifies dose folders that are both:

1. parseable as a dose, such as `5%` or `HDCT_npy`
2. included in `available_doses`

Then `_collect_groups()` builds a `dose_map` per `slice_name`. A group is kept only if at least two valid doses exist for that exact slice.

### Dataset Sampling Flow

```mermaid
flowchart TD
    A["data_root"] --> B["anatomy folder"]
    B --> C["patient folder"]
    C --> D["dose folders"]
    D --> E["only folders in available_doses"]
    E --> F["slice .npy files"]
    F --> G["group by anatomy + patient + slice_name"]
    G --> H{"at least 2 real doses?"}
    H -- "No" --> I["discard"]
    H -- "Yes" --> J["keep aligned group"]
    J --> K["training: _sample_doses()"]
    J --> L["evaluation: _fixed_doses()"]
    K --> M["random real source_dose with higher target available"]
    M --> N["random real target_dose greater than source_dose"]
    N --> O["optional random real mid_dose between source and target"]
    L --> P["fixed source-target pair from --eval_pairs"]
    P --> Q["middle available real dose if midpoint exists"]
    O --> R["__getitem__ loads source, target, mid"]
    Q --> R
    R --> S["CTWindowNormalizer + ToTensor"]
    S --> T["DoseTrajectoryBatch"]
```

### Training Dose Sampling

`_sample_doses(group)` performs training-time random pair selection:

```text
available = sorted(real dose keys for this aligned slice)
source_candidates = doses that have at least one higher dose
source_dose = random choice from source_candidates
target_candidates = real doses greater than source_dose
target_dose = random choice from target_candidates
mid_candidates = real doses between source_dose and target_dose
mid_dose = random choice from mid_candidates if midpoint is enabled and candidates exist
```

Important detail:

```text
source_dose, target_dose, and mid_dose are selected from real folders.
The dataset does not invent a missing percent dose during training.
```

### Evaluation Pair Sampling

`_build_fixed_items()` creates deterministic evaluation examples from `--eval_pairs`. For example:

```text
--eval_pairs 5-20,20-50,5-100
```

Only pairs that exist for the same aligned slice are kept. `_fixed_doses()` chooses the center real midpoint candidate if one exists between the fixed source and target.

### Image Loading And Batch Output

`__getitem__()`:

1. Decides the source, target, and midpoint dose values.
2. Reads the `.npy` files with `_load_image(path, transform_index)`.
3. Applies transforms.
4. Builds a readable `sample_name`.
5. Returns a `DoseTrajectoryBatch`.

Returned tensor fields:

| Field | Shape/meaning |
|---|---|
| `source` | `[1, H, W]` lower-dose CT image after normalization. |
| `target` | `[1, H, W]` higher-dose CT image after normalization. |
| `mid` | `[1, H, W]` midpoint image if available; otherwise same dose as source. |
| `source_dose` | Scalar tensor, normalized dose such as `0.05`. |
| `target_dose` | Scalar tensor, normalized dose such as `1.0`. |
| `mid_dose` | Scalar tensor. |
| `has_mid` | Boolean tensor telling the pipeline whether midpoint losses should be active. |
| `anatomy_label` | Integer tensor used by the manifold bank. |
| `sample_name` | Human-readable name used for previews. |
| `source_path`, `target_path`, `mid_path` | Real file paths used for the sample. |

## Transform File: `data/transforms.py`

Only a small part of this file is used by `DoseTrajectoryDataset`.

### Training Transforms

For training, `_build_transforms(train=True)` creates three matching transform pipelines, one each for source, target, and midpoint:

```text
RandomFlip
RandomRotate90
CTWindowNormalizer(level=-500, width=3000)
ToTensor(expand_dims=False)
```

The same seed family is used so the three images get consistent random spatial transforms.

### Evaluation Transforms

For evaluation, spatial randomization is not used:

```text
CTWindowNormalizer(level=-500, width=3000)
ToTensor(expand_dims=False)
```

### CT Normalization

`CTWindowNormalizer(level=-500, width=3000)` computes:

```text
lower = -500 - 3000 / 2 = -2000
upper = -500 + 3000 / 2 = 1000
normalized = clip((HU - lower) / (upper - lower), 0, 1)
normalized = clip((HU + 2000) / 3000, 0, 1)
```

So the input image scale is:

```text
HU [-2000, 1000] -> [0, 1]
```

This is the scale used by the source, target, and midpoint tensors before they enter the trainer and pipeline.

## Conditioner Factory: `src/da_conditioning.py`

This file defines the standard conditioner interface.

### `ConditioningOutput`

The conditioner always returns:

```text
score: optional tensor
ea: anatomy embedding
ed: dose embedding
```

For the active MedSEM conditioner, `score` is `None`, while `ea` and `ed` are used everywhere.

### `BaseConditioner`

`BaseConditioner` stores:

```text
raw_ea_dim
raw_ed_dim
expected_ea_dim
expected_ed_dim
```

It also builds optional projection layers:

```text
ea_projector: raw anatomy dimension -> expected anatomy dimension
ed_projector: raw dose dimension -> expected dose dimension
```

In the active setup, the expected dimensions are:

```text
e_a: 256
e_d: 1024
```

### `build_conditioner(kind, **kwargs)`

`medsem-dose-trajectory.py` calls:

```python
build_conditioner("medsem", pretrain_ckpt=..., medsam_ckpt=...)
```

That returns `DAPretrainedConditioner` from `src/da_pretrained.py`.

## MedSEM Conditioner: `src/da_pretrained.py`

This file builds the frozen encoder stack that produces the two conditioning embeddings.

### Conditioner Purpose

The conditioner converts each CT image into:

```text
e_a: anatomy embedding, shape [B, 256]
e_d: dose embedding, shape [B, 1024]
```

Source image:

```text
source -> source e_a + source e_d
```

Target image during training/evaluation:

```text
target -> target e_d
```

The target dose embedding tells the U-Net what dose appearance it should move toward.

### `CpuSafeMedSAMEncoder`

This class constructs the MedSAM image encoder using `segment_anything.modeling.ImageEncoderViT`.

Main behavior:

1. Loads `image_encoder.*` weights from the MedSAM checkpoint.
2. Freezes all encoder parameters.
3. Converts single-channel CT to 3-channel.
4. Resizes input to `1024 x 1024`.
5. Applies MedSAM pixel mean/std normalization.
6. Returns MedSAM spatial features.

### `DAPretrainedConditioner.__init__()`

This builds:

```text
CpuSafeMedSAMEncoder -> frozen MedSAM spatial feature extractor
MultiHeadSpatialPool -> anatomy embedding head
FrozenViTWithTrainableHeads -> dose embedding head
```

Then it loads:

```text
checkpoint["attn_pool"] -> MultiHeadSpatialPool
checkpoint["medclip_head1"] -> ViT dose head
```

All these modules are placed in eval mode and frozen.

### `_prepare_images(images)`

The dataset gives normalized `[0, 1]` images. `_prepare_images()` converts them for the pretrained encoders:

```text
if image range is [0, 1], multiply by 255
if image range is [-1, 1], convert to [0, 255]
otherwise keep the existing scale
```

The active dataset path produces `[0, 1]`, so the usual path is:

```text
[0, 1] CT tensor -> [0, 255] tensor for pretrained encoders
```

### `forward(images)`

This is used for source, target, and midpoint images when the pipeline does not need gradients through the image input.

```text
images
    -> _prepare_images
    -> medsam_encoder
    -> attn_pool
    -> raw_ea
    -> vit
    -> raw_ed
    -> _format_output
    -> ConditioningOutput(ea=e_a, ed=e_d)
```

### `forward_with_input_grad(images)`

This is used for generated predictions when embedding losses must backpropagate into the image predictor. The conditioner weights remain frozen, but gradients can flow:

```text
embedding loss -> generated image -> DoseConditionedUNet parameters
```

This is how `dose`, `anatomy`, `manifold`, `order`, and `smooth` losses can affect the U-Net output.

## Pretrain Support: `pretrain.py`

The active runtime uses two classes from this file.

### `MultiHeadSpatialPool`

Input:

```text
MedSAM feature map: [B, 256, H, W]
```

Processing:

1. A `1 x 1` conv creates multiple spatial attention maps.
2. Softmax over spatial positions produces attention weights.
3. Each attention head pools MedSAM features.
4. Pooled heads are concatenated.
5. A linear projection and layer norm produce `e_a`.

Output:

```text
e_a: [B, 256]
attention weights
```

In this pipeline, the anatomy embedding `e_a` conditions the U-Net and is also used by the anatomy loss.

### `FrozenViTWithTrainableHeads`

This provides the dose embedding branch used by `DAPretrainedConditioner`.

Input:

```text
CT image scaled for the pretrained ViT path
```

Processing:

1. Convert to 3-channel.
2. Resize to `224 x 224`.
3. Apply ViT image normalization.
4. Run frozen ViT backbone.
5. Run the loaded `head1`.

Output:

```text
e_d: [B, 1024]
```

In this pipeline, `e_d` represents the dose appearance embedding. The source `e_d`, target `e_d`, midpoint `e_d`, and prediction `e_d` are used in conditioning and losses.

## Conditioner Diagram

```mermaid
flowchart TD
    A["CT image B x 1 x H x W, normalized [0,1]"] --> B["_prepare_images: scale to [0,255]"]
    B --> C["MedSAM image encoder, frozen"]
    C --> D["MedSAM spatial features B x 256 x h x w"]
    D --> E["MultiHeadSpatialPool"]
    E --> F["e_a anatomy embedding B x 256"]
    B --> G["Frozen ViT backbone + loaded head1"]
    G --> H["e_d dose embedding B x 1024"]
    F --> I["ConditioningOutput"]
    H --> I
```

## Backbone File: `src/dose_trajectory_backbone.py`

This file defines the active image prediction network: `DoseConditionedUNet`.

### `FiLMResnetBlock`

Inputs:

```text
x: image feature map [B, C, H, W]
cond: fused condition vector [B, cond_dim]
```

Main operations:

1. Weight-standardized convolution.
2. GroupNorm.
3. Condition MLP produces `scale` and `shift`.
4. FiLM modulation:

```text
hidden = hidden * (1 + scale) + shift
```

5. SiLU activation.
6. Add skip projection from input to output channel count.

This lets dose/anatomy conditioning influence every spatial feature block.

### `DoseConditionedUNet.__init__()`

Default construction from the entry script:

```text
dim = args.model_dim = 32 by default
dim_mults = (1, 2, 4, 8)
channels = 1
ea_dim = conditioner.expected_ea_dim = 256
ed_dim = conditioner.expected_ed_dim = 1024
use_checkpoint = not args.disable_checkpointing
```

With the default `dim=32`, the feature widths are:

```text
32 -> 32 -> 64 -> 128 -> 256
```

The condition dimension is:

```text
cond_dim = dim * 4 = 128
```

### `build_condition(...)`

The U-Net receives scalar doses and embeddings:

```text
source_dose
target_dose
e_a
e_d_source
e_d_target
```

It first creates scalar dose features:

```text
[source_dose, target_dose, target_dose - source_dose]
```

Then it computes:

```text
cond =
    dose_mlp([source_dose, target_dose, dose_delta])
  + ea_mlp(e_a)
  + ed_source_mlp(e_d_source)
  + ed_target_mlp(e_d_target)
```

This single fused condition vector is reused in all FiLM and Mamba blocks.

### `forward(...)`

Inputs:

| Input | Shape | Comes from |
|---|---|---|
| `source` | `[B, 1, H, W]` | Dataset batch |
| `source_dose` | `[B]` | Dataset batch |
| `target_dose` | `[B]` | Dataset batch |
| `e_a` | `[B, 256]` | Source conditioner output |
| `e_d_source` | `[B, 1024]` | Source conditioner output |
| `e_d_target` | `[B, 1024]` | Target or manifold target embedding |

Forward path:

1. Build fused `cond`.
2. Create Mamba context token from `e_a`:

```text
context = e_a.unsqueeze(1)
```

3. Apply initial `7 x 7` convolution.
4. Run down blocks:

```text
FiLMResnetBlock -> MambaBlock -> Downsample
```

5. Run middle blocks:

```text
FiLMResnetBlock -> MambaBlock
```

6. Run up blocks with skip connections:

```text
concat skip -> FiLMResnetBlock -> MambaBlock -> Upsample
```

7. Concatenate the initial feature map.
8. Run final FiLM block and final `1 x 1` convolution.
9. Output the predicted target-dose image.

In the default entry-script setting, the output head predicts a learned correction that is added to the source image. With the direct-output flag, the final convolution output itself is used as the prediction.

## Shared Backbone Blocks: `src/da_backbone.py`

`DoseConditionedUNet` imports these pieces from `src/da_backbone.py`.

| Class/function | Role in the active U-Net |
|---|---|
| `WeightStandardizedConv2d` | Convolution whose weights are normalized before convolution. Used inside FiLM blocks. |
| `MambaBlock` | Spatial state-space/attention block used after each FiLM block. |
| `Downsample(dim, dim_out)` | Strided convolution that halves spatial resolution. |
| `Upsample(dim, dim_out)` | Nearest upsample plus convolution that doubles spatial resolution. |

### `MambaBlock`

Inputs:

```text
x: feature map [B, C, H, W]
context: e_a token [B, 1, 256]
time_emb: fused condition vector [B, cond_dim]
```

Main operations:

1. Convert feature map to channel-last layout.
2. Use the condition vector to produce adaptive modulation values.
3. Apply `SS2D`, the 2D state-space module.
4. Apply attention block.
5. Add both modulated outputs back into the feature map.

The active `DoseConditionedUNet` sets `cross=False`, so the attention branch uses transposed spatial attention. The `context` is still passed through the Mamba path.

## State-Space Module: `src/emamba2.py`

The active U-Net uses `SS2D` through `MambaBlock`.

### `SS2D`

`SS2D` is a 2D selective state-space layer. In this architecture it gives each U-Net resolution block a way to model wider spatial dependencies than local convolution alone.

High-level flow:

```text
feature map
    -> input projection
    -> depthwise convolution
    -> 2D selective scan paths
    -> output normalization
    -> output projection
```

The result is combined with the U-Net feature map inside `MambaBlock`.

## DoseConditionedUNet Diagram

```mermaid
flowchart TD
    A["source image B x 1 x H x W"] --> B["Initial 7x7 conv"]
    C["source_dose, target_dose, dose_delta"] --> D["dose_mlp"]
    E["source e_a"] --> F["ea_mlp"]
    G["source e_d"] --> H["ed_source_mlp"]
    I["target e_d"] --> J["ed_target_mlp"]
    D --> K["fused condition vector"]
    F --> K
    H --> K
    J --> K
    E --> L["context token e_a.unsqueeze(1)"]
    B --> M["Down 1: FiLM + Mamba + downsample"]
    K --> M
    L --> M
    M --> N["Down 2: FiLM + Mamba + downsample"]
    K --> N
    L --> N
    N --> O["Down 3: FiLM + Mamba + downsample"]
    K --> O
    L --> O
    O --> P["Down 4: FiLM + Mamba + conv"]
    K --> P
    L --> P
    P --> Q["Middle FiLM + Mamba"]
    K --> Q
    L --> Q
    Q --> R["Up 1: concat skip + FiLM + Mamba + upsample"]
    K --> R
    L --> R
    R --> S["Up 2: concat skip + FiLM + Mamba + upsample"]
    K --> S
    L --> S
    S --> T["Up 3: concat skip + FiLM + Mamba + upsample"]
    K --> T
    L --> T
    T --> U["Up 4: concat skip + FiLM + Mamba + conv"]
    K --> U
    L --> U
    U --> V["Concat initial feature"]
    V --> W["Final FiLM block"]
    K --> W
    W --> X["Final 1x1 conv"]
    X --> Y["predicted target-dose image"]
```

## Pipeline File: `src/dose_trajectory_pipeline.py`

This file is the core training computation. It owns the model, conditioner, loss weights, and manifold bank.

### `DoseTrajectoryLossWeights`

Dataclass containing:

```text
l1
ssim
dose
consistency
anatomy
manifold
order
smooth
```

The entry script fills these from the `--lambda_*` arguments.

### `OnlineDoseManifoldBank`

The manifold bank stores running dose embedding anchors:

```text
dose_values: sorted available doses
centroids: [num_anatomies, num_doses, ed_dim]
counts: [num_anatomies, num_doses]
```

It is updated during training using real source, target, and midpoint embeddings.

Main methods:

| Method | Role |
|---|---|
| `_dose_indices(doses)` | Matches a dose scalar to the nearest entry in `dose_values`. |
| `update(embeddings, doses, anatomy_labels)` | Updates anatomy-dose centroids using EMA momentum. |
| `manifold_loss(embeddings, anatomy_labels)` | Penalizes prediction dose embeddings far from known anchors for the same anatomy. |
| `interpolate(target_dose, anatomy_label)` | Estimates a target dose embedding from nearby stored anchors when a target image embedding is not supplied. |

Important distinction:

```text
Dataset training samples real dose folders.
Manifold interpolation estimates an embedding for prediction when target_ed is missing.
It does not create training CT images at missing dose percentages.
```

### `DoseTrajectoryPipeline.__init__()`

Stores:

```text
self.model = DoseConditionedUNet
self.conditioner = DAPretrainedConditioner
self.loss_weights = DoseTrajectoryLossWeights
self.manifold_bank = OnlineDoseManifoldBank
```

### `_encode_no_grad(images)`

Calls the conditioner without updating conditioner parameters. Used for source, target, and midpoint images.

### `_encode_with_input_grad(images)`

Calls the conditioner while preserving gradients with respect to the input image. Used for generated predictions so embedding losses train the U-Net output.

### `_predict(...)`

Calls the active model:

```text
model(
    source,
    source_dose,
    target_dose,
    source_condition.ea,
    source_condition.ed,
    target_ed
)
```

### `forward(batch)`

This is the training forward pass.

```mermaid
sequenceDiagram
    participant T as Trainer
    participant P as DoseTrajectoryPipeline
    participant C as Conditioner
    participant M as DoseConditionedUNet
    participant B as ManifoldBank
    T->>P: forward(batch)
    P->>C: encode source, no grad
    C-->>P: source e_a, source e_d
    P->>C: encode target, no grad
    C-->>P: target e_a, target e_d
    P->>M: source, source_dose, target_dose, source e_a, source e_d, target e_d
    M-->>P: prediction
    P->>B: update source and target dose anchors
    P->>P: compute L1 and SSIM
    P->>C: encode prediction with input grad
    C-->>P: prediction e_a, prediction e_d
    P->>P: compute dose, anatomy, manifold, order losses
    alt batch has real midpoint
        P->>C: encode midpoint, no grad
        C-->>P: midpoint e_d
        P->>M: source -> midpoint
        M-->>P: pred_mid
        P->>M: pred_mid -> target
        M-->>P: pred_two_step
        P->>P: consistency and smooth losses
    end
    P-->>T: losses dict including total and prediction
```

Step-by-step:

1. Read `source`, `target`, `source_dose`, `target_dose`, and `anatomy_label`.
2. Encode source with no parameter updates:

```text
source_condition.ea
source_condition.ed
```

3. Encode target with no parameter updates:

```text
target_condition.ea
target_condition.ed
```

4. Predict:

```text
prediction = source -> target_dose
```

5. Update manifold bank using real source and target embeddings.
6. Compute image losses.
7. Encode prediction with input gradients if embedding losses are active.
8. Compute embedding and manifold losses.
9. If `has_mid` is true for any sample, run midpoint path.
10. Weighted sum becomes `losses["total"]`.
11. Return all losses plus `losses["prediction"]`.

## Training Forward Pass Diagram

```mermaid
flowchart TD
    A["DoseTrajectoryBatch"] --> B["source image"]
    A --> C["target image"]
    A --> D["source_dose"]
    A --> E["target_dose"]
    A --> F["anatomy_label"]
    B --> G["conditioner(source)"]
    C --> H["conditioner(target)"]
    G --> I["source e_a"]
    G --> J["source e_d"]
    H --> K["target e_d"]
    B --> L["DoseConditionedUNet"]
    D --> L
    E --> L
    I --> L
    J --> L
    K --> L
    L --> M["prediction"]
    M --> N["L1 + SSIM with target"]
    M --> O["conditioner(prediction) with input grad"]
    O --> P["prediction e_a + prediction e_d"]
    P --> Q["dose/anatomy/manifold/order losses"]
    F --> R["manifold bank"]
    J --> R
    K --> R
    R --> Q
    A --> S{"has real midpoint?"}
    S -- "Yes" --> T["midpoint consistency + smoothness"]
    S -- "No" --> U["midpoint terms stay zero"]
    N --> V["weighted total"]
    Q --> V
    T --> V
    U --> V
    V --> W["backprop"]
```

## Losses In Detail

The pipeline computes:

```text
total =
    lambda_l1          * l1
  + lambda_ssim        * ssim
  + lambda_dose        * dose
  + lambda_consistency * consistency
  + lambda_anatomy     * anatomy
  + lambda_manifold    * manifold
  + lambda_order       * order
  + lambda_smooth      * smooth
```

### `l1`

```text
F.l1_loss(prediction, target)
```

Direct pixel reconstruction loss against the real target-dose image.

### `ssim`

```text
1 - compute_ssim(prediction.clamp(0, 1), target.clamp(0, 1))
```

Structural similarity loss on normalized CT images.

### `dose`

```text
1 - cosine_similarity(prediction e_d, target e_d)
```

Makes the generated image look like the target dose in embedding space.

### `anatomy`

```text
1 - cosine_similarity(prediction e_a, source e_a)
```

Preserves source anatomy while changing dose appearance.

### `manifold`

```text
distance from prediction e_d to nearest known anatomy-dose centroid
```

Keeps generated dose embeddings near the observed dose embedding manifold.

### `order`

```text
-cosine_similarity(
    prediction e_d - source e_d,
    target e_d - source e_d
)
```

Encourages the prediction embedding to move in the same direction as the real source-to-target embedding change.

### `consistency`

Used only when there is a real midpoint dose.

```text
direct prediction: source -> target
two-step prediction: source -> midpoint -> target
consistency = mean(abs(two-step prediction - direct prediction))
```

### `smooth`

Used only when there is a real midpoint dose and smoothness weight is active.

```text
velocity_1 = (midpoint e_d - source e_d) / (mid_dose - source_dose)
velocity_2 = (prediction e_d - midpoint e_d) / (target_dose - mid_dose)
smooth = mean(abs(velocity_2 - velocity_1))
```

This encourages embedding movement to be smooth across real dose levels.

## Loss Computation Graph

```mermaid
flowchart TD
    A["prediction image"] --> B["L1 with target image"]
    A --> C["SSIM with target image"]
    A --> D["conditioner with input grad"]
    D --> E["prediction e_d"]
    D --> F["prediction e_a"]
    G["target e_d"] --> H["dose embedding loss"]
    E --> H
    I["source e_a"] --> J["anatomy loss"]
    F --> J
    E --> K["manifold loss"]
    L["anatomy_label"] --> K
    M["source e_d"] --> N["order loss"]
    G --> N
    E --> N
    O["direct prediction"] --> P["midpoint consistency"]
    Q["two-step prediction"] --> P
    R["source e_d, midpoint e_d, prediction e_d"] --> S["smoothness loss"]
    B --> T["weighted total"]
    C --> T
    H --> T
    J --> T
    K --> T
    N --> T
    P --> T
    S --> T
```

## Midpoint Consistency Path

The midpoint path is active only when `has_mid=True`, meaning the dataset found a real dose folder between source and target.

Example:

```text
source_dose = 0.20
target_dose = 0.50
available real middle dose = 0.35
```

Then:

1. Encode the real midpoint image to get `midpoint e_d`.
2. Predict source to midpoint:

```text
pred_mid = model(source, source_dose, mid_dose, source e_a, source e_d, midpoint e_d)
```

3. Predict midpoint to target:

```text
pred_two_step = model(pred_mid, mid_dose, target_dose, source e_a, midpoint e_d, target e_d)
```

4. Compare the two-step result against the direct source-to-target result:

```text
prediction = model(source, source_dose, target_dose, source e_a, source e_d, target e_d)
```

5. Compute consistency and smoothness losses.

```mermaid
flowchart TD
    A["source image at source_dose"] --> B["direct model call: source -> target"]
    C["target e_d"] --> B
    B --> D["direct prediction"]
    E["real midpoint image"] --> F["conditioner(midpoint)"]
    F --> G["midpoint e_d"]
    A --> H["model call: source -> midpoint"]
    G --> H
    H --> I["pred_mid"]
    I --> J["model call: midpoint -> target"]
    G --> J
    C --> J
    J --> K["pred_two_step"]
    D --> L["compare"]
    K --> L
    L --> M["consistency loss"]
    N["source e_d"] --> O["embedding velocity source -> midpoint"]
    G --> O
    G --> P["embedding velocity midpoint -> prediction"]
    Q["prediction e_d"] --> P
    O --> R["smoothness loss"]
    P --> R
```

## Trainer File: `src/dose_trajectory_trainer.py`

The trainer owns the optimization loop, checkpointing, preview saving, and evaluation.

### `DoseTrajectoryTrainer.__init__()`

Main setup:

1. Stores `args`, `pipeline`, and `pipeline_name`.
2. Selects device:

```text
cuda if available else cpu
```

3. Moves pipeline to device.
4. Enables AMP if CUDA is available and `--disable_amp` is not used.
5. Creates `GradScaler`.
6. Creates checkpoint folders:

```text
checkpoints/{args.name}/
checkpoints/{args.name}/sample/
```

7. Creates logger:

```text
train.log for training
test.log for evaluation
```

8. Builds Adam optimizer over trainable pipeline parameters.
9. If training, creates `DoseTrajectoryDataset(phase="train512")` and wraps it in an infinite `cycle(DataLoader(...))`.

### Training DataLoader

Training dataset call:

```text
DoseTrajectoryDataset(
    phase="train512",
    data_root=args.data_root,
    available_doses=args.available_doses,
    include_midpoint=not args.disable_midpoint,
    slice_stride=args.slice_stride,
    max_items=args.train_max_items
)
```

Training loader:

```text
shuffle=True
drop_last=True
batch_size=args.train_batch_size
num_workers=args.num_workers
```

### `_build_test_loader()`

Evaluation dataset call:

```text
DoseTrajectoryDataset(
    phase="test",
    data_root=args.data_root,
    available_doses=args.available_doses,
    fixed_pairs=args.eval_pairs,
    include_midpoint=not args.disable_midpoint,
    slice_stride=args.slice_stride,
    max_items=args.test_dataset_max_items
)
```

Evaluation uses fixed dose pairs instead of random pair sampling.

### `_to_device(batch)`

Moves tensors to CUDA/CPU. For image tensors `source`, `target`, and `mid`, it also resizes to `args.image_size` if needed:

```text
F.interpolate(..., size=(image_size, image_size), mode="bilinear")
```

### `train()`

Training loop:

```mermaid
flowchart TD
    A["next batch from train_loader"] --> B["_to_device"]
    B --> C["pipeline.train()"]
    C --> D["AMP autocast if enabled"]
    D --> E["outputs = pipeline(batch)"]
    E --> F["total_loss = outputs['total']"]
    F --> G["optimizer.zero_grad"]
    G --> H["GradScaler backward"]
    H --> I{"max_grad_norm > 0?"}
    I -- "Yes" --> J["unscale + clip_grad_norm"]
    I -- "No" --> K["skip clipping"]
    J --> L["optimizer step"]
    K --> L
    L --> M["scaler update"]
    M --> N["increment step"]
    N --> O{"log step?"}
    O -- "Yes" --> P["write scalar losses and prediction stats"]
    N --> Q{"save step?"}
    Q -- "Yes" --> R["save checkpoint + preview"]
    N --> S{"test step?"}
    S -- "Yes" --> T["evaluate"]
```

The logged prediction stats include:

```text
pred_min
pred_mean
pred_max
pred_frac_black
pred_frac_white
```

These are logging outputs from the active trainer.

### `save(milestone)` And `load(milestone)`

Checkpoint path:

```text
checkpoints/{args.name}/sample/model-{milestone}.pt
```

Saved fields:

```text
step
model: pipeline.state_dict()
optimizer
scaler if AMP is enabled
pipeline_name
```

### `_predict_with_target_embedding(batch)`

Evaluation and preview prediction uses the real target image embedding:

```text
target_condition = pipeline._encode_no_grad(batch["target"])
prediction = pipeline.predict(
    source,
    source_dose,
    target_dose,
    target_ed=target_condition.ed,
    anatomy_label=anatomy_label
)
```

That means evaluation has the target dose embedding available from the real target image.

### `_save_preview(batch, milestone)`

Saves a 4-panel image:

```text
source
target
pred
pred-source
```

The images are saved in:

```text
checkpoints/{args.name}/sample/sample-{milestone}.png
```

### `evaluate(milestone)`

Evaluation loop:

1. Build or reuse test loader.
2. For each fixed-pair batch:
   - move batch to device
   - predict with target embedding
   - compute PSNR, SSIM, RMSE, L1
   - encode source, target, and prediction
   - compute dose cosine, anatomy cosine, order cosine
   - save plots up to `test_plot_limit`
   - aggregate per-pair metrics
3. Log global metrics and per-pair metrics.

### `test()`

Requires `--epoch`, loads checkpoint `model-{epoch}.pt`, then calls `evaluate(milestone=epoch)`.

## Prediction Path

`DoseTrajectoryPipeline.predict(...)` is used by the trainer during preview and evaluation.

Inputs:

```text
source_image
source_dose
target_dose
optional target_ed
optional anatomy_label
```

Flow:

1. Convert scalar float doses to batch tensors if needed.
2. Encode the source image.
3. If `target_ed` is provided, use it.
4. If `target_ed` is missing, call `manifold_bank.interpolate(target_dose, anatomy_label)`.
5. Run `_predict(...)`.
6. Clamp prediction to `[0, 1]`.

```mermaid
flowchart TD
    A["source image"] --> B["conditioner(source)"]
    B --> C["source e_a + source e_d"]
    D["source_dose"] --> E["DoseConditionedUNet"]
    F["target_dose"] --> E
    C --> E
    G{"target_ed supplied?"}
    G -- "Yes" --> H["use target_ed"]
    G -- "No" --> I["manifold_bank.interpolate(target_dose)"]
    H --> E
    I --> E
    A --> E
    E --> J["prediction"]
    J --> K["clamp to [0,1]"]
```

During trainer evaluation, `target_ed` is supplied from the real target image. The manifold interpolation path is for prediction calls where a target image embedding is not supplied.

## Evaluation Path

```mermaid
flowchart TD
    A["trainer.test()"] --> B["load checkpoint by --epoch"]
    B --> C["evaluate(milestone)"]
    C --> D["DoseTrajectoryDataset phase=test"]
    D --> E["fixed source-target dose pairs"]
    E --> F["batch"]
    F --> G["_predict_with_target_embedding"]
    G --> H["condition target to get target e_d"]
    H --> I["pipeline.predict"]
    I --> J["prediction"]
    J --> K["PSNR, SSIM, RMSE, L1"]
    J --> L["condition prediction"]
    F --> M["condition source and target"]
    L --> N["dose_cos, anatomy_cos, order_cos"]
    M --> N
    K --> O["aggregate metrics"]
    N --> O
    O --> P["log global and pair metrics"]
```

## Helper File: `src/pipeline_trainer.py`

This file supplies helper functions used by `DoseTrajectoryTrainer`.

| Helper | Used for |
|---|---|
| `set_seed(seed)` | Seeds Python, NumPy, and PyTorch before modules are built. |
| `cycle(loader)` | Repeats the training DataLoader forever. |
| `build_logger(log_path, name)` | Creates file and stream loggers. |
| `make_dir(path)` | Creates checkpoint and sample directories. |
| `get_pyplot()` | Uses Matplotlib Agg backend for saving previews without a display. |
| `compute_rmse(...)` | Evaluation RMSE. |
| `compute_psnr(...)` | Evaluation PSNR. |
| `compute_ssim(...)` | Evaluation SSIM. |

There is also a generic `PipelineTrainer` class in this file, but the active entry script uses `DoseTrajectoryTrainer` instead.

## Utility File: `src/util.py`

The training pipeline imports `compute_ssim` from here for the SSIM loss.

Active use:

```text
losses["ssim"] = 1 - compute_ssim(prediction.clamp(0, 1), target.clamp(0, 1))
```

This SSIM is part of the training objective. Evaluation SSIM in `DoseTrajectoryTrainer` comes from `src/pipeline_trainer.py`.

## End-To-End Tensor Flow

```mermaid
flowchart LR
    A[".npy CT slice"] --> B["HU tensor"]
    B --> C["CTWindowNormalizer"]
    C --> D["source/target/mid in [0,1]"]
    D --> E["DataLoader batch"]
    E --> F["Trainer _to_device"]
    F --> G["Conditioner source"]
    F --> H["Conditioner target"]
    G --> I["source e_a Bx256"]
    G --> J["source e_d Bx1024"]
    H --> K["target e_d Bx1024"]
    F --> L["source image Bx1xHxW"]
    L --> M["DoseConditionedUNet"]
    I --> M
    J --> M
    K --> M
    M --> N["prediction Bx1xHxW"]
    N --> O["losses"]
    O --> P["backprop into U-Net"]
```

## Active Training Step In Plain Language

One training step does this:

1. Pick an aligned slice group.
2. Pick a real lower source dose and a real higher target dose.
3. Optionally pick a real midpoint dose between them.
4. Load source, target, and midpoint `.npy` images.
5. Normalize HU to `[0, 1]`.
6. Move tensors to GPU/CPU.
7. Encode source image:

```text
source -> source e_a, source e_d
```

8. Encode target image:

```text
target -> target e_a, target e_d
```

9. Predict the target-dose image:

```text
model(source, source_dose, target_dose, source e_a, source e_d, target e_d)
```

10. Compare prediction with the real target image.
11. Encode prediction for embedding losses.
12. Update manifold anchors using real dose embeddings.
13. If midpoint exists, compare direct and two-step paths.
14. Add all weighted losses.
15. Backpropagate total loss.
16. Step Adam optimizer.

## What Goes Into The U-Net

The U-Net does not receive the target image pixels directly. It receives:

```text
source image pixels
source dose scalar
target dose scalar
source anatomy embedding e_a
source dose embedding e_d_source
target dose embedding e_d_target
```

During training, `e_d_target` comes from the real target image. During evaluation in the trainer, `e_d_target` also comes from the real target image. During a standalone prediction call without target image embedding, `e_d_target` can be estimated by the manifold bank.

## Dose Sampling Versus Embedding Interpolation

These are separate concepts:

| Concept | Where it happens | What it means |
|---|---|---|
| Dataset dose sampling | `DoseTrajectoryDataset._sample_doses()` | Chooses source, target, and midpoint from real folders only. |
| Fixed eval pairs | `DoseTrajectoryDataset._build_fixed_items()` | Uses only real aligned fixed pairs requested by `--eval_pairs`. |
| Manifold interpolation | `OnlineDoseManifoldBank.interpolate()` | Estimates a dose embedding when no target image embedding is supplied to prediction. |

Training does not create a CT image for a missing random dose. It learns from real aligned dose images.

## Active Pipeline Summary

```text
medsem-dose-trajectory.py
    parse args
    build conditioner
    build U-Net
    build loss weights
    build pipeline
    build trainer

DoseTrajectoryTrainer
    build DoseTrajectoryDataset
    create DataLoader
    call pipeline(batch)
    backprop losses["total"]
    save checkpoints and previews
    evaluate fixed pairs

DoseTrajectoryPipeline
    encode source and target
    predict target-dose image
    update manifold bank
    compute losses
    optionally run midpoint path

DoseConditionedUNet
    fuse dose scalars, anatomy embedding, source dose embedding, target dose embedding
    run conditioned U-Net
    output target-dose prediction

DAPretrainedConditioner
    source/target/prediction image
    MedSAM -> anatomy embedding e_a
    ViT head -> dose embedding e_d

DoseTrajectoryDataset
    group aligned real slices
    sample real source < target dose pairs
    normalize HU [-2000, 1000] to [0, 1]
```
