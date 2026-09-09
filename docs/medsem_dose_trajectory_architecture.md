# `medsem-dose-trajectory.py` — Full Architecture Document

## What this program does

`medsem-dose-trajectory.py` is Phase 2. It trains or evaluates a model that moves a CT image from a lower radiation dose to a higher dose. It learns **velociaty**—how pixels should change for a small dose increase—instead of learning only one enormous 5%-to-100% jump.

For a five-year-old: a grainy CT is like a speckled drawing. The model learns lots of small “make this slightly cleaner” moves. It reads an anatomy card and a dose/noise card made by Phase 1, then takes those small moves until it reaches the desired dose.

## How the entry script assembles everything

At startup the script parses arguments, sets random seeds, builds the MedSEM conditioner, builds the dose-conditioned U-Net, packages the loss weights and model into `DoseFlowPipeline`, and hands that pipeline to `DoseTrajectoryTrainer`. The resulting architecture has five layers of responsibility: the entry point assembles components; the trainer owns optimization and evaluation; the pipeline owns trajectory supervision and integration; the conditioner provides frozen cards; and the U-Net predicts velocity.

## Full system flow

| Symbol | Meaning | Default shape |
| --- | --- | --- |
| `source` / `x_s` | Real lower-dose CT image | `(B,1,H,W)` |
| `target` / `x_t` | Real higher-dose CT image | `(B,1,H,W)` |
| `mid` / `x_m` | Real dose between source/target when it exists | `(B,1,H,W)` |
| `d_s`, `d_t`, `d_m` | Normalized doses | `(B,)` |
| `e_a` | Frozen anatomy embedding | `(B,256)` |
| `e_d` | Frozen dose/noise embedding | `(B,1024)` |
| `c` | Combined U-Net condition | `(B,128)` for `model_dim=32` |
| `v` | Pixel change per unit dose | `(B,1,H,W)` |


## Dataset: `DoseTrajectoryDataset`

### Alignment contract and folders

Matching filenames are the alignment contract. `patient_001/5%/slice_0001.npy` is considered the same physical slice as `patient_001/50%/slice_0001.npy` only because anatomy, patient, and filename match.

`_collect_groups()` normalizes anatomy names (`abdomen`/`abdominal` → 0; `lungs`/`lung`/`chest` → 1; otherwise 2), reads supported dose folders, drops unrequested dose levels, builds a filename-to-dose-map, and keeps only slices that have at least two dose files.

### Sampling a batch item

During training, the source is randomly selected from a dose that has a higher dose available; target is randomly selected above source. If a real available dose lies strictly between them, the dataset selects it as midpoint. Otherwise `has_mid=False` and the source dose/image act as placeholders only.

During test, the loader expands only fixed pairs from the fixed evaluation-pair configuration that actually exist in the group. Its midpoint is the central available dose between source and target.

### Preprocessing and transforms

All trajectory images use the CT window centered at −500 HU with width 3000 HU, which clips to the interval [−2000,1000] and maps that interval to `[0,1]`. Training adds random flip and random 90° rotation. Source, target, and midpoint call three separate transform streams (indices 0, 1, 2). This is the exact implementation; it does not explicitly sample a transform once and replay it jointly across the aligned triple.

Returned values are source/target/mid tensors, all doses, `has_mid`, anatomy labels/names, patient and slice metadata, a `sample_name`, and original file paths.

## Frozen MedSEM conditioner

`build_conditioner("medsem")` builds `DAPretrainedConditioner` from `src/da_pretrained.py`. It checks the MedSAM and Phase-1 checkpoint paths and requires the `segment_anything` package.

It creates a frozen CPU-safe MedSAM encoder, a four-head spatial pool restored from `attn_pool`, and a frozen ViT whose restored `head1` comes from `medclip_head1`. Its normal call returns an anatomy vector of 256 values and a dose vector of 1024 values for each image.

`_prepare_images()` requires BCHW input, retains only channel 0, and converts `[0,1]` input to pixel-scale `[0,255]`. MedSAM repeats to RGB, resizes to 1024², and uses MedSAM normalization. The ViT repeats to RGB, resizes to 224², divides by 255, applies ImageNet normalization, then runs frozen ViT plus Phase-1 head.

`forward()` has no image gradient; `forward_with_input_grad()` keeps a gradient path from a generated image back into the U-Net while still freezing all conditioner parameters. It is used only for optional embedding losses.

`da_pretrained.py` imports shared definitions from `pretrain.py`, while the reduced pretraining script is `pretrain_less.py`. Their bridge is the state-dict layout and layer shape—especially `attn_pool` and `medclip_head1`—not the filename. Keep that contract when changing architecture.

## `DoseConditionedUNet`

### Condition building

The U-Net receives source image, source/target doses, source anatomy card, and source/target dose cards. It adds four learned descriptions: a nonlinear encoding of source dose, target dose, and their difference; a linear anatomy encoding; a linear source-dose embedding encoding; and a linear target-dose embedding encoding. At `model_dim=32`, each branch produces 128 values. `c` is a single instruction card that says “this body region, this starting dose, this destination dose.”

### Image path

With default width, an initial 7×7 convolution makes 32 channels, four encoder stages apply FiLM residual processing and Mamba then downsample, a 256-channel middle repeats that processing, and four decoder stages concatenate corresponding skips before FiLM, Mamba, and upsampling. A final FiLM block combines the decoder result with the original 32-channel feature and a 1×1 convolution produces one velocity channel. Skip connections let the decoder reuse fine detail from the encoder rather than reconstructing every small anatomical edge from a narrow middle layer.

### FiLM and Mamba blocks

`FiLMResnetBlock` contains a weight-standardized 3×3 convolution, GroupNorm, SiLU, residual path, and an MLP that produces per-channel scale and shift from `c`. It scales each normalized channel by one plus its learned scale and then adds its learned shift. So a block can behave differently at 5%→20% than at 50%→100%.

`MambaBlock` uses condition-modulated LayerNorm, SS2D selective state-space image scanning, transposed attention, learned gates, and residual additions. SS2D in `src/emamba2.py` attempts a CUDA selective-scan extension and warns/falls back when unavailable. `e_a` is passed as context, but the selected `cross=False` `TransposedAttention` route does not directly use that context; anatomy still modulates the block through `c`.

Activation checkpointing is enabled during training by default: it recomputes selected blocks during backward pass to save GPU memory. the activation-checkpointing disable setting turns it off. The entry script sets `predict_residual=False`, so the final output is interpreted directly as velocity, not a residual image.

## `DoseFlowPipeline`: the flow mathematics

### Main rule

For true endpoints x_s at source dose d_s and x_t at target dose d_t, reference velocity is the image difference x_t minus x_s divided by the dose interval d_t minus d_s. An Euler step adds predicted velocity multiplied by the next dose interval to the current image. This is the model small move-toward-cleaner-dose rule.

### Continuous supervision

`_continuous_flow_supervision()` samples a fraction `α` between 0.0001 and 0.9999, then creates an artificial state by linear interpolation of image, dose, and dose embedding between real endpoints. The U-Net predicts velocity from this temporary state toward `d_t`. The endpoint estimate adds predicted velocity multiplied by the remaining interval from d-alpha to d-t. Velocity MSE compares `v_pred` to `v_target`. This teaches a continuous dose path, not only jumps between named data folders.

### Midpoint consistency

With a valid real midpoint, the pipeline learns source→midpoint and midpoint→target velocity objectives. It compares a direct Euler endpoint with the result of source-to-midpoint followed by midpoint-to-target Euler updates. Their mean absolute difference is `consistency`. If `lambda_smooth > 0`, generated midpoint/final images are condition-encoded with gradient and their two dose-embedding velocities are compared for smoothness.

### Online dose-manifold bank

The bank is a persistent table indexed by anatomy label and configured dose, with one 1024-value centroid and one count per cell. Every observed source/target/midpoint `e_d` updates its centroid by exponential moving average using `manifold_momentum`. During prediction, the bank retrieves surrounding dose cards, preferring anatomy-specific values, otherwise averaging available anatomy values. It interpolates them spherically when appropriate and linearly when angles are nearly identical. The bank is saved in Phase-2 checkpoints.

### All losses

| Name | Meaning | Default weight |
| --- | --- | ---: |
| `velocity` | MSE of predicted and reference velocity | 1.0 |
| `l1` | L1 of predicted and real endpoint | 1.0 |
| `ssim` | `1 - SSIM` of clamped endpoint/target | 1.0 |
| `consistency` | One big Euler step vs. two small steps | 0.3 |
| `dose` | Cosine distance: generated/target `e_d` | 0.0 |
| `anatomy` | Cosine distance: generated/source `e_a` | 0.0 |
| `manifold` | Generated `e_d` distance to stored centroids | 0.0 |
| `order` | Negative cosine of predicted/real embedding direction | 0.0 |
| `smooth` | Difference of two generated embedding velocities | 0.0 |

At defaults, total loss is velocity plus L1 plus structural loss plus 0.3 times consistency. Generated images are only encoded again when an embedding-dependent optional loss is active; this avoids a costly second frozen-encoder pass in the default configuration.

## Trainer and saved outputs

`DoseTrajectoryTrainer` selects CUDA when available, optionally wraps the pipeline in `DataParallel`, creates `checkpoints/<name>/`, writes a train/test log, and builds Adam over every parameter with `requires_grad=True`. The frozen conditioner does not receive optimizer updates.

One optimization step moves a batch to the device, computes the mixed-precision pipeline loss, skips non-finite loss, backpropagates via GradScaler, optionally clips gradients, applies Adam, then logs values. At every save interval, the trainer stores a numbered `.pt` model file and a four-panel preview image under the run sample directory. The checkpoint contains step, the full pipeline state (U-Net, conditioner state, and manifold buffers), optimizer state, scaler state, and pipeline name. The preview has source, real target, prediction, and prediction-minus-source panels.

## Multi-step inference

`DoseFlowPipeline.predict()` encodes the source, then forms a schedule containing source, every configured dose strictly between source and target, and target. With those configured dose stops, a 5%-to-50% request visits 5%, 10%, 20%, 25%, and 50% in order. For each leg, it chooses the next dose embedding from the online manifold bank when possible, asks the U-Net for velocity, performs an Euler update, and clamps the new image to `[0,1]`. The dataset and schedule are designed for increasing dose only.

## Critical evaluation-protocol detail

Built-in evaluation and `evaluate_dose_flow.py` both encode the ground-truth target image before prediction and pass its dose embedding into the predictor. The default reported result is therefore a **target-conditioned reconstruction** protocol: the target dose card comes from the real target image. It is not a blind low-dose-only reconstruction protocol. `predict()` permits `target_ed=None`; then it relies on source and manifold-bank information. These protocols should be labelled and reported separately.

## Exact dose-flow mathematics

### Continuous flow target and Euler endpoint

For one batch element, let source/target images be `x_s,x_t ∈ ℝ^(1×H×W)` and ordered doses be `d_s<d_t`. The code floors delta-d, which is d_t minus d_s, at 10 to the minus three for the continuous-supervision reference slope. It samples alpha uniformly between 10 to the minus four and one minus 10 to the minus four, constructs x-alpha as x_s plus alpha times x_t minus x_s, and constructs d-alpha as d_s plus alpha times delta-d.

The target image itself is linearly interpolated only to create a training state; it is not claimed to be a physically measured CT image at fractional `d_α`. The U-Net is supervised to point from that constructed state toward the real endpoint.

### Image losses and exact global SSIM

The endpoint L1 is the mean absolute endpoint error. SSIM uses means mu-x and mu-y, variances sigma-x-squared and sigma-y-squared, covariance sigma-xy, and constants C1 equal to 0.01 squared and C2 equal to 0.03 squared. Its value is the product of (two mu-x mu-y plus C1) divided by (mu-x-squared plus mu-y-squared plus C1), and (two sigma-xy plus C2) divided by (sigma-x-squared plus sigma-y-squared plus C2). The loss is one minus that ratio. This is one global statistic for the full batch/tensor, not a local sliding-window SSIM. The function converts operands to float32 and clamps its denominator at `10⁻¹²` to avoid AMP numerical failure.

### Midpoint masking and consistency

For samples with `has_mid=True`, the velocity term becomes `0.5(L_vel(source,mid)+L_vel(mid,target))`; samples without a midpoint retain their direct source-to-target velocity term. The code uses `torch.where` to choose this per sample.

It independently computes direct, source-to-midpoint, and midpoint-to-target Euler endpoints. For batch mask m, consistency is the sum of m times the mean absolute direct-versus-two-step error, divided by the larger of the sum of m and one. The masked consistency loss therefore averages only across valid midpoint examples. Thus nonexistent midpoint placeholders never add consistency loss.

### Embedding losses

For two batch vectors `a,b`, cosine distance is `1 - mean_n((a_n·b_n)/(max(||a_n||₂||b_n||₂,ε)))`. Therefore `dose` compares generated/target `e_d`; `anatomy` compares generated/source `e_a`.

`order` is the negative cosine between the predicted and true dose-embedding displacement. Minimizing a negative cosine rewards parallel movement through dose-embedding space. It does not require equal displacement magnitude. For smoothness, the code L2-normalizes source, generated midpoint, and generated final dose embeddings, forms velocity vectors over the two dose intervals, and averages `|v₂-v₁|` over embedding coordinates, masked to real midpoint examples.

### Manifold update, loss, and interpolation

For observation `z` at anatomy index `a` and configured-dose index `k`, the first observation sets `c_(a,k)=z`. With momentum m, every later centroid update is new-centroid equal to one minus m times old-centroid plus m times the observed embedding. Every later observation uses exponential moving average with the configured momentum. For a generated embedding, `L_manifold` selects all populated centroids belonging to that anatomy, then uses nearest-neighbour Euclidean distance; if that anatomy has no populated centroid, it uses all populated centroids. For a requested intermediate dose bracketed by anchors `l,h`, fraction `β`, and normalized vectors `l̂,ĥ`, the bank uses linear interpolation if `sin(θ)<10⁻³`; Otherwise it uses spherical interpolation: each normalized anchor is weighted by sine of its complementary angular fraction divided by sine of the anchor angle, then the result receives the linearly interpolated magnitude. This avoids a straight chord through embedding space when anchor directions differ. It multiplies `z` by the linearly interpolated anchor magnitude. That preserves a curved embedding direction better than ordinary component-wise interpolation when the anchor directions differ.

### Final objective and safety guards

The pipeline finally computes the weighted sum lambda-v times velocity, lambda-one times L1, lambda-s times structural loss, lambda-d times dose, lambda-c times consistency, lambda-a times anatomy, lambda-m times manifold, lambda-o times order, and lambda-sm times smooth loss. At defaults only `velocity`, `l1`, `ssim`, and `0.3·consistency` affect gradients. Optional terms are still returned in the logging dictionary. The code uses a `10⁻⁶` dose-difference floor in Euler steps, a `10⁻³` floor for the continuous target slope, float32 SSIM, and `[0,1]` clamping after every inference step.

## Conditioner interface and precise U-Net operations

`BaseConditioner` records raw and expected dimensions. If an embedding dimension differs, it creates a Xavier-initialized linear projector; if dimensions match, the projector is `Identity`. For the default MedSEM path, raw and expected dimensions are already 256 and 1024, so no projection is active. Its `alignment_summary` is therefore `identity`.

The U-Net maps the three scalar dose features through `Linear(3,128)→SiLU→Linear(128,128)`. It maps `e_a`, source `e_d`, and target `e_d` by separate linear layers into 128 dimensions, then adds all four results. Addition, rather than concatenation, keeps the condition width fixed and lets every downstream block receive one shared `c`.

For each output filter, `WeightStandardizedConv2d` subtracts the mean of all its coefficients and divides by the square root of its coefficient variance plus a datatype-dependent epsilon, where mean and variance are over all input/spatial coefficients of each output channel. `ε=10⁻⁵` for float32 and `10⁻³` otherwise. `FiLMResnetBlock` applies this standardized 3×3 convolution, GroupNorm, condition scale/shift, SiLU, then adds either the identity or a 1×1 residual projection. `_safe_groups()` selects the largest group count no larger than eight that exactly divides the output channels.

The encoder stores a skip tensor *after* its FiLM and Mamba blocks and *before* downsampling. The decoder pops skips in reverse order, concatenates channels, and then processes the result. With `dim=32`, the `dims` list is `[32,32,64,128,256]`; this yields four down blocks, a 256-channel middle, and four symmetric up blocks. The first downsample is 32→32 with stride-two convolution; later ones increase channels. The final block concatenates decoder output with the original 32-channel post-input-convolution residual, then maps 64→32→1.

## SS2D/Mamba behaviour in this architecture

`MambaBlock` converts image features from BCHW to BHWC, applies LayerNorm, and creates six condition-dependent vectors: MSA shift/scale/gate and attention/MLP shift/scale/gate. Abstractly, a state-space scan processes a sequence using a recurrent state such as `h_t=A_t h_(t-1)+B_t x_t`, then emits `y_t=C_t h_t+D x_t`. SS2D adapts that idea to image features through selective multi-directional scans, followed by output normalization/projection.

After SS2D, `MambaBlock` applies `TransposedAttention` because `cross=False`. That attention makes Q, K, V using 1×1 and depthwise 3×3 convolutions; it rearranges them into heads, normalizes Q/K, forms softmax attention, combines V, and projects back. Learned gates from the condition vector control the contribution of SS2D and attention residuals. The passed anatomy context is ignored by this transposed-attention route, but `e_a` already changes all gates/FiLM scales through the common condition vector.

The selective-scan extension is attempted at import time. If it cannot be imported, `emamba2.py` emits a warning and enters its fallback branch. Reproducibility/performance claims must record whether the accelerated extension was active.

## Trainer, checkpoint, and evaluation logic in detail

The training loader is infinite because `cycle(loader)` repeatedly iterates over the DataLoader. It uses shuffle, `drop_last=True`, optional pinned memory, and the requested worker count. `self.step` counts optimizer steps, not epochs. Before every step `_to_device()` moves tensors and only resizes `source`, `target`, and `mid` when their final dimension differs from `image_size`.

AMP is enabled only on CUDA unless the AMP disable setting is passed. Non-finite total loss is logged and skipped after incrementing the step. Otherwise GradScaler scales backward, gradients are unscaled before optional clipping, and scaler/Adam advance. A non-finite clipped gradient norm is logged; GradScaler decides whether to skip the optimizer step.

`save()` serializes the unwrapped DataParallel state when necessary. `load()` requires an existing file, loads model weights with `strict=True`, restores optimizer state, restores scaler only when AMP is enabled and scaler data exists, and restores the saved step. Changing architecture, dimensions, dose-manifold size, or key names will therefore cause a strict-load failure.

For every evaluation item, trainer prediction uses target conditioning. Mean squared error is the average squared pixel error; RMSE is its square root; PSNR is ten times base-ten logarithm of one divided by clamped MSE; and L1 is average absolute pixel error. It also calculates global SSIM and cosine metrics for dose, anatomy, and order. It aggregates each metric overall and by textual pair such as `5->100`. Test plots show source, target, prediction, and prediction-source; `test_plot_limit` bounds the count.

## Implementation boundaries to state in any report

- The main model learns 2-D slice trajectories, not a 3-D volume reconstruction model.
- Source/target alignment, dose labels, and filename correspondence are trusted inputs; the loader cannot prove them.
- Random source/target selection means training distribution depends on how many dose folders each patient/slice possesses.
- Evaluation with ground-truth target `e_d` is conditional reconstruction, not target-free deployment.
- The online manifold bank is stateful and checkpointed; a new empty bank has no learned dose anchors.
- The code clamps output intensities after inference but does not add a physical CT acquisition model or uncertainty estimate.


## Formula reference for the dose-trajectory architecture

Let source and target images be x_s and x_t, with ordered normalized doses d_s and d_t. The reference velocity is v-star = x_t minus x_s divided by max of d_t minus d_s and 0.001. Training samples alpha strictly between zero and one, makes the artificial state x-alpha = x_s plus alpha times x_t minus x_s, and uses d-alpha = d_s plus alpha times d_t minus d_s. The predicted endpoint is x-hat-target = x-alpha plus v-theta times max of d_t minus d-alpha and 0.000001. Velocity loss is the mean squared difference between v-theta and v-star over pixels.

The image term is the mean absolute difference between x-hat-target and x_t. Global SSIM uses image means mu-x and mu-y, variances sigma-x-squared and sigma-y-squared, covariance sigma-xy, and constants C1 equal to 0.01 squared and C2 equal to 0.03 squared. Its luminance factor is two mu-x mu-y plus C1 over mu-x squared plus mu-y squared plus C1. Its contrast-structure factor is two sigma-xy plus C2 over sigma-x-squared plus sigma-y-squared plus C2. Structural loss is one minus the product of those factors.

For a valid midpoint, direct prediction is compared with source-to-midpoint followed by midpoint-to-target prediction. If m is one for a valid midpoint and zero otherwise, consistency is the sum over images of m times mean absolute direct-versus-two-step error, divided by max of the sum of m and one. This ensures placeholder midpoint tensors do not influence the loss.

Cosine distance between embeddings a and b is one minus their dot product divided by max of norm-two of a times norm-two of b and epsilon. Dose loss applies it to generated and target dose cards; anatomy loss applies it to generated and source anatomy cards. Order loss is negative cosine similarity between predicted dose-card displacement and true dose-card displacement, so it prefers the correct direction without forcing the same distance.

For every observed embedding z in anatomy-dose cell a,k, the first centroid equals z. Later centroids use c-new = one minus momentum times c-old plus momentum times z. The manifold penalty is the nearest populated centroid distance. Between lower and upper embedding anchors, the interpolation fraction is beta. If their normalized angle theta is stable, the spherical direction is weighted by sin of one minus beta times theta and sin of beta times theta, each divided by sin theta; its magnitude is interpolated linearly. If sin theta is too small, the bank uses ordinary linear interpolation instead.

The total objective is the weighted sum of velocity, L1, structural, dose, consistency, anatomy, manifold, order, and smooth losses. At default settings it is velocity plus L1 plus structural loss plus 0.3 times consistency. Optional embedding losses stay inactive until their corresponding lambda is set above zero.
