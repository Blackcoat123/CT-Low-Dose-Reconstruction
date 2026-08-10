# `pretrain_less.py` — Full Architecture Document

## What this program does

`pretrain_less.py` is the first of two learning stages. It does **not** create a denoised CT image. It teaches two small learned descriptions, called embeddings, from one CT slice:

- `e_a`: a 256-number anatomy embedding — “what body region is this?”
- `e_d`: a 1024-number dose embedding — “how much dose/noise does this image have?”

For a five-year-old: the program makes two little note cards for every picture. One says “lungs or tummy?” The other says “how grainy is this picture?” The next program reads the cards while it learns how to make a low-dose picture cleaner.

## Entire architecture

| Name | Meaning | Default shape |
| --- | --- | --- |
| `B` | Number of slices in one mini-batch | — |
| `image` | One windowed CT slice | `(B, 1, 512, 512)` |
| `anatomy_label` | Abdomen `0`; lungs `1` | `(B,)` |
| `dose_label` | 5% is `0.05`; HDCT is `1.00` | `(B,)` |
| MedSAM feature map | Local anatomy features | `(B, 256, 64, 64)` |
| `e_a` | Compact anatomy description | `(B, 256)` |
| attention weights | Four spatial probability maps | `(B, 4, 4096)` |
| ViT feature | Frozen ViT output | `(B, 768)` |
| `e_d` | Compact dose/noise description | `(B, 1024)` |


## CT input: `CTAnatomyDataset`

### Folder layouts

The loader accepts both a patient-first hierarchy, where anatomy contains patient folders and each patient contains dose folders, and a split-first hierarchy, where a split contains anatomy and dose folders.

It recognizes `5%` through `100%`, in five-percent increments, and `HDCT_npy` for `1.00` dose. Only the anatomy names `abdomen` and `lungs` are class labels in this script.

### One data item

For each file, the loader reads the NumPy array, selects its middle plane when it is three-dimensional, applies the soft-tissue CT window, normalizes and clips it to `[0,1]`, makes it one-channel, and bilinearly resizes it to 512×512. The window range is −160 HU to 240 HU:

For a child, this chooses one consistent box of useful grey crayons for every picture.

### Balancing and validation selection

The constructor scans each anatomy, shuffles it deterministically with seed 42, and normally caps both lists at the size of the smaller anatomy class. It then reserves the final 10% of each anatomy’s scanned list for validation.

This happens even when there are folders named `train` and `val`. The implemented split is sample/slice-level, not patient-level; slices from the same patient can therefore appear in both training and validation unless data handling is changed.

## Anatomy branch: frozen MedSAM and `e_a`

### `FrozenMedSAMEncoder`

The class creates `sam_model_registry["vit_b"]`, loads the MedSAM checkpoint, keeps `sam.image_encoder`, calls `.eval()`, and sets every parameter to `requires_grad=False`. Its `forward()` also has `@torch.no_grad()`, so no gradient is retained through the large MedSAM encoder.

The encoder preprocessing repeats the one CT channel to three channels, resizes to 1024×1024, applies MedSAM mean/std normalization, and produces a `(B,256,64,64)` feature map. The map says many local things about anatomy but is not yet a single anatomy card.

### `MultiHeadSpatialPool`

The pool has a one-by-one convolution that produces four spatial score maps, followed by a linear projection from four pooled 256-value descriptions to the final 256-value anatomy embedding and LayerNorm. Its forward pass softmax-normalizes each score map over all 4096 locations, uses it to calculate a weighted average of the MedSAM feature grid, concatenates the four averages, and projects them. Each head is a soft spotlight: its weights add to one across the image. It makes a weighted average instead of cutting out a hard image region.

## Dose branch: frozen ViT and `e_d`

`FrozenViTWithTrainableHeads` builds timm `vit_base_patch16_224` with no final class head. It first searches the Hugging Face cache for `model.safetensors`; if unavailable, it asks timm for pretrained weights. The ViT backbone remains frozen and returns 768 values.

Only the two-layer `head1` learns; it maps the frozen 768-value feature to 1024 values through a GELU hidden transformation. The training/validation loop applies `F.normalize(e_d, dim=-1)`, forcing the output length to one so its direction holds the learned dose/noise information.

While `.set_train()` is active, samples with dose label `>=0.98` get small Gaussian noise before the ViT path. This “epsilon bridge” is intended to make clean HDCT examples act like the smooth end of the noisy-dose spectrum.

## Heads after the embeddings

| Module | Architecture | Question it asks |
| --- | --- | --- |
| `aux_classifier` | `256 → 128 → ReLU → Dropout → 2` | Can `e_a` identify lungs or abdomen? |
| `dose_regressor` | `1024 → 256 → ReLU → Dropout → 1 → Sigmoid` | Can `e_d` predict the normalized dose? |
| `ea_dose_probe` | `256 → 128 → ReLU → Dropout → 1 → Sigmoid` | Does anatomy embedding accidentally reveal dose? |

The probe uses `GradientReversal(e_a)`. In the forward pass it is invisible: it returns exactly `e_a`. In backward pass it negates the incoming gradient. Thus the probe learns to predict dose while the anatomy branch receives the opposite signal and learns to hide dose information.

## Four active losses

| Loss | Calculation | Lesson |
| --- | --- | --- |
| `L_auxiliary` | Cross entropy of anatomy logits | `e_a` should represent anatomy. |
| `L_dose` | Smooth L1/Huber (`beta=0.05`) of dose regression | `e_d` should represent dose continuously. |
| `L_confusion` | MSE of adversarial dose probe | `e_a` should not carry dose. |
| `L_diversity` | Penalizes pairwise attention-head cosine similarity above `0.1` | Different heads should examine different places. |

`AnatomyContrastiveLoss` remains defined but `train_epoch()` does not call it. The comments identify three removed terms: supervised contrastive loss, pairwise dose consistency, and an explicit `e_d` norm penalty. The final code uses direct Huber regression and hard `F.normalize` instead.

## What is frozen and what learns

| Frozen | Trainable |
| --- | --- |
| MedSAM ViT-B image encoder (~91M parameters) | Four-head attention pool (~264K) |
| timm ViT-B/16 backbone (~86M parameters) | Anatomy classifier (~33K) |
|  | Dose regressor (~263K) |
|  | ViT `head1` (~1.6M) |
|  | Adversarial dose probe (~33K) |

Freezing lets the large readers retain existing visual knowledge. The smaller trainable modules learn this project’s CT-specific vocabulary.

## Trainer construction and one full batch

`MedSAMPretrainer.__init__()` selects CUDA if available, sets two-batch gradient accumulation, builds every module/loss above, optionally loads the optional initialization checkpoint, and builds Adam with two groups:

- attention pool, classifier, dose regressor, and probe at `lr`;
- ViT `head1` at `lr × 0.1`.

It uses a warm-up cosine schedule: the first 5% of optimizer steps ramps the learning rate up; the remaining steps decay it toward `1e-6`.

For every training mini-batch, the trainer moves tensors to the selected device, extracts frozen MedSAM features, pools them to `e_a`, runs frozen ViT plus trainable head to obtain normalized `e_d`, evaluates all four losses, and backpropagates one half of the loss. Every second batch it unscales gradients, clips their joint norm, performs Adam and scheduler updates, and clears gradients. CUDA uses automatic mixed precision. Validation switches heads to evaluation mode and reports anatomy loss/accuracy, dose loss/MAE, and attention-head similarity. Its validation total contains only auxiliary and dose loss.

## Checkpoints and downstream contract

Best checkpoints are saved whenever validation loss improves; periodic ones are saved every ten epochs. A file such as `pretrain_best_ep009.pth` records the epoch and validation loss; state dictionaries for the attention pool, ViT head, classifier, regressor, probe, and GRL; and optimizer, scheduler, and scaler state. Phase 2 loads only `attn_pool` and `medclip_head1`. Those two state dictionaries recreate the `e_a` and `e_d` card makers. The classifiers/probe are only Phase-1 teaching scaffolding.

`src/da_pretrained.py` imports matching class definitions from `pretrain.py`, not `pretrain_less.py`. The connection works only while `attn_pool` and `medclip_head1` have compatible names and layer shapes.

## Important implementation observations

These describe the code as it currently runs.

- The dataset returns `[0,1]` images; `train_epoch()` multiplies them by 255. `FrozenMedSAMEncoder.preprocess()` multiplies its received input by 255 again, while the ViT preprocessor subtracts ImageNet means without first dividing the received values by 255. This differs from the downstream conditioner’s scale handling. Inspect real tensor ranges deliberately before reproducing or extending Phase 1.
- The Phase-1 validation split is slice-level rather than patient-level.
- Phase-1 `.pth` files and Phase-2 trajectory `.pt` files are different checkpoint formats and cannot be substituted for one another.

## Architecture summary

`pretrain_less.py` freezes two large image readers, trains small modules to make anatomy and dose/noise embeddings, and saves the attention-pool and ViT-head weights that Phase 2 uses as its MedSEM conditioner.

## Mathematical definition of Phase 1

### Four-head spatial pooling

Let MedSAM output `F ∈ ℝ^(B×C×H×W)` with `C=256`, `H=W=64`. For head `h`, the 1×1 convolution makes a scalar logit `z_(b,h,p)` at every flattened spatial position `p ∈ {1,…,HW}`.

The attention weight at one position is the exponential of that positions score divided by the sum of exponentials over every spatial position in the same head. Therefore each attention map sums to one and its pooled vector is the weighted spatial average of the 256-channel MedSAM features. `LayerNorm(y)` normalizes each sample vector with its own mean and variance before learned affine scale/shift.

### Embedding normalization and regression

If the raw 1024-value head output is h, the embedding is h divided by the larger of its Euclidean norm and a small epsilon. The dose vector is therefore normalized to unit Euclidean length. The sigmoid dose regressor gives `p_d = 1 / (1 + exp(-r))`, so it is constrained to `[0,1]`. For residual r_d = p_d minus d, the Huber term equals r_d squared divided by two beta when the absolute residual is below beta; otherwise it equals absolute residual minus beta divided by two. Here beta is 0.05. Near the correct dose it is quadratic and smooth; for large mistakes it becomes linear, so one bad sample cannot create an unbounded squared penalty.

### Classification and adversarial gradients

For anatomy logits l and true class y, cross entropy is the negative logarithm of exp(l_y) divided by the sum of exp(l_j) over both classes. The dose probe uses `L_confuse = mean((p_a-d)²)`. Gradient reversal has identity forward value `GRL(x)=x`, but backward Jacobian `∂GRL/∂x = -λI`; here `λ=1`. Thus ordinary minimization makes the probe better at dose prediction while making the upstream anatomy representation worse at revealing dose.

### Attention diversity formula

First normalize each head's vector: `â_(b,h)=a_(b,h)/max(||a_(b,h)||₂,ε)`. Pairwise head similarity is `s_(b,i,j)=â_(b,i)·â_(b,j)`. For every unequal head pair, the code calculates absolute cosine similarity, subtracts 0.1, clips negative values to zero, and averages the remainder. This is the diversity hinge penalty. Head pairs with absolute cosine similarity at or below 0.1 receive no diversity gradient. The absolute value also penalizes a perfectly opposite attention vector, although softmax attention vectors are non-negative.

### Optimizer and learning-rate schedule

For requested batch size `b`, `accum_steps=2` means one normal optimizer update represents `2b` examples. Each mini-batch contributes `L_total/2`; after the two backward passes, global norm clipping rescales a gradient vector only when its Euclidean norm exceeds one. Let `S` be planned optimizer steps, `w=floor(0.05S)` warm-up steps, `η0` the group base rate, and `ηmin=10⁻⁶`. For step s, warm-up uses eta equal to eta-zero times s divided by warm-up steps. After warm-up, eta equals eta-min plus one half of eta-zero minus eta-min times one plus cosine of pi times the normalized post-warm-up progress. `WarmupCosineScheduler.step()` first increases the rate linearly and then follows that cosine curve down to the minimum. The new pool/classifier/regressor/probe group uses `η0`; ViT `head1` begins with `0.1η0`. The scheduler counts optimizer updates, not individual mini-batches.

## Exact tensor-value and preprocessing path

It is important to separate the *dataset* image scale from the values received by each encoder. `CTAnatomyDataset.__getitem__()` produces `x_dataset∈[0,1]` of shape `(1,512,512)`. In the training and validation loops, the current code executes `images = batch["image"] * 255.0`, so `images∈[0,255]` before the two encoder calls.

For the MedSAM route, the current implementation repeats the channel, resizes to 1024×1024, multiplies its received pixels by 255, then subtracts MedSAM pixel-scale means and divides by MedSAM standard deviations. For the ViT route, it optionally adds the HDCT perturbation, repeats the channel, resizes to 224×224, and subtracts ImageNet means before dividing by ImageNet standard deviations.

Those are literal code paths, not an assertion that their numeric units are the intended ones. Because the caller already multiplies by 255, the MedSAM branch multiplies again and the ViT branch does not divide by 255. The Phase-2 conditioner uses a different scale sequence. This must be verified experimentally if reproducibility or checkpoint compatibility matters.

## Initialization, loading, multi-GPU, and save logic

The attention convolution and pool projection use Xavier-uniform weights and zero biases. `head1` linear layers use truncated normal weights with standard deviation 0.02 and zero biases. The classifier, regressor, and probe rely on PyTorch's default layer initialization. Dropout is active only in their `.train()` mode.

When more than one CUDA device exists, the code wraps the MedSAM encoder, ViT, pool, heads, and GRL in `DataParallel`. It uses a helper that returns `module.module` when necessary before collecting trainable parameters or serializing state. Frozen encoder parameters are absent from optimizer groups because their `requires_grad` flags are false.

`_load_init_ckpt()` first verifies the input path and attempts to load every available Phase-1 component with non-strict state loading. Its code then performs a second explicit loading attempt for `attn_pool` and `medclip_head1`. Missing keys are reported; the procedure is initialization only and does not restore optimizer/scheduler/scaler state for a true exact resume.

Each epoch validates after training. `run()` chooses the “best” checkpoint using validation `L_auxiliary+L_dose`; it saves periodic files at epochs divisible by ten. Validation reports `100·correct/N`, dose MAE `mean(|p_d-d|)`, and mean off-diagonal attention-head similarity, but only its first two losses control best-checkpoint selection.

## What the sanity check proves—and does not prove

`sanity_check()` builds fake MedSAM features, fake dose embeddings, and balanced anatomy/dose labels. It checks output shapes, computes every active loss, calls `total.backward()`, and verifies all 21 recognized dose-map keys. It proves that the small modules and loss graph are shape-compatible. It does not load MedSAM/timm, read real CT files, validate input scaling, or prove that a trained checkpoint is scientifically useful.


## Formula reference for the Phase 1 architecture

The anatomy branch starts with MedSAM features F indexed by image b, channel c, and spatial position p. Each attention head h creates one score z at every position. Its normalized attention is a(b,h,p) = exp(z(b,h,p)) divided by the sum of exp(z(b,h,q)) over every spatial position q. The pooled feature for that head and channel is u(b,h,c) = sum over p of a(b,h,p) times F(b,c,p). Four pooled vectors of 256 values are concatenated, linearly projected, and LayerNorm-normalized to form e_a.

The dose branch starts with raw head vector h. Its stored dose card is e_d = h divided by max(norm-two of h, epsilon). The scalar dose head first applies a sigmoid, p_d = one divided by one plus exp of minus r. With residual r_d = p_d minus true dose, Smooth-L1 uses r_d squared divided by two beta when absolute r_d is below beta, and absolute r_d minus beta divided by two otherwise. Here beta equals 0.05.

For true anatomy class y and two classifier logits l, the anatomy loss is minus log of exp(l_y) divided by the sum over both classes of exp(l_j). The adversarial probe loss is mean of p_a minus true dose squared. Gradient reversal is identity in the forward direction and multiplies its upstream gradient by minus one, so minimizing the same probe loss trains the probe to reveal dose while training the anatomy representation to remove dose evidence.

For each unequal pair of normalized attention heads i and j, diversity takes max of absolute cosine similarity minus 0.1 and zero. The diversity loss is the mean of those values. Therefore already-distinct heads receive zero penalty, while similar heads receive a gradient that encourages different spatial focus.

The complete Phase 1 objective is L-total = L-auxiliary plus L-dose plus 0.05 times L-confusion plus 0.10 times L-diversity. With two-batch accumulation, each backward pass receives half L-total. If global gradient norm exceeds one, clipping multiplies the entire trainable gradient vector by one divided by its norm.

For scheduler step s, total planned optimizer steps S, warm-up w equal to floor of 0.05 times S, base learning rate eta-zero, and minimum rate eta-min, warm-up uses eta-zero times s divided by max of one and w. The decay phase uses eta-min plus one half of eta-zero minus eta-min times one plus cosine of pi times s minus w divided by max of one and S minus w. The ViT head uses one tenth of the base rate used by the other trainable Phase 1 modules.
