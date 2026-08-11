# Phase 2 — Dose-Flow Trajectory Architecture

### `medsem-dose-trajectory.py` → `DoseFlowPipeline`

Complete architectural description of the dose-trajectory model: the problem
formulation, the flow-matching objective, the conditioning mechanism, the network, the
dose-manifold memory, the inference procedure, and the reasoning behind the loss terms
that are configured to weight 0.

This document describes *what is happening and why*, at the level required for a Methods
section. Line references are given only so claims can be checked.

---

## 1. Problem Formulation: Dose as the Flow Variable

### 1.1 The reframing

Conventional low-dose CT denoising learns a fixed map `f: x_low → x_full`. This has two
structural limitations: it produces one output for one input (the dose level is baked into
the weights), and it treats dose as a nuisance variable to be removed rather than a
physical parameter of the acquisition.

This work reframes reconstruction as **transport along a continuous dose axis**. A CT
slice of a fixed patient at a fixed anatomical position is not one image — it is a
**one-parameter family** `x(d)`, indexed by radiation dose `d ∈ (0, 1]`, where `d = 1.0`
is the full-dose acquisition. The dataset provides samples of this family at 20 discrete
levels (5 %, 10 %, …, 100 %), all **pixel-aligned** because the low-dose levels are
simulated from the same full-dose projection data.

If `x(d)` is a smooth curve in image space, then it has a derivative, and that derivative
is a well-defined learnable object:

```
v(x, d) = dx/dd
```

**The model learns this velocity field.** Reconstruction becomes integration of an ODE
along the dose axis from a source dose to a target dose.

### 1.2 Why this formulation is the right one

**It makes the model dose-continuous.** A conventional model trained on 25 % → 100 % has
learned one transformation. A velocity field can be integrated from *any* `d_src` to *any*
`d_tgt`, including intermediate doses never present in training, because the field is
defined pointwise in `(x, d)` rather than as an endpoint-to-endpoint map.

**It provides dense supervision.** For a single (source, target) pair, a direct predictor
receives one training signal: the endpoint. The flow formulation samples a *random point*
on the interior of the interval every step, so a single image pair yields an unbounded
family of distinct training examples over the course of training.

**It matches the physics.** Photon count scales with dose, so noise magnitude varies
smoothly and monotonically with `d`. There is no phase transition along the axis — the
family really is smooth, so a velocity field is an appropriate model class rather than a
convenient fiction.

**It exposes the trajectory.** Because integration is explicit and stepwise, the
intermediate states are actual images that can be inspected. The model produces a
*reconstruction path*, not just an endpoint — clinically meaningful, since it shows what
the same anatomy looks like at every dose level.

### 1.3 Relation to rectified flow

This is **rectified flow / flow matching with a physical time variable**. In standard
rectified flow, `t ∈ [0,1]` interpolates between a noise distribution and a data
distribution, and `t` is an arbitrary construct. Here `t` is replaced by **dose**, which
is (a) physically meaningful, (b) measurable, (c) already the label on the data, and
(d) the quantity the clinician actually cares about. The endpoints are not
noise-and-data but two *real acquisitions of the same patient*, so the transport problem
is anchored at both ends by ground truth rather than by a prior.

---

## 2. System Overview

Three components, assembled in [medsem-dose-trajectory.py:91](medsem-dose-trajectory.py#L91):

```
                      ┌───────────────────────────────────────┐
   CT slice   ───────▶│  MedSEM Conditioner  (100% FROZEN)    │
                      │  MedSAM ViT-B  → pool   → e_a (256)   │
                      │  ViT-B/16      → head1  → e_d (1024)  │
                      └────────────┬──────────────────────────┘
                                   │ e_a, e_d
                                   ▼
   source image ───▶  ┌─────────────────────────────────────┐
   d_src, d_tgt ───▶  │  DoseConditionedUNet   (TRAINED)    │ ──▶  v = dx/dd
   e_a, e_d_src,      │  CNN + Mamba (SS2D) + FiLM + skips  │
   e_d_tgt      ───▶  └─────────────────────────────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────────────────┐
                      │  OnlineDoseManifoldBank (BUFFERS)   │
                      │  EMA centroids (anatomy × dose)     │
                      │  supplies e_d at unseen doses       │
                      └─────────────────────────────────────┘
```

Only the U-Net is trained (`requires_grad` filter at
[dose_trajectory_trainer.py:56](src/dose_trajectory_trainer.py#L56)). The conditioner is
frozen Phase-1 output; the manifold bank holds non-gradient buffers updated by EMA.

---

## 3. The Conditioning Mechanism

### 3.1 What the conditioner provides

`DAPretrainedConditioner` ([da_pretrained.py:88](src/da_pretrained.py#L88)) loads the
Phase 1 checkpoint and exposes a single operation: image → `(e_a, e_d)`.

- **`e_a ∈ ℝ²⁵⁶`** — anatomy. MedSAM ViT-B encoder → `(B,256,64,64)` → the Phase 1
  4-head attention pool → 256-d. Trained in Phase 1 to be anatomy-discriminative and, via
  the adversarial GRL term, dose-invariant.
- **`e_d ∈ ℝ¹⁰²⁴`** — dose. ViT-B/16 → `head1` → 1024-d. Trained in Phase 1 to be
  dose-ordinal, with the ε-noise bridge closing the simulated/real gap at 100 %.

Everything is frozen: MedSAM, the ViT, the pool, and `head1`. Phase 2 changes nothing
about the representation.

### 3.2 Why the conditioner is frozen

**Semantic stability.** The dose axis must mean the same thing at step 1 and step 200 000.
If `e_d` drifted during training, the model would be chasing a moving coordinate system,
and the manifold bank's EMA centroids — accumulated over the whole run — would be
averaging embeddings from incompatible representations.

**Separation of concerns.** Phase 1 answers "what is dose, what is anatomy". Phase 2
answers "how does an image move when dose changes". Freezing keeps the ablation clean:
a Phase 2 result is attributable to the transport model, not to representation drift.

**Prevents representational collapse.** If the encoders were trainable, the auxiliary
embedding losses (§6) could be trivially minimised by making all embeddings identical —
the encoder would learn to satisfy the loss instead of describing the image.

### 3.3 The dual encoding path

The conditioner has two forward modes, and the distinction is load-bearing:

- **`forward()`** — wrapped in `torch.no_grad()`. Used for *dataset* images. Nothing
  upstream needs gradients.
- **`forward_with_input_grad()`** — no `no_grad` wrapper
  ([da_pretrained.py:166](src/da_pretrained.py#L166)). Parameters stay frozen, but the
  computation graph is retained **with respect to the input pixels**. Used for
  *generated* images, so a loss computed in embedding space can backpropagate through the
  frozen encoders into the U-Net that produced the image.

This is what makes perceptual/semantic losses possible at all: the frozen encoder acts as
a differentiable critic. It is also expensive — it forces a full MedSAM ViT forward and
backward at 1024×1024 per invocation — which is directly relevant to §6.

---

## 4. The Velocity Network: `DoseConditionedUNet`

[dose_trajectory_backbone.py:35](src/dose_trajectory_backbone.py#L35). A U-Net whose
every block is conditioned, and whose output is a velocity field, not an image.

### 4.1 Conditioning vector construction

All conditioning is fused into one vector of width `cond_dim = 4 × dim = 128`
([dose_trajectory_backbone.py:136](src/dose_trajectory_backbone.py#L136)):

```
dose_features = [ d_src , d_tgt , d_tgt − d_src ]          (3 scalars)

cond = MLP_dose(dose_features)      ← where we are, where we're going, how far
     + Linear_ea(e_a)               ← which anatomy
     + Linear_ed_src(e_d_src)       ← current dose-state representation
     + Linear_ed_tgt(e_d_tgt)       ← target dose-state representation
```

Two design points matter:

**The explicit Δ = d_tgt − d_src channel.** The velocity's magnitude depends
approximately on interval length, and the direction of travel is the sign of Δ. Providing
Δ directly rather than requiring the network to compute a difference of two MLP-encoded
scalars removes an unnecessary learning burden from a quantity the model needs at every
step.

**Additive rather than concatenative fusion.** Each source is projected to `cond_dim` and
summed. This keeps the conditioning width constant regardless of how many sources are
present, and — critically — lets each projection learn an independent scale. A source
that is uninformative for a given sample can be down-weighted by its own projection
without disturbing the others.

### 4.2 Block structure

`dim = 32`, `dim_mults = (1,2,4,8)` → channel widths 32 → 64 → 128 → 256 across four
resolution levels; at 512×512 input the spatial resolutions are 512 → 256 → 128 → 64.

Each level runs **two conditioned blocks in sequence**:

**(a) `FiLMResnetBlock`** ([dose_trajectory_backbone.py:17](src/dose_trajectory_backbone.py#L17)) —
local, convolutional, dose-modulated:

```
h = GroupNorm( WeightStandardizedConv2d(x) )
(scale, shift) = Linear(SiLU(cond))                  ← per-channel, from cond
h = h · (1 + scale) + shift                          ← FiLM modulation
out = SiLU(h) + residual_conv(x)
```

FiLM is the correct conditioning mechanism here because dose acts **multiplicatively on
feature statistics**. Noise level scales feature magnitude; a per-channel affine
modulation is exactly the transformation needed, and it is applied *after* normalisation
so the network can undo the normalisation's dose-blindness. Weight-standardised
convolution is used because it is markedly more stable with GroupNorm at small batch
sizes, and the effective batch here is small (16 slices at 512×512).

**(b) `MambaBlock`** ([da_backbone.py:149](src/da_backbone.py#L149)) — global, sequential,
adaptively gated. Two sub-layers, each preceded by adaLN modulation derived from `cond`:

```
(shift₁,scale₁,gate₁, shift₂,scale₂,gate₂) = Linear(SiLU(cond))      ← 6 × hidden

x = x + gate₁ · SS2D  ( modulate(LayerNorm(x), shift₁, scale₁) )
x = x + gate₂ · Attn  ( modulate(LayerNorm(x), shift₂, scale₂) )
```

- **SS2D** ([emamba2.py:412](src/emamba2.py#L412)) is a 2-D selective state-space scan —
  the image is traversed as sequences along multiple directions and mixed by a
  state-space recurrence whose parameters are input-dependent (selective). It provides
  **global receptive field at linear cost in the number of pixels**, versus quadratic for
  self-attention. At 512×512 = 262 144 tokens, full self-attention is not tractable; this
  is the reason a state-space model is used rather than a transformer.
- **`TransposedAttention`** ([da_backbone.py:69](src/da_backbone.py#L69)) applies attention
  across the **channel** dimension rather than the spatial one — cost scales with C² not
  (HW)², again keeping high-resolution processing affordable. `d_state` grows with depth
  (16 → 32 → 64 → 128) because deeper, coarser levels carry more semantic content per
  token and warrant more state.
- **Zero-initialised gates.** `ada_ln_modulation`'s final layer is initialised to zero
  ([da_backbone.py:169](src/da_backbone.py#L169)), so `gate = 0` at step 0 and every Mamba
  block starts as an exact identity. Training begins as a plain conditioned CNN and the
  global-mixing pathway is opened only as it earns gradient. This is the DiT
  initialisation strategy and it substantially stabilises early training.

**Why both local and global blocks.** Noise removal is local — it depends on a pixel's
neighbourhood. But *how much* to remove, and whether a given texture is noise or anatomy,
depends on global context: the organ, the slice's overall noise level, the anatomical
region. FiLM-ResNet handles the former, SS2D the latter.

### 4.3 Skip connections and the residual path

Standard U-Net skips carry each encoder level's output to the matching decoder level. In
addition, the output of `init_conv` is preserved and concatenated before the final block
([dose_trajectory_backbone.py:170](src/dose_trajectory_backbone.py#L170), [:203](src/dose_trajectory_backbone.py#L203)).
Because source and target are pixel-aligned, the velocity field is spatially sparse — it
is near-zero in uniform regions and concentrated at edges and noise. Preserving the
highest-resolution features to the very last block is what allows fine structure to be
modified without being reconstructed from scratch.

### 4.4 Velocity output, not image output

`predict_residual=False` is passed at construction
([medsem-dose-trajectory.py:101](medsem-dose-trajectory.py#L101)), so the final 1×1
convolution's output is returned directly as **v = dx/dd**. The image is then formed by
the caller through an explicit Euler step:

```
x_next = x_current + v · (d_next − d_current)
```

This is a deliberate structural choice. `x + Δ·v` makes the step size an *explicit,
external* quantity: the same predicted field can be integrated in one large step or many
small ones, and the network is never asked to internalise how far it is stepping. It also
guarantees exact identity behaviour as Δ → 0, and makes the model's output an
interpretable physical object (a rate of change per unit dose) rather than an opaque
image delta.

### 4.5 Activation checkpointing

Every block is wrapped in `torch.utils.checkpoint`
([dose_trajectory_backbone.py:131](src/dose_trajectory_backbone.py#L131)), trading a
recomputed forward pass for not storing intermediate activations. At 512×512 with the
multi-pass training scheme of §5.3 (five U-Net evaluations per step), activation memory
is the binding constraint, and checkpointing is what makes the configuration fit at all.

---

## 5. The Training Objective

### 5.1 Data: aligned dose triplets

Each dataset item ([dose_trajectory_dataset.py:276](data/dose_trajectory_dataset.py#L276))
returns a **pixel-aligned triplet** of the same patient/slice at three dose levels:

```
source  at d_src            (randomly chosen, must have a higher level available)
target  at d_tgt  > d_src   (randomly chosen from levels above source)
mid     at d_mid  ∈ (d_src, d_tgt)     when such a level exists  → has_mid = True
```

The alignment is what makes everything work: `x(d_src)` and `x(d_tgt)` are the *same
photons* at different simulated exposure, so their difference is purely the dose effect,
with no registration error, no anatomical change, no patient motion.

Dose pairs are **resampled every epoch**, so a single slice group generates many different
transport problems over training. CT windowing is level = −500, width = 3000 (a wide
window covering lung through soft tissue). Train-time augmentation is random flip and
90° rotation, applied with a **shared seed across the three images**
([dose_trajectory_dataset.py:145](data/dose_trajectory_dataset.py#L145)) — otherwise
augmentation would destroy the very alignment the method depends on.

### 5.2 Continuous flow supervision — the core mechanism

[dose_flow_pipeline.py:261](src/dose_flow_pipeline.py#L261). This is the heart of the
method. For each training pair:

```
1.  α ~ Uniform(0,1)                                  ← random interior point
2.  d_α    = d_src + α·(d_tgt − d_src)                ← a continuous dose
3.  x_α    = x_src + α·(x_tgt − x_src)                ← the aligned image at d_α
4.  e_d,α  = e_d,src + α·(e_d,tgt − e_d,src)          ← the dose embedding at d_α
5.  v̂      = UNet(x_α, d_α, d_tgt, e_a, e_d,α, e_d,tgt)
6.  v*     = (x_tgt − x_src) / (d_tgt − d_src)        ← constant-velocity target
7.  L_velocity = mean( (v̂ − v*)² )
```

**Why the linear interpolant.** Rectified flow's central result is that supervising a
network to predict the *constant* velocity of the straight line between two coupled
samples yields, at convergence, a field whose integral curves transport one endpoint to
the other — and that straight paths are the ones cheapest to integrate, requiring few
steps at inference. Here the coupling is not arbitrary: `x_src` and `x_tgt` are physically
paired observations of the same object, so the straight line between them is a genuinely
meaningful path, not a convenient construction.

**Why the interior sampling matters.** The network is evaluated at `(x_α, d_α)` — a state
on the interior — but supervised toward the velocity of the *whole* interval. This teaches
consistency: from anywhere on the path, the correct move is the one that reaches the
endpoint. Every training step samples a different α, so one image pair supervises the
field densely along the entire segment rather than at one point.

**Why `e_d` is interpolated too.** The dose embedding must be consistent with the
interpolated dose. Feeding `e_d,src` alongside `d_α` would present the network with a
contradiction — "you are at dose 0.4, and here is the embedding of dose 0.2". Linear
interpolation in `e_d` is the training-time analogue of the manifold bank's inference-time
interpolation (§7), keeping the two regimes consistent.

### 5.3 Midpoint decomposition and self-consistency

When a mid-dose level exists (`has_mid`), the step performs additional work
([dose_flow_pipeline.py:350](src/dose_flow_pipeline.py#L350)):

**Local velocity supervision.** Instead of supervising only the full interval, the model is
supervised on the two sub-intervals and the losses averaged:

```
v_1 : flow supervision on  src → mid
v_2 : flow supervision on  mid → tgt
L_velocity = ½(v_1 + v_2)          for samples that have a midpoint
```

This is a **bias-variance choice about the transport path**. The full-interval target
assumes constant velocity across the whole span. Over a wide interval — say 5 % → 100 % —
that is a poor assumption: the image changes far faster per unit dose at the low end than
at the high end. Decomposing into sub-intervals gives a piecewise-constant target that
tracks the true curvature much more closely. Where no midpoint exists, the direct
full-interval supervision is used, selected per-sample via `torch.where`
([dose_flow_pipeline.py:399](src/dose_flow_pipeline.py#L399)).

**Self-consistency.** Two routes from source to target are computed with Euler steps and
compared:

```
direct   :  x_src ──────────────────▶ x̂_tgt
two-step :  x_src ─────▶ x̂_mid ─────▶ x̂'_tgt

L_consistency = mean | x̂'_tgt − x̂_direct |
```

This is a **path-independence constraint**. A true velocity field is a property of the
state, so integrating it in one step or two must land in the same place. This is a
*self-supervised* constraint — it needs no ground truth, only internal coherence — and it
is exactly the property that inference depends on, because inference integrates through
every intermediate dose level in the schedule (§7). Without it, multi-step integration
accumulates drift that single-step training never penalises.

Note the cost: a `has_mid` step runs the U-Net **five times** (two flow supervisions, plus
direct, mid, and two-step Euler evaluations). This is why activation checkpointing is
mandatory and why batch size is small.

### 5.4 Pixel-space reconstruction losses

Computed on the flow prediction `pred_end = x_α + v̂ · (d_tgt − d_α)`:

- **`L1` (w = 1.0)** — `|prediction − target|`. L1 rather than L2 because L2's mean-seeking
  behaviour under residual uncertainty produces over-smoothed output, and in CT the loss of
  fine texture is precisely the failure mode that makes a reconstruction clinically useless.
- **`SSIM` (w = 1.0)** — `1 − SSIM(pred, target)`. Structural similarity compares local
  luminance, contrast, and correlation, and so penalises *structural* distortion that L1
  is blind to. A uniformly slightly-wrong image and a locally-smeared image can have
  identical L1; only SSIM separates them. Forced to fp32
  ([dose_flow_pipeline.py:13](src/dose_flow_pipeline.py#L13)) because the 1e-12 denominator
  guard underflows in fp16 under AMP and yields NaN.

L1 and SSIM are complementary — pointwise accuracy and perceptual structure — which is why
both are kept at full weight.

---

## 6. Losses Configured to Zero — and Why

Five of the nine terms in `DoseFlowLossWeights` default to **0.0**
([dose_flow_pipeline.py:32](src/dose_flow_pipeline.py#L32),
[medsem-dose-trajectory.py:75](medsem-dose-trajectory.py#L75)):

```
velocity      = 1.0     ACTIVE   ← the core flow-matching objective
l1            = 1.0     ACTIVE   ← pixel fidelity
ssim          = 1.0     ACTIVE   ← structural fidelity
consistency   = 0.3     ACTIVE   ← path independence (self-supervised)
dose          = 0.0     OFF
anatomy       = 0.0     OFF
manifold      = 0.0     OFF
order         = 0.0     OFF
smooth        = 0.0     OFF
```

They remain implemented and exposed as CLI flags, so they are switchable for ablation
without a code change. All five are **embedding-space** losses; the four active ones are
**pixel-space and velocity-space**. That is the organising distinction.

### 6.1 The single decisive mechanism: the gating flag

```python
needs_prediction_embedding = any(w > 0 for w in (dose, anatomy, manifold, order))
if needs_prediction_embedding:
    prediction_condition = self._encode_with_input_grad(prediction.clamp(0,1))
else:
    prediction_condition = target_condition
```
([dose_flow_pipeline.py:422](src/dose_flow_pipeline.py#L422))

With all four at zero, the branch is never taken, and **the generated image is never
pushed through the frozen encoders**. This removes, per training step, a full MedSAM
ViT-B forward *and backward* at 1024×1024 plus a ViT-B/16 pass — on a step that already
runs the U-Net five times. This is not a marginal saving; it is the difference between a
tractable configuration and an intractable one at 512×512.

The `else` branch assigning `target_condition` deserves a note: it is a **placeholder to
keep the tensor shapes valid** so the loss expressions below it still evaluate. The
resulting values are meaningless — `dose` becomes `1 − cos(e_d,tgt, e_d,tgt) = 0` by
construction — but they are multiplied by zero, so nothing enters the gradient. Anyone
reading the logs should know these entries are inert, not informative.

### 6.2 `dose = 0` — cosine alignment of the prediction's dose embedding

`1 − cos(e_d(prediction), e_d(target))`. Intent: the generated image should *read* as
having the target dose when re-encoded.

**Why off:**
- **Redundant with the pixel losses.** If L1 + SSIM + velocity drive the prediction to the
  target image, its embedding follows automatically — `e_d` is a deterministic function of
  the image. The term supervises a *consequence* of what is already being supervised.
- **Weaker than what it duplicates.** Embedding-space supervision is a 1024-d projection of
  a 262 144-pixel image. Many wrong images share a dose embedding with the right one; the
  term cannot distinguish them, while L1 can.
- **It is an adversarial-attack channel.** The encoder is frozen and differentiable, so
  gradient descent on its output is free to find image perturbations that satisfy the
  encoder while degrading the image — the loss falls and visual quality falls with it. This
  risk is intrinsic to using a frozen network as a critic and is the strongest argument
  for keeping the term off in the default configuration.

### 6.3 `anatomy = 0` — cosine alignment of the prediction's anatomy embedding

`1 − cos(e_a(prediction), e_a(source))`. Intent: dose transport must not alter anatomy.

**Why off:**
- **Alignment already guarantees it.** Source and target are the same slice; the target
  image *is* the anatomy-preservation ground truth, and L1 against it enforces
  preservation far more strictly (per-pixel) than a 256-d cosine can.
- **`e_a` is trained to be dose-invariant.** Phase 1's `L_confusion` explicitly removed
  dose information from `e_a`. A dose-invariant quantity is nearly constant along the very
  axis the model moves on, so the term's gradient is small and largely uninformative for
  the task at hand — by design of the representation it reads.
- **Same attack-channel concern as §6.2.**

### 6.4 `manifold = 0` — attraction to learned dose-manifold centroids

Minimum Euclidean distance from `e_d(prediction)` to the nearest EMA centroid for that
anatomy ([dose_flow_pipeline.py:84](src/dose_flow_pipeline.py#L84)). Intent: keep
predictions on the observed dose manifold.

**Why off:**
- **The target is a moving, self-referential object.** Centroids are EMA-updated from the
  same training stream. Optimising toward a statistic of your own outputs is a feedback
  loop with no external anchor; if the centroids drift, the loss follows them, and mode
  collapse toward a centroid is a valid minimum.
- **It is cold and unreliable early.** Centroids start at zero and are only populated as
  doses are encountered. During the initial phase the term is either exactly zero (guarded
  at [dose_flow_pipeline.py:85](src/dose_flow_pipeline.py#L85)) or computed against
  near-empty statistics — a non-stationary loss surface in exactly the period when
  training is most fragile.
- **It is a Python loop over the batch** with `.item()` synchronisations
  ([dose_flow_pipeline.py:90](src/dose_flow_pipeline.py#L90)) — a host-device stall on
  every sample.
- **The bank is still fully used at inference.** Turning off the *loss* does not turn off
  the *bank*; the centroids are still accumulated (`update()` runs unconditionally) and
  are essential to §7. Only the gradient pathway is disabled.

### 6.5 `order = 0` — directional agreement of the embedding displacement

`−cos( e_d(pred) − e_d(src) , e_d(tgt) − e_d(src) )`. Intent: the prediction should move
in the *right direction* along the dose manifold, not just land near the target.

**Why off:**
- **Direction without magnitude is a weak constraint.** Cosine ignores step size entirely,
  so a prediction that moves 1 % of the way and one that overshoots by 300 % score
  identically. The velocity loss already supervises direction *and* magnitude, in the space
  that matters.
- **Redundant given a correct endpoint.** If the prediction reaches the target, the
  displacement direction is correct by construction.
- **Degenerate when the displacement is small.** For a short dose interval, both vectors are
  near-zero and their cosine is dominated by encoder noise rather than signal.

### 6.6 `smooth = 0` — second-order smoothness of the dose velocity in embedding space

Compares the embedding-space dose-velocity over the first sub-interval with that over the
second, penalising their difference ([dose_flow_pipeline.py:404](src/dose_flow_pipeline.py#L404)):

```
v₁ = (ê_d(x̂_mid)  − ê_d(x_src)) / (d_mid − d_src)
v₂ = (ê_d(x̂_tgt)  − ê_d(x̂_mid)) / (d_tgt − d_mid)
L_smooth = mean |v₂ − v₁|
```

Intent: penalise acceleration, so the trajectory through embedding space is straight
rather than kinked.

**Why off — this is the most expensive term in the file:**
- **It requires two additional gradient-carrying encoder passes**, of the mid prediction
  and the two-step prediction, on a step that already runs the U-Net five times. It has its
  own separate gate ([dose_flow_pipeline.py:404](src/dose_flow_pipeline.py#L404)), distinct
  from the §6.1 flag, precisely because its cost is in a different class.
- **It contradicts the physics.** The dose→image relationship is genuinely non-linear:
  photon noise scales as roughly 1/√dose, so the rate of change is much larger at low dose
  than at high dose. Real trajectories *should* be curved. Penalising the second derivative
  pushes toward a constant-rate model that does not match the data — and biases hardest
  exactly where the interesting behaviour is, at the low-dose end.
- **`L_consistency` already covers the failure mode that matters.** The practical concern is
  that multi-step and single-step integration disagree. `L_consistency` measures that
  directly, in pixel space, at a fraction of the cost, and without assuming the path is
  straight.

### 6.7 Summary of the zeroing decision

| Term | Space | Primary reason it is off |
|---|---|---|
| `dose` | embedding (`e_d`) | Redundant with L1/SSIM; weaker; adversarial-attack channel through a frozen critic |
| `anatomy` | embedding (`e_a`) | Alignment + L1 already enforce it strictly; `e_a` is dose-invariant by construction |
| `manifold` | embedding (`e_d`) | Self-referential EMA target; cold-start non-stationarity; per-sample Python loop |
| `order` | embedding (`e_d`) | Direction-only, magnitude-blind; implied by a correct endpoint; degenerate on short intervals |
| `smooth` | embedding (`e_d`) | Two extra gradient-carrying encoder passes; contradicts 1/√dose physics; `consistency` covers the real risk |

The through-line: **all five supervise a low-dimensional projection of a quantity that is
already supervised at full resolution in pixel space.** Every one of them is a *derived*
property of the image, and none adds information not present in the aligned ground-truth
target. What they do add is compute cost, non-stationarity, and — through a frozen
differentiable critic — a route to solutions that satisfy the metric while degrading the
image.

They are kept in the codebase because they are the natural ablation axis: the paper's
claim is that a simple objective (flow matching + pixel fidelity + self-consistency)
outperforms an elaborate embedding-regularised one, and that claim is only demonstrable if
the elaborate variant can be switched on with a flag.

---

## 7. Inference: Scheduled Multi-Step Integration

[dose_flow_pipeline.py:456](src/dose_flow_pipeline.py#L456). At test time the model
integrates the ODE from source to target dose. Per image:

**Step 1 — build the dose schedule.** Rather than jumping directly, all *known* dose levels
strictly between source and target become waypoints
([dose_flow_pipeline.py:299](src/dose_flow_pipeline.py#L299)):

```
5% → 100%   becomes   5 → 10 → 15 → 20 → … → 95 → 100
```

Small steps keep the Euler discretisation error low, which is exactly why the model was
trained on interior points (§5.2) and constrained for path independence (§5.3): the
inference regime is multi-step, so the training must make multi-step integration valid.

**Step 2 — obtain a target embedding at each waypoint.** Each Euler step needs `e_d` for
the dose it is stepping *to* — but that image does not exist; it is what we are computing.
This is what the manifold bank solves.

**Step 3 — Euler update.**
```
v = UNet(x, d_cur, d_next, e_a, e_d_cur, e_d_next)
x = clamp(x + v · (d_next − d_cur),  0, 1)
```
`e_a` is computed **once** from the source and reused throughout — anatomy does not change
along the trajectory, and recomputing it from a partially-denoised intermediate would
inject that image's artefacts into the conditioning.

### 7.1 The `OnlineDoseManifoldBank`

[dose_flow_pipeline.py:49](src/dose_flow_pipeline.py#L49). A non-parametric memory of what
each dose level *looks like in embedding space*, indexed by anatomy.

**Structure.** `centroids[anatomy, dose] ∈ ℝ¹⁰²⁴`, for 3 anatomy classes × 20 dose levels,
plus an occupancy counter. It is a registered **buffer**, not a parameter: it is saved with
the checkpoint and restored, but never receives gradient.

**Population.** Every training step, the encoded source, target, and mid embeddings update
their corresponding cells by EMA at momentum 0.05
([dose_flow_pipeline.py:69](src/dose_flow_pipeline.py#L69)) — first observation initialises
the cell, subsequent ones blend at 5 %. Over 200 000 steps each cell converges to a stable
mean representation of that (anatomy, dose) combination.

**Why per-anatomy.** Lung and abdomen have different tissue composition and therefore
different noise characteristics at the same nominal dose. A single shared centroid would
average two genuinely distinct distributions.

**Spherical interpolation for unseen doses.** For a dose between two known levels, the bank
retrieves the bracketing centroids and interpolates
([dose_flow_pipeline.py:111](src/dose_flow_pipeline.py#L111)) — using **SLERP**, not
linear:

```
θ = arccos( ⟨ê_lo , ê_hi⟩ )
direction = [ sin((1−α)θ)·ê_lo + sin(αθ)·ê_hi ] / sin θ
magnitude = (1−α)·‖e_lo‖ + α·‖e_hi‖
e_d(d) = direction · magnitude
```

**Why SLERP.** Phase 1 (`pretrain_less.py`) normalises `e_d` to the unit sphere, so the
dose manifold is an *angular* structure — dose is encoded in direction. Linear
interpolation between two unit vectors cuts a chord through the interior of the sphere,
producing a vector that is both shorter than either endpoint and off the manifold; the
distortion is largest at α = 0.5, exactly mid-interval. SLERP travels the great-circle arc,
staying on the manifold at constant angular rate, so a fraction α along the arc corresponds
to a proportional fraction of the dose change. Direction and magnitude are interpolated
separately so the result is on-manifold in direction and sensibly scaled in norm.
A `sin θ < 1e-3` guard falls back to linear when the endpoints are nearly parallel and
SLERP is numerically ill-conditioned.

This is why the Phase 1 decision to replace the soft norm penalty with exact normalisation
matters at Phase 2: SLERP is only well-posed if the embeddings genuinely lie on a sphere.

**Graceful degradation.** If a requested dose has no populated anchor, the code falls back
to the anatomy-averaged centroid, and then to the caller-supplied embedding
([dose_flow_pipeline.py:307](src/dose_flow_pipeline.py#L307)) rather than failing.

### 7.2 Two evaluation protocols

The trainer distinguishes them deliberately
([dose_trajectory_trainer.py:154](src/dose_trajectory_trainer.py#L154)):

- **Oracle** — `e_d` is encoded from the *real* target image. Upper bound: measures the
  transport model in isolation, given a perfect dose target.
- **Manifold** — `e_d` comes from the bank. The deployable setting: no target image exists
  at inference, since producing it is the task.

The gap between the two isolates the manifold bank's contribution from the U-Net's, which
is a clean and reportable ablation.

---

## 8. Training Configuration

| Setting | Value | Note |
|---|---|---|
| Steps | 200 000 | Step-based, not epoch-based; loader is an infinite `cycle` |
| Batch | 16 | Limited by 5 U-Net passes/step at 512×512 |
| Optimiser | Adam, lr 2e-4, β = (0.9, 0.99) | Only U-Net params (`requires_grad` filter) |
| Precision | AMP (fp16) | SSIM forced fp32 |
| Grad clip | 1.0 | Velocity targets can be large on short intervals |
| Image size | 512×512 | Resized in `_to_device` if the loader yields otherwise |
| Base width | 32 | `dim_mults = (1,2,4,8)` |
| Checkpointing | on | Activation recompute; disable with `--disable_checkpointing` |
| Manifold momentum | 0.05 | EMA rate for centroids |
| Eval pairs | `5-20, 10-25, 20-50, 25-75, 5-100, 20-100` | Fixed, spanning short and long transports |

Metrics: PSNR, SSIM, RMSE, reported per dose pair.

---

## 9. What Is Novel Here — Claims for the Paper

1. **Dose as the flow variable.** Rectified flow's abstract time `t` is replaced by a
   physical, measurable, clinically meaningful parameter. Both endpoints are real
   acquisitions of the same object, so the transport is anchored in ground truth at both
   ends rather than in a noise prior.

2. **Foundation-model conditioning with explicit disentanglement.** Anatomy and dose are
   supplied as separate frozen embeddings, adversarially disentangled in Phase 1, letting
   the model be told "hold this anatomy, move along this dose axis" as two independent
   instructions.

3. **A learned dose manifold that makes inference self-sufficient.** The EMA bank makes the
   target dose embedding available at inference *without* the target image, with SLERP
   interpolation to arbitrary intermediate doses. This is what turns a paired-supervision
   model into a deployable one.

4. **Path-independence as self-supervision.** The midpoint consistency constraint requires
   no ground truth and directly enforces the property multi-step inference depends on.

5. **A demonstrated objective-simplification result.** Both phases show the same finding —
   in Phase 1, three of seven losses removed; in Phase 2, five of nine set to zero — namely
   that **auxiliary embedding-space regularisers largely re-encode supervision that direct
   losses already provide, at substantial cost and with real failure modes.** Because every
   removed term is retained behind a flag, the claim is a controlled, reproducible ablation
   rather than an assertion.

---

*See also: [README_PRETRAIN_LOSSES.md](README_PRETRAIN_LOSSES.md) for the Phase 1
representation-learning objective that produces `e_a` and `e_d`.*
