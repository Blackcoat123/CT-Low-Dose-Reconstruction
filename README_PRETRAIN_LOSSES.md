# Phase 1 Pretraining — Loss Design and Ablation

### `pretrain.py` (7 losses) vs. `pretrain_less.py` (4 losses)

This document explains the objective function of the Phase 1 representation-learning
stage: what each loss term is meant to accomplish, why the seven-term formulation in
`pretrain.py` was reduced to four terms in `pretrain_less.py`, and what the removed
terms were doing to the optimisation in practice.

It describes the *learning problem*, not the code. Line references are given only so
the claims can be checked.

---

## 1. What Phase 1 Is Trying to Learn

Phase 1 does not denoise anything. It learns a **conditioning representation** that the
Phase 2 generative model will consume. The premise of the whole system is that a CT
slice carries two logically independent factors of variation:

| Factor | Symbol | Dim | What it should encode | What it must *not* encode |
|---|---|---|---|---|
| **Anatomy** | `e_a` | 256 | Which body region, organ layout, patient morphology | The dose level of the slice |
| **Dose** | `e_d` | 1024 | The radiation-dose / noise level of the acquisition | Which anatomy it came from |

This is a **disentanglement problem**. If the two embeddings are not separated, then at
Phase 2 the model cannot be asked to "keep this anatomy, change this dose" — moving
along the dose axis would drag anatomy with it, and the generated image would hallucinate
structure as the dose changes.

**Backbones are frozen.** Both encoders are pretrained foundation models used as fixed
feature extractors:

- **MedSAM ViT-B image encoder** (≈91 M params, frozen) → produces a `(B, 256, 64, 64)`
  spatial feature map → pooled to `e_a`.
- **timm ViT-B/16, ImageNet-pretrained** (≈86 M params, frozen) → produces a 768-d
  global feature → projected by `head1` to `e_d`.

Only ≈2.2 M parameters are trained: the attention pool, `head1`, and the small
task heads. Phase 1 is therefore a **probing / projection-learning** stage: all the loss
terms shape a low-dimensional read-out of frozen features, not the features themselves.
This matters for interpreting the ablation — the losses compete for a very small
parameter budget, so a term that dominates the gradient starves everything else.

### The anatomy embedding: multi-head spatial attention pooling

`e_a` is produced by `MultiHeadSpatialPool`
([pretrain_less.py:69](pretrain_less.py#L69)). MedSAM emits a dense spatial map; the pool
compresses it to a single vector by learning **where to look**:

1. A 1×1 convolution maps the 256-channel map to `n_heads = 4` scalar attention maps.
2. Each map is softmaxed over the 4096 spatial positions → 4 probability distributions
   over image locations.
3. Each head computes a distribution-weighted average of the 256-d features →
   4 × 256 = 1024 values.
4. A linear layer + LayerNorm projects to `e_a ∈ ℝ²⁵⁶`.

The intent of 4 heads is that different heads attend to different anatomical evidence
(e.g. one on lung field boundaries, another on the diaphragm). This is a *learned*
behaviour, not an architectural guarantee — which is exactly why a diversity term is
needed (§2.4).

### The dose embedding: frozen ViT + trained projection head

`e_d` is `head1(ViT(x))`, where `head1` is `768 → 1024 → GELU → 1024`. Two details are
essential:

**The ε-noise bridge.** During training only, slices labelled at 100 % dose receive
additive Gaussian noise, σ = 1.5 in [0, 255] intensity units
([pretrain_less.py:284](pretrain_less.py#L284)). Full-dose slices in the Mayo dataset are
*real* acquisitions while every other level is *simulated*, so 100 % is separated from the
rest by an acquisition-protocol boundary as well as a noise-level boundary. Without the
bridge, `e_d` learns 100 % as a **separate category** instead of the endpoint of a
continuum. The recorded symptom was a discontinuity in the dose trajectory at the
100 %→95 % boundary — a jump of ≈1.156 in the PCA-projected embedding, an order of
magnitude larger than adjacent dose steps. The noise makes full-dose slices statistically
overlap their neighbours so the manifold closes up. It is disabled at eval/inference
(`set_eval()`), because at test time we want the true full-dose representation.

**Explicit normalisation.** In `pretrain_less.py`, `e_d` is hard-normalised —
`F.normalize(e_d, dim=-1)` ([pretrain_less.py:712](pretrain_less.py#L712)) — so it lives
exactly on the unit hypersphere by construction.

---

## 2. The Four Losses Kept in `pretrain_less.py`

Total objective ([pretrain_less.py:726](pretrain_less.py#L726)):

```
L = 1.00 · L_auxiliary        (anatomy identity in e_a)
  + 1.00 · L_dose             (dose magnitude in e_d)
  + 0.05 · L_confusion        (dose removed from e_a, adversarial)
  + 0.10 · L_diversity        (attention heads look at different places)
```

Each term owns exactly one requirement, and no two terms supervise the same quantity.
That property is the whole point of the reduction.

### 2.1 `L_auxiliary` — anatomy classification (w = 1.0)

Cross-entropy of a 2-way classifier (`256 → 128 → ReLU → Dropout → 2`) reading `e_a`,
against the ground-truth anatomy label (abdomen = 0, lungs = 1).

**Purpose.** This is the *only* force that puts anatomical information into `e_a`. MedSAM
features are generic segmentation features; nothing makes the attention pool select
anatomy-discriminative content unless it is asked to. Without this term the pool could
collapse to a global average and `e_a` would be an uninformative texture summary.

**Why cross-entropy is sufficient here.** With C = 2 classes, the decision problem is a
single hyperplane. CE directly optimises linear separability of `e_a`, which is precisely
the property Phase 2 needs — the U-Net consumes `e_a` through a linear FiLM projection,
so linearly-decodable anatomy is exactly the useful form. Weight raised from 0.5 in
`pretrain.py` to 1.0, making it the primary anatomy signal rather than a side task.

### 2.2 `L_dose` — dose regression (w = 1.0)

Smooth-L1 (Huber, β = 0.05) between a sigmoid-bounded regressor
(`1024 → 256 → ReLU → Dropout → 1 → Sigmoid`) on `e_d` and the true normalised dose
d ∈ [0.05, 1.00].

**Purpose.** Forces `e_d` to encode dose *as a scalar-ordered quantity*. Regression, not
classification, is the correct formulation: the 20 dose levels are ordinal and evenly
spaced, and Phase 2 must interpolate to doses never seen in training. A classifier would
treat 20 % and 25 % as equally distinct as 20 % and 100 %, destroying the metric structure
the flow model depends on.

**Why Huber and not MSE** (this is a change from `pretrain.py`, which used MSE):
β = 0.05 equals exactly one dose step (5 %). Errors below one dose step are penalised
quadratically (fine-grained ordering is learned); errors above one step become linear,
so a mislabelled or atypical slice contributes a bounded gradient instead of a squared
one. Under MSE, a single hard sample can produce a gradient ~20× that of a typical
sample, which in a 2.2 M-parameter training run is enough to visibly perturb the manifold.

**Why the sigmoid.** Dose is bounded in (0, 1] by definition. The sigmoid makes
out-of-range predictions structurally impossible instead of merely penalised.

### 2.3 `L_confusion` — adversarial dose-invariance of `e_a` (w = 0.05)

A second probe (`256 → 128 → 1 → Sigmoid`) tries to predict dose **from `e_a`**, and its
input passes through a **Gradient Reversal Layer** ([pretrain_less.py:145](pretrain_less.py#L145)).

The GRL is the identity in the forward pass and multiplies the gradient by −λ in the
backward pass. This creates a two-player game inside a single backward pass:

- The **probe** minimises dose-prediction error → it becomes the strongest possible
  dose detector operating on `e_a`.
- The **attention pool** receives the *negated* gradient → it is pushed to make `e_a`
  as dose-uninformative as possible.

At equilibrium, the best achievable dose prediction from `e_a` is chance level, meaning
`e_a` contains no linearly-extractable dose information.

**Why this term is indispensable.** It is the only term that enforces disentanglement in
the ⟨anatomy ← dose⟩ direction. `L_auxiliary` puts anatomy *in*; nothing else takes dose
*out*. And dose leakage into `e_a` is the default outcome, because noise texture is a
strong, easily-detectable image statistic that MedSAM features encode readily. Without
`L_confusion`, `e_a` drifts with dose, and Phase 2's anatomy-preservation conditioning
silently becomes dose-dependent.

**Why the weight was cut 0.3 → 0.05.** The adversarial gradient acts on the *same*
parameters as `L_auxiliary` (the attention pool), in a partially opposing direction —
removing information is easier than adding it, and the degenerate solution "make `e_a`
constant" satisfies the adversary perfectly while destroying anatomy accuracy. At 0.3 the
adversary was strong enough to compete with anatomy learning. At 0.05 it acts as a
*constraint* on the anatomy solution rather than a competing objective. This is standard
practice for GRL-based domain adaptation, where λ is deliberately kept small or ramped.

### 2.4 `L_diversity` — attention head decorrelation (w = 0.1)

Computes pairwise cosine similarity between the 4 attention distributions and penalises
`ReLU(similarity − 0.1)`, averaged over off-diagonal pairs.

**Purpose.** Multi-head pooling has a well-known failure mode: all heads converge to the
same distribution, and the 4-head pool degenerates into a 1-head pool with 4× redundant
output channels. Effective capacity collapses without any change in the loss curve.

**Why the hinge at 0.1 rather than a plain penalty.** Attention distributions are
non-negative and softmax-normalised, so their pairwise cosine similarity is *always* > 0;
some overlap is legitimate (all heads should ignore background air). Penalising raw
similarity would fight the anatomy objective by forcing heads apart even when they
correctly agree. The hinge makes the term inactive below 10 % similarity and active only
when heads genuinely start collapsing — a **guard rail**, not a driving force. This is
also why w = 0.1 is appropriate: on a healthy run the term sits near zero and contributes
no gradient at all.

The validation loop tracks mean head similarity explicitly
([pretrain_less.py:805](pretrain_less.py#L805)), so collapse is directly observable.

---

## 3. The Three Removed Losses — Why They Were Dropped

`pretrain.py` optimised the four terms above **plus** three more. All three are still
present in `pretrain_less.py` as dead code (`AnatomyContrastiveLoss` is defined but never
instantiated by the trainer) — useful for ablation studies, not used in training.

### 3.1 REMOVED: `L_contrastive` — supervised contrastive loss on `e_a`

**What it did.** SupCon (Khosla et al., 2020) at temperature τ = 0.07
([pretrain.py:134](pretrain.py#L134)). For each anchor in the batch, it pulls same-anatomy
samples together and pushes all others apart in the cosine geometry of `e_a`:

```
L_i = − mean over positives p [ sim(i,p)/τ − logsumexp over negatives ( sim(i,·)/τ ) ]
```

In `pretrain.py` it carried an **implicit weight of 1.0** and was the *base* of the
objective ([pretrain.py:293](pretrain.py#L293)), with everything else added on top.

**Reason 1 — it numerically dominated the objective.** The magnitude of SupCon scales as
≈ log(N_negatives) + (spread of similarities)/τ. With τ = 0.07, the 1/τ ≈ 14.3 factor
multiplies every similarity gap, so the term was observed at ≈4.5 while `L_auxiliary`,
`L_dose` and `L_diversity` together sat well below 1. The consequence is not merely that
the printed total is large; because SupCon's gradient w.r.t. `e_a` is proportionally
larger, the attention pool was being optimised almost entirely for contrastive geometry,
and the anatomy classifier's gradient was a rounding error by comparison. **Anatomy
learning was being starved by a term whose stated purpose was to teach anatomy.**

**Reason 2 — it is redundant at C = 2.** SupCon is designed for many-class or class-free
settings where no fixed classifier head exists and the useful supervision is relational
(which pairs are alike). With exactly two anatomy classes, the relational structure is
trivial: "same class" and "different class" is a single bit, and a 2-way cross-entropy
head already extracts all of it. SupCon here optimises a much harder proxy problem —
full pairwise geometry — to obtain a property (2-class separability) that CE obtains
directly and cheaply.

**Reason 3 — it is batch-composition dependent.** The loop skips any anchor with no
same-class positive in the batch ([pretrain.py:157](pretrain.py#L157)). With a
class-imbalanced or weighted-sampled batch, the number of contributing anchors varies
step to step, so the term's effective scale fluctuates across iterations. CE has no such
dependence.

**Reason 4 — it fights `L_confusion`.** SupCon pushes *all* non-same-anatomy pairs apart,
including pairs that differ only in dose. That is a gradient toward encoding dose in
`e_a`, in direct opposition to the adversarial term. Removing SupCon removes an internal
contradiction in the objective.

> **Net effect of removal:** anatomy supervision is concentrated in one term
> (`L_auxiliary`, weight raised 0.5 → 1.0) that is scale-stable, batch-independent, and
> optimises exactly the property Phase 2 consumes.

### 3.2 REMOVED: `L_consistency` — cross-modal pairwise dose-structure loss

**What it did.** The most complex term in `pretrain.py`
([pretrain.py:166](pretrain.py#L166)). For every pair (i, j) in the batch it built a
target similarity matrix and regressed the `e_d` Gram matrix onto it:

```
T(i,j) = w_anat(i,j) · exp(−k · |d_i − d_j|),    k = 5.0, w_anat ∈ {1.0, α = 0.6}
weight(i,j) = 1/(|d_i − d_j| + 0.1),  mean-normalised
L = row-mean over off-diagonal of [ weight · (⟨ê_d,i, ê_d,j⟩ − T)² ]
```

The idea is sound in principle: force the *geometry* of `e_d` to mirror dose distance, so
that embedding-space proximity means dose proximity. It carried a warm-up schedule
λ_c: 0.05 → 0.3 over the first 30 % of training.

Note this term had already been repaired once (the "DOSE FIX 2" comment): the original
version used a hard binary same-dose/different-dose split at a 10⁻³ threshold, whose
gradient discontinuity was recorded as producing ≈107° direction reversals in the PCA
trajectory of the dose manifold. The exponential target was the fix.

**Reason 1 — it is an indirect route to a goal `L_dose` reaches directly.** The desired
property is that `e_d` is ordered and metrically faithful in dose. `L_consistency`
attempts this by constraining O(B²) pairwise similarities; `L_dose` achieves it by
regressing the scalar dose itself. If `L_dose` succeeds, dose is a decodable coordinate of
`e_d`, and metric faithfulness follows. The pairwise formulation adds no information the
labels don't already provide — it just spends far more computation and far more
hyperparameters to encode the same supervision.

**Reason 2 — cost is quadratic in batch size.** B² similarity, distance, weight and mask
matrices are built every step, and the term is forced to fp32 while everything else runs
under AMP ([pretrain.py:192](pretrain.py#L192)). `L_dose` is O(B).

**Reason 3 — it introduced three coupled hyperparameters with no principled setting.**
k = 5.0 (decay rate), α = 0.6 (cross-anatomy attenuation), and the 0.1 weight floor all
jointly determine the target geometry, and all interact with the warm-up λ_c. There is no
independent way to validate them: the target matrix T is a modelling *assumption* about
how embedding similarity should decay with dose distance, invented rather than measured.
If exp(−5·Δd) is the wrong decay profile, the loss actively enforces a wrong geometry —
and the earlier 107° trajectory pathology is evidence that this family of terms had been
distorting the manifold.

**Reason 4 — it couples `e_d` to anatomy.** Through w_anat, the target similarity of two
slices depends on their *anatomy* labels. This writes anatomy information into the dose
embedding's target geometry — the mirror image of the leakage `L_confusion` exists to
prevent, and with no adversarial counterpart on the `e_d` side.

> **Net effect of removal:** dose ordering is supervised by direct regression on the true
> label, batch cost drops from O(B²) to O(B), three untunable hyperparameters and one
> warm-up schedule disappear, and anatomy stops contaminating the dose target.

### 3.3 REMOVED: `L_ed_reg` — soft unit-norm penalty on `e_d`

**What it did.** `L_ed_reg = mean((‖e_d‖₂ − 1)²)` at weight 0.1
([pretrain.py:1280](pretrain.py#L1280)) — a soft penalty encouraging `e_d` to lie on the
unit sphere.

**Why the constraint is wanted at all.** Downstream, `e_d` vectors are compared by cosine
similarity and, in Phase 2, **interpolated** by the manifold bank. Both operations assume
comparable magnitudes; free-floating norms make interpolation between two embeddings of
different scale meaningless.

**Why it was removed.** It is a *soft* penalty for a constraint that can be imposed
*exactly*. `pretrain_less.py` replaces it with `e_d = F.normalize(e_d, dim=-1)`
([pretrain_less.py:712](pretrain_less.py#L712)) — projection onto the unit sphere as an
architectural fact rather than an optimisation target.

The soft version is strictly worse in three ways:

1. **It is never satisfied exactly.** A penalty at finite weight reaches equilibrium where
   its gradient balances the other terms' — i.e. at ‖e_d‖ ≠ 1 by a residual that depends on
   the other losses' current magnitudes. Explicit normalisation gives ‖e_d‖ = 1 at every
   step, from step 0.
2. **It spends capacity on bookkeeping.** `head1`'s weights are partly devoted to
   controlling output magnitude — a quantity that carries no information, since the
   normalisation discards it anyway.
3. **It interacts with everything else.** Norm and direction are coupled through the
   shared linear layer, so a penalty on the norm perturbs the direction, which is the part
   that actually matters. Normalising after the head decouples them completely.

There is one substantive consequence worth stating for the paper: under explicit
normalisation the dose regressor reads a **direction-only** input. Dose must therefore be
encoded angularly rather than radially. This is the desired behaviour — Phase 2's
spherical (SLERP) interpolation between dose anchors is only well-posed if dose is an
angular coordinate — but it means `e_d` in `pretrain_less.py` is not the same object as
`e_d` in `pretrain.py`, and checkpoints are not interchangeable in interpretation.

> **Net effect of removal:** the constraint holds exactly instead of approximately, at
> zero parameter and zero gradient cost.

---

## 4. Side-by-Side Summary

| Loss | `pretrain.py` | `pretrain_less.py` | Rationale for the change |
|---|---|---|---|
| `L_contrastive` (SupCon on `e_a`, τ=0.07) | **1.0** (base term) | **removed** | Observed ≈4.5, dominating all other terms; redundant with CE at C=2; batch-composition dependent; pushes dose into `e_a`, opposing `L_confusion` |
| `L_consistency` (O(B²) `e_d` Gram vs. exp target) | 0.05 → 0.3 (warm-up) | **removed** | Indirect proxy for what `L_dose` supervises directly; quadratic cost; 3 unvalidatable hyperparameters; leaks anatomy into the dose target |
| `L_ed_reg` (soft ‖e_d‖ = 1) | 0.1 | **removed** | Replaced by exact `F.normalize` — constraint satisfied exactly, not approximately |
| `L_auxiliary` (CE anatomy) | 0.5 | **1.0** | Promoted to the sole and primary anatomy signal |
| `L_dose` (dose regression) | 1.0, **MSE** | 1.0, **SmoothL1 β=0.05** | β = one dose step: bounded gradient from outliers, quadratic within a step |
| `L_confusion` (GRL dose-invariance) | 0.3 | **0.05** | Reduced so the adversary constrains rather than competes with anatomy learning |
| `L_diversity` (head decorrelation) | 0.5 | **0.1** | Hinged guard rail; near-zero on healthy runs, so a small weight suffices |

**Structural summary of the reduction.** In `pretrain.py`, three terms
(`L_contrastive`, `L_auxiliary`, and `L_consistency` via `w_anat`) all supervised anatomy
in `e_a`, and two terms (`L_consistency`, `L_dose`) both supervised dose in `e_d` — with
partially conflicting targets and no way to attribute a result to a cause.
`pretrain_less.py` enforces **one requirement per term**:

```
anatomy present in e_a      → L_auxiliary
dose present in e_d         → L_dose
dose absent from e_a        → L_confusion
pool capacity not collapsed → L_diversity
```

Every remaining term supervises a distinct, independently-measurable property, and each
maps to a validation metric that is logged directly: anatomy accuracy, dose MAE, and mean
head similarity ([pretrain_less.py:817](pretrain_less.py#L817)).

---

## 5. Ablation Framing for the Paper

The reduction is a clean four-cell ablation on the same frozen backbones, dataset split,
schedule, and trainable parameter set — only the objective changes:

| Configuration | Terms | Isolates |
|---|---|---|
| Full | 7 | `pretrain.py` baseline |
| − `L_contrastive` | 6 | Whether SupCon's dominance was suppressing anatomy accuracy |
| − `L_consistency` | 6 | Whether pairwise dose geometry adds anything over direct regression |
| − `L_ed_reg` (+ explicit normalise) | 6 | Exact vs. approximate norm constraint |
| Reduced | 4 | `pretrain_less.py` — the combined effect |

Metrics that discriminate between them: **validation anatomy accuracy** (does removing
SupCon help or hurt anatomy?), **dose MAE** (does removing `L_consistency` degrade dose
ordering?), **dose-probe accuracy on `e_a`** (is disentanglement preserved at w = 0.05?),
**mean inter-head cosine similarity** (does the pool stay diverse?), and **PCA smoothness
of the dose trajectory**, in particular the size of the 100 %→95 % step, which is the
quantity the ε-bridge and the removed `L_consistency` were both aimed at.

The central claim the ablation supports: **the removed terms were not adding supervision;
they were re-encoding supervision that other terms already provided, at higher cost, with
higher variance, and — in the case of `L_contrastive` — with enough gradient magnitude to
crowd out the term that mattered.**

---

## 6. Reproduction

```bash
python pretrain_less.py \
    --data_root  <mayo_dataset_2020_Simulated> \
    --medsam_ckpt <medsam_vit_b.pth> \
    --output_dir ./pretrain_output_new_less \
    --epochs 50 --batch_size 64 --lr 2e-4
```

Batch 64 × 2 gradient-accumulation steps = effective 128. Adam, weight decay 1e-4, 5 %
linear warm-up then cosine decay. Two parameter groups: new heads at `lr`, ViT `head1` at
`0.1 × lr` (it sits on a pretrained backbone and needs gentler updates). AMP enabled,
gradient clipping at norm 1.0.

`python pretrain_less.py` with no arguments runs a shape-and-gradient sanity check of all
four losses.

**Output:** checkpoints containing `attn_pool`, `medclip_head1`, `aux_classifier`,
`dose_regressor`, `ea_dose_probe`. Phase 2 loads only the first two — the task heads exist
purely to create the training signal and are discarded after Phase 1.

---

*See also: [README_DOSE_TRAJECTORY.md](README_DOSE_TRAJECTORY.md) for the Phase 2
dose-flow architecture that consumes `e_a` and `e_d`.*
