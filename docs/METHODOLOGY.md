# Methodology

Complete theory of the three-stage system: dose simulation, representation
pretraining, and the dose-flow translation model. This document explains what
each stage is trying to achieve, why it is built the way it is, and what was
found to be wrong with earlier versions of it.

It is written as theory. Implementation lives in the code; where a design choice
rests on a measurement, the measurement is quoted so the reasoning can be
checked rather than taken on trust.

---

## 0. The problem, and the constraint that shapes everything

Computed tomography trades radiation dose against image quality. Lowering the
tube current reduces patient exposure but raises noise, and past a point the
scan stops being diagnostic. The clinical question is how far dose can be
lowered if reconstruction can recover the quality.

The constraint that shapes this entire project is that **a patient can only be
scanned once**. The AAPM/Mayo 2020 collection provides, per patient, exactly two
reconstructions:

| | |
|---|---|
| **HDCT** | the full-dose acquisition |
| **LDCT** | a low-dose reconstruction of the same anatomy |

There is no 40% scan, no 63% scan, and there never can be — that radiation was
never delivered. A model that is supposed to map an arbitrary dose to an
arbitrary dose therefore has to be trained on dose levels that must be
*constructed* rather than acquired. How they are constructed determines what the
model can learn, and it is the single largest source of error in a project of
this kind, because a flaw there is invisible in the training loss.

### 0.1 The dose of the low-dose scan is not the same for every anatomy

The Mayo collection acquires **chest at 10% of routine dose and abdomen at 25%**.
Patient identifiers beginning with `C` are chest, `L` are abdomen.

This is not a labelling detail, and treating it as one caused the largest single
error in this project's history. It is discussed in §1.5.

---

## 1. Stage 1 — Constructing the dose ladder

### 1.1 Two families of simulator, and why the difference matters

There are two fundamentally different ways to produce an image at an
intermediate dose, and they are not interchangeable.

**Absolute forward modelling** simulates the physics of acquisition: estimate
the photon statistics at the target dose, propagate through a model of the
detector and the reconstruction, and produce an image. Under this view, a
full-dose scan is *not* noiseless — it merely has less noise — so the simulated
100% image still carries quantum noise.

**Noise insertion** treats the full-dose scan as the clean signal and adds noise
to it. Under this view, dose 100% *is* the HDCT scan exactly, and every lower
dose is that scan plus a calibrated amount of noise.

Neither is wrong in isolation. The failure mode is mixing them: a model trained
on data from one and evaluated on data from the other is being measured out of
distribution, and the resulting numbers describe nothing. Measured on the same
patient and the same slices, an absolute-forward-model archive was **2.7× noisier
at 66% dose and 0.6× as noisy at 3%** as the noise-insertion archive the model
had actually trained on. Both simulators were defensible; the pipeline that used
one for training and the other for evaluation was not.

This project uses **noise insertion** throughout, for both training and
evaluation, from a single calibration.

### 1.2 What noise insertion requires

To place a slice at dose *d*, three things are needed:

1. **A clean reference.** The HDCT scan.
2. **A noise texture.** Not white Gaussian noise — CT noise is spatially
   correlated by the reconstruction kernel and is strongly non-stationary, far
   heavier through the dense centre of the body than at the periphery.
3. **An amplitude for that dose.** How much of that noise corresponds to *d*.

The second point is why the real low-dose scan is indispensable. Its residual
against the HDCT is the actual noise field the scanner produced for that patient
and that slice, carrying the correct spatial correlation structure and the
correct spatial non-uniformity. No synthetic generator reproduces those from
first principles.

### 1.3 The amplitude curve

The amplitude is expressed relative to the patient's own anchor scan:

> σ(d) = σ(anchor) · g(d)

where g is a curve satisfying g(anchor dose) = 1 — the statement that at the
anchor dose, the constructed image *is* the real acquisition.

g was measured empirically rather than assumed, on twelve patients per anatomy,
ten slices each, in Hounsfield units. Two properties of that measurement matter:

- **The shape is consistent across patients.** The per-dose spread is a flat 26%
  for abdomen and 16% for chest — flat meaning the same at every dose, i.e.
  entirely a per-patient amplitude offset rather than a difference in shape. A
  single per-anatomy curve therefore reproduces the population to within the
  patient-to-patient variation the data already contains.
- **The anchor point sits off the trend.** The real acquisition is roughly 9%
  noisier than the smooth curve its neighbours define. It is a single noisy
  realisation, not a point on an idealised law, so it is excluded when
  interpolating and the curve stays smooth through it.

Interpolation is monotone and performed in log-amplitude space, because the
curve spans nearly four decades between 5% and 100% dose and linear
interpolation across that range is dominated by the high end.

### 1.4 Why not interpolate between stored dose levels

A natural alternative is to store a grid of dose levels and produce an
intermediate dose by blending its neighbours — to make 32% by mixing the stored
30% and 35% images. This was considered and measured.

Where the stored levels share a single noise realisation, the approach is
accurate: the error from the curve's convexity over a 5-percentage-point gap is
under 1%. But it fails in two situations that matter:

- **Independent noise.** Averaging two images whose noise is independent
  *cancels* noise. Measured, a blend intended to be 32% came out at **0.73×** the
  correct noise level — an image labelled 32% that is really closer to 44%. The
  model would learn a systematically wrong dose-to-noise mapping.
- **Outside the stored grid.** Blending cannot produce a dose below the lowest
  stored level, and it requires the full grid on disk rather than two columns.

Direct synthesis from the clean scan avoids both, and gives exactly the right
amplitude at any dose in the continuous range.

### 1.5 The chest anchor, and why a mislabel is not a scale factor

Earlier simulation assumed a 25% anchor for **both** anatomies. Chest is 10%.

The consequence is larger than a constant factor, because the simulator being
used fitted per-patient noise physics by *matching its own simulated anchor level
to the real scan*. For chest it matched a 10%-dose scan while calling it 25%,
which inflates the inferred detector noise and distorts the entire fitted curve
— not merely its scale. The old chest curve fell to 0.0128 of anchor noise by
88% dose, where the abdomen curve, fitted against a correct anchor, is still at
0.1378. Chest at high dose was effectively noiseless: a task with nothing to
learn.

The correction re-anchors per anatomy. Because only the abdomen curve was fitted
against a correct anchor, it is the only trustworthy estimate of the scanner's
noise-versus-dose *shape*; the chest curve is a fit to a false premise. Chest and
abdomen come from the same scanner and reconstruction, so sharing the shape and
changing only the anchor is the smaller of the two available assumptions.

The effect on the data is non-uniform: chest becomes about 0.7× as noisy below
25% dose and up to 7× noisier above 50%.

This also corrected a misattribution. Chest had measured roughly 6× noisier than
abdomen at matched dose, which had been ascribed to lung anatomy — low
attenuation, fine parenchymal structure. A substantial part of it was the
mislabelling.

### 1.6 Normalising the amplitude curve at the anchor

A subtle error compounded the above. The anchor knot is deliberately excluded
from the interpolator (§1.3), so evaluating the interpolator *at* the anchor dose
returns the interpolated value — about 0.914 — rather than the 1.0 the table
defines. Normalising by the interpolated value rather than the tabulated one
inflated every abdomen amplitude by roughly 9%: at 30% dose the pipeline produced
0.8846 where the archive measures 0.767.

Corrected, the systematic error against the reference archive falls from 15.3%
to 5.4%, the remainder being sampling variation between the twelve-patient
calibration set and the smaller verification set.

### 1.7 The noise realisation, and a degeneracy worth understanding

A stored dose ladder can reuse one noise realisation per slice, rescaled across
all levels, or draw an independent realisation per level. The archive this
project inherited did the former — measured cross-dose residual correlation of
**0.98 to 0.999**.

That has a consequence which is easy to miss. If every dose of a slice is the
same noise field at a different amplitude, then

> x(target) = λ · x(source) + (1 − λ) · HDCT

for a scalar λ depending only on the two doses. Dose-to-dose translation becomes
a *deterministic shrinkage* of the source toward the clean scan. It is a nearly
closed-form problem, and a model can score extremely well on it — the reported
46–56 dB figures — without learning to denoise in any meaningful sense. It also
collapses immediately on any data where the noise is drawn independently, as it
is between two genuine acquisitions.

Both behaviours are therefore available, selected by a mixing probability:

| mode | meaning | use |
|---|---|---|
| matched | one realisation, rescaled | reproduces the stored archive's statistics; makes pointwise scoring against a *noisy* intermediate target well-posed |
| independent | fresh realisation per dose | genuine denoising; what two real acquisitions look like |

The distinction matters less than expected for the dominant task. Measured on
X→100% transfer, matched and independent agree to **0.12 dB** — because the
target there is the noiseless HDCT either way. It matters for intermediate
targets, where under independent noise the best an error-minimising model can
output is the conditional mean, which is *smoother* than the noisy target it is
scored against.

### 1.8 Synthesising an independent realisation with the right texture

Drawing independent noise that still looks like CT noise requires preserving two
properties of the real residual: its spatial frequency content and its spatial
non-uniformity.

The procedure separates them:

1. **Estimate the envelope.** A smoothed local standard-deviation map captures
   how noise magnitude varies across the image.
2. **Whiten by it.** Dividing the residual by the envelope leaves a field that is
   approximately stationary but retains the correlation structure.
3. **Randomise the phase.** Taking the Fourier transform, keeping the magnitude
   spectrum and replacing the phases with those of white noise, produces a field
   with an *identical* power spectrum and no relationship to the original.
4. **Reimpose the envelope.**

Verified: correlation with the source residual below 0.01, radial noise power
spectrum matched to 0.93–0.98, local-sigma map matched to 0.99.

### 1.9 Clipping

Images are stored clipped to the Hounsfield range [−1024, 3071]. For chest this
is not cosmetic — at 5% dose roughly 22% of pixels sit on the −1024 floor. Adding
noise scaled by the target amplitude and then clipping therefore lands short of
the intended level.

Since post-clip noise is monotone in the pre-clip scale, the scale that actually
produces the intended post-clip amplitude is recovered numerically per patient.

### 1.10 What is stored, and what is not

The training set is **not** a stored dose ladder. Only two columns are read from
disk — the clean scan and the real acquisition — and every dose is synthesised at
load time. This buys three things:

- dose becomes **continuous** rather than a twenty-point grid;
- the noise realisation can be drawn fresh per sample;
- storage falls from the full ladder to two columns.

A materialised ladder is still produced for inspection and for tools that expect
the archive layout, but training does not consume it.

### 1.11 The held-out split

Ten patients — five per anatomy — appear in the raw data but in no training
folder, and are reserved for evaluation. This matters because the evaluation
that preceded it used patients that were *in* the training set. Notably the leak
was partial: the abdomen test patients had full training data, while the chest
ones had empty directories and had never been trained on, so the same evaluation
was simultaneously leaked on one anatomy and honest on the other.

A separate completeness problem was found at the same time: eleven of
forty-five chest patients had no training data at all, so chest had been training
on thirty-four patients against abdomen's forty-five. Restored from the raw
acquisitions, both anatomies now contribute forty-five.

---

## 2. Stage 2 — Representation pretraining

### 2.1 What the representations are for

The translation model needs to be told two things about an image that pixels
alone express awkwardly: **what anatomy** it is looking at, and **where on the
dose axis** it currently sits. Stage 2 learns two embeddings for exactly this:

| embedding | dimension | encodes | must be invariant to |
|---|---|---|---|
| e_a | 256 | anatomy | dose |
| e_d | 1024 | dose | — |

Both are produced by **frozen** general-purpose backbones with small trainable
heads: a medical-imaging segmentation encoder for e_a, an ImageNet vision
transformer for e_d. Freezing keeps the representation anchored to features that
are already robust, and keeps this stage cheap relative to training a
representation from scratch on a small medical dataset.

### 2.2 Why e_a must be dose-invariant, and how that is enforced

If e_a carried dose information, the translation model could read the source dose
from it and the two conditioning signals would be entangled — changing the target
dose would implicitly change the anatomy conditioning.

This is enforced adversarially. A probe is trained to predict dose *from e_a*,
and a gradient reversal layer inverts the gradient flowing back into the
embedding. The encoder is thus optimised to make the probe fail. Measured, the
probe ends at the accuracy of a constant predictor — e_a carries essentially no
dose information. This is the one loss in the stage that demonstrably did its job
in every version of the pipeline.

### 2.3 The objective, term by term

Seven terms, each with a distinct job:

- **Contrastive on e_a.** Pulls same-anatomy embeddings together and pushes
  different anatomies apart. The primary anatomy signal, and the one that shapes
  the *geometry* of the space rather than merely a decision boundary.
- **Cross-modal consistency on e_d.** Requires embedding similarity to decay
  smoothly with dose difference. This is the term that creates the dose
  trajectory — the smooth curve through embedding space that the whole project is
  premised on. An earlier version used a hard same/different-dose split, which
  introduced a gradient discontinuity and visible kinks in the trajectory; the
  continuous exponential target replaced it.
- **Attention diversity.** The anatomy embedding is produced by pooling spatial
  features with several attention heads. Without a constraint the heads converge
  on the same map and the extra capacity is wasted.
- **Anatomy classification on e_a.** An explicit, measurable decode of the
  anatomy signal.
- **Dose regression on e_d.** An explicit, measurable decode of the dose signal.
- **Adversarial dose confusion.** §2.2.
- **Embedding norm regularisation.** Keeps e_d near unit norm so that downstream
  cosine comparisons are well conditioned.

### 2.4 Representation collapse, and the term added to prevent it

A trained checkpoint was found with an e_a whose per-dimension standard
deviation across patients was **4.1 × 10⁻⁴** against a mean magnitude of 0.066,
and whose cosine separation between abdomen and chest was **exactly 0.0000**. The
embedding was a constant.

It collapsed *despite* three of the seven terms acting on it, because none of
them penalises collapse directly:

- contrastive learning on two classes is satisfiable by an arbitrarily thin
  margin, so the loss can be driven low while every embedding sits in a tiny cone;
- the diversity term constrains the attention heads against *each other*, which
  does nothing to prevent all of them converging on one input-independent map;
- the norm regulariser fixes the length of the vectors, and a sphere can hold
  every point in one small patch.

An eighth term was added: a variance penalty that pushes back any embedding
dimension whose standard deviation across the batch falls below the value
expected of an isotropic embedding. Retraining with it, e_a reached the full
isotropic spread and anatomy separation reached 100%.

### 2.5 Silent failure, and the instrumentation that prevents it

An earlier pretraining run had a dose loss that was **flat across 23 epochs** —
0.0933 at the first step with the learning rate still at warm-up, 0.072–0.105 by
the end. It shipped, and the resulting embeddings were used downstream.

It went unnoticed because the per-term losses were accumulated every step and
never printed; only the total was logged, and the total was dominated by terms
that *were* converging. The stage now prints every term per epoch, plus the
embedding spread as an explicit collapse indicator.

The lesson generalises: a training run that reports a healthy aggregate can
contain an objective that is doing nothing at all.

### 2.6 The window, and a mismatch that made a working encoder look broken

CT images are windowed before being shown to a network — a linear map from a
Hounsfield range onto the unit interval. Pretraining uses a **soft-tissue window**
(centre 40 HU, width 400) because that is the diagnostic range for the anatomy of
interest. The translation model uses a much wider window (centre −500, width
3000) because it must reconstruct the full range including lung parenchyma and
air.

The conditioner was handing the encoder images in the *translation* window. The
same checkpoint, on the same images, reads:

| window | dose prediction error | correlation |
|---|---|---|
| translation window (−500 / 3000) | 47.7% | +0.36 |
| pretraining window (40 / 400) | **4.3%** | **+0.988** |

The dose embedding was never broken. It was being shown images unlike anything
it had seen in training. Because the wide window is invertible back to Hounsfield
units and the soft-tissue range sits entirely inside it, the conditioner can
recover the encoder's window exactly — verified lossless to within 0.000
percentage points.

The general lesson: when a pretrained component appears to produce garbage,
suspect the input distribution before the component.

---

## 3. Stage 3 — The dose-flow translation model

### 3.1 Flow matching over dose rather than time

Generative flow-matching models learn a velocity field that transports one
distribution to another along an artificial time axis. This project replaces
that artificial axis with a **physically meaningful one**: dose.

The model learns

> v(x, d_source → d_target, conditioning)

the rate of change of the image with respect to dose. Integrating that field from
a source dose to a target dose produces the translated image. The dose axis is
not invented for the purpose of sampling — it is the quantity the problem is
actually about, and it is available as a label.

### 3.2 The supervision target, and why it is the global secant

At each step a source and target dose are drawn, and both images are constructed.
Rather than supervising the model only at the source, a point is sampled **along
the straight line between the two images**, at the matching intermediate dose,
and the model is asked for the velocity from there to the endpoint.

The supervision target is the **global secant** — the straight-line rate from
source to target, not the local rate at the sampled point. Two consequences:

- a single Euler step of the correct size is exact for a perfectly fitted model,
  so the model is not forced into many-step integration;
- the model is trained not only on the sampled pair but on every intermediate
  state between them, which is what allows it to serve arbitrary dose pairs at
  inference.

The linear path is a modelling choice, not an approximation of something else:
the line *is* the trajectory the model is being taught to follow.

### 3.3 A scale trap in the velocity target

Velocity is a rate — a difference divided by a dose gap — so its magnitude grows
without bound as the gap shrinks. On a fixed twenty-point grid the smallest gap
was 5 percentage points and this was tolerable. Under continuous dose sampling
the gap ranges over roughly 0.025 to 0.95, so the squared target spans a factor
of about 1400.

Observed directly: across two consecutive logged steps the velocity term moved
from six times *smaller* than every other loss combined to thirteen times
*larger*, purely on which dose gaps happened to be drawn. The gradient budget was
being allocated by chance.

The fix scores the error weighted by the dose gap, which is scale-free in the gap
and equals the predicted-endpoint error the metric actually cares about. After
it, the term stayed within a six-fold band across the run instead of a
hundred-and-thirty-fold one.

### 3.4 Where the image losses are evaluated

The point sampled along the path already contains a fraction of the true target —
on average half of it. Scoring image fidelity there optimises an easier problem
than the one solved at inference, which always starts from the real source.

Image losses are therefore evaluated on a genuine source-to-target step, and the
sampled intermediate point is left to supervise the velocity field alone.

### 3.5 Dose sampling

Every sample draws its own dose pair; there is no grid.

- The source dose is uniform across the usable range, so no dose is favoured.
- The target is the full-dose level with fixed probability, because that is what
  inference overwhelmingly asks for. Uniform pair sampling over a stored grid put
  only about 19% of pairs at a full-dose target, and roughly 0.3% on the
  lowest-to-full transition specifically.
- A share of pairs run **downward**, from high dose to low. The objective is
  arbitrary-to-arbitrary; a sampler that only ever moves upward cannot support a
  downward request at inference.
- An intermediate dose is drawn between the two where the gap permits, supporting
  the consistency term.

### 3.6 A sign bug that only a symmetric sampler could expose

The dose gap was floored away from zero to prevent a degenerate near-zero gap
from amplifying the velocity target. The floor clamped the gap to be **positive**.

While the sampler only ever drew upward transitions this was invisible. The
moment downward pairs were introduced, a negative gap would be turned into a tiny
positive one — moving the image the wrong way along the dose axis. Six code paths
carried the same clamp.

The floor now bounds the *magnitude* and preserves the sign, and the inference
schedule walks the dose grid in descending order for a downward request. Making
one correction is what exposed the other.

### 3.7 Conditioning

The velocity network is a U-Net whose every block is modulated by a single fused
conditioning vector, built from four sources:

- the dose scalars — source, target, and their difference;
- the anatomy embedding;
- the dose embedding of the source;
- the dose embedding of the target.

State-space blocks between the convolutional stages supply long-range spatial
context using the anatomy embedding as a context token.

### 3.8 Conditioning that was structurally present but informationally inert

Measured on a trained checkpoint, the four conditioning terms contributed
comparable *magnitude* — the embeddings accounted for about 73% of the fused
vector, so they were plainly not being ignored. But their *variance* told a
different story:

| term | variation relative to its own magnitude |
|---|---|
| dose scalars | 14.1% |
| anatomy embedding | **1.8%** |
| dose embeddings | 5.6% / 8.1% |

The anatomy term changed by under 2% between an abdominal and a chest slice. It
was acting as a large learned **bias**, not as information.

The cause is geometric rather than informational. Every embedding sat at cosine
similarity of about 0.99 to every other, because a large component is shared by
all inputs and swamps the part that varies. The anatomy signal was genuinely
present — nearest-centroid separation of abdomen from chest was perfect — but it
was 0.4% of the embedding.

Removing the shared component before the projection raises anatomy separation
from +0.004 to +0.527, a hundred-and-twenty-nine-fold amplification, and the
projection's output variance rises by a factor of sixty-two.

### 3.9 The target embedding problem, and a parametric solution

Inference asks for the image at a target dose. The conditioning wants the dose
embedding *of that target* — but the target image does not exist yet; producing
it is the entire task. The embedding must come from somewhere else.

The inherited solution stored a running average of observed embeddings per
(anatomy, dose-bin) and looked up or interpolated between bins. Three problems
follow from tabulating rather than fitting:

- the quality of a bin depends on how many training samples happened to land in
  it;
- the storage is shaped by the configured dose grid, which couples checkpoint
  layout to a configuration value;
- an off-grid dose can only be served by interpolating between stored bins.

It is replaced by a small network that **fits** the curve: the scalar dose is
lifted into a Fourier feature basis, concatenated with a learned anatomy code,
and mapped to an embedding. Nothing is stored, every dose in the continuous range
is served by the same weights, and the whole thing is differentiable.

The Fourier lift is not decoration. A plain network is biased toward smooth
low-frequency fits, and the dose-to-noise relationship varies far faster near 5%
dose than near 100%; the frequency basis lets it resolve that.

It is trained by distillation against the real embeddings of images the pipeline
is already encoding each step, so it costs no additional forward passes.

**The known limitation** is behaviour outside the trained dose range. The stored
table raised an error for an out-of-range query — wrong, but detectably wrong.
The parametric field returns a plausible, finite, unconstrained answer instead,
and the periodicity of the Fourier basis means extrapolation can wrap around.
Queries should be confined to the trained range, or explicitly guarded.

### 3.10 The state-space blocks were doing nothing

The architecture places state-space blocks between convolutional stages. In every
checkpoint this project produced before the correction, those blocks computed
**nothing**.

The compiled kernel they depend on was built against a much older version of the
tensor library. Such extensions are binding-compatible only with the version they
were compiled against, so the import always failed. The failure was caught and
the code fell through to a path whose warning described it as a slower
pure-software implementation. It was not. The forward pass returned its input
unchanged, and the backward pass returned **no gradient at all** for every
state-space parameter — 780,800 weights, about 10.5% of the network, frozen at
their initial values for the entire history of the project.

Three further problems surfaced in fixing it:

- **The reference implementation ships with its numerical stabiliser disabled.**
  The closed form divides by a cumulative product that decays without bound.
  Without the stabiliser the forward pass stays finite while the *backward*
  returns undefined values — silent corruption, which is worse than no gradient
  because it looks like training.
- **The safe chunk length is data-dependent.** The computation is processed in
  chunks to bound the exponent range, and the usable chunk length depends on the
  decay rate. The state dimension doubles at each resolution of the network, so
  the decay per step varies eightfold between the shallowest and deepest blocks.
  A single fixed chunk length cannot serve both; it is now derived from the
  tensors against an explicit numerical budget.
- **The kernel's module name did not match what the code imported**, so a
  correctly built kernel would have gone on looking absent.

The corrected software path and the compiled kernel agree to about 1 × 10⁻⁵.
The kernel is not optional in practice: at the sequence lengths the network
actually produces, the safe chunk length collapses to a handful of steps and the
software path runs thousands of sequential iterations, measuring three to four
orders of magnitude slower.

**Consequence for interpretation:** every result predating this correction
describes a different architecture from the one the code appears to define.

### 3.11 The objective

| term | role |
|---|---|
| velocity | flow matching; the model learns the dose-derivative field |
| absolute error | pixel fidelity |
| squared error | the quantity the reported metric is a transform of |
| structural similarity | perceptual/structural fidelity |
| consistency | a two-step traversal through an intermediate dose must agree with the direct one, so the field composes |
| dose-field distillation | fits the parametric embedding curve to the real encoder |

Several embedding-space terms available in the code are set to zero. This is
empirical: a run with them enabled scored roughly 4–5 dB *worse* on every dose
pair than the same configuration with them off, while its trajectory-direction
term sat saturated at its floor contributing no gradient and its manifold term
showed no downward trend across 170,000 steps. They consumed gradient budget
without earning it.

### 3.12 A trap in the choice of error measure

The reported metric is a **mean over slices of a logarithmic transform** of the
error. The training objective is a **mean of the error itself**. These are not
interchangeable when slice difficulty varies as widely as it does here — roughly
18 dB for low-dose chest to 63 dB for high-dose abdomen, a factor of about 30,000
in squared error.

A mean-squared-error objective is therefore set almost entirely by the hardest
slices and is nearly blind to the easiest. A model trained on it correctly learns
to trade clean slices away for gains on noisy ones — which is what the loss asked
for, and is visible in the result: a checkpoint that improved low-dose slices
substantially while scoring *below the do-nothing baseline* on several high-dose
groups.

Two difficulty-equalising alternatives are implemented. Both are off by default,
because the effect turned out to be worth only about 0.13 dB overall and longer
training recovered most of it. The reasoning is retained because the trap is
general and the diagnosis is not obvious from the loss curve.

### 3.13 Inference

Prediction integrates the velocity field from source to target. Because the
training target is the global secant, a single step is in principle exact — but
measured, walking the intermediate dose grid beats a single step by **1.7 dB**.
The intermediate steps supply intermediate conditioning embeddings, which the
single jump does not get. The schedule is configurable; the multi-step default
stands on that measurement, not on theory.

---

## 4. Evaluation

### 4.1 What makes an evaluation trustworthy here

Four properties, each of which was absent at some point and each of which
changed the reported numbers:

**Held-out patients.** The predecessor evaluated on patients present in the
training set (§1.11).

**The same simulator for training and evaluation.** Otherwise the model is
measured out of distribution (§1.1).

**A standard similarity metric.** The inherited implementation reduced the whole
image to a single mean, variance and covariance. That global variant saturates —
it read 0.9995 where the standard windowed metric read 0.916 on the same
predictions. The windowed implementation now agrees with the reference library to
about 3 × 10⁻⁶, after also matching its border handling.

**A do-nothing baseline on every row.** Returning the source image unchanged is a
legitimate strategy, and its score varies enormously with source dose. Without it
printed alongside, a high absolute number conceals whether the model contributed
anything — and in one case concealed that above roughly 63% source dose the model
was *worse than doing nothing*.

### 4.2 The protocols

Two conditioning protocols isolate the parametric dose field's contribution:

- **oracle** — the target embedding is computed from the real target image. Not
  available in deployment; an upper bound.
- **field** — the target embedding comes from the parametric curve. What
  deployment can actually do.

The gap between them is the cost of not having the target image.

Both noise variants (§1.7) are scored, since their difference isolates how much
of a score comes from the shared-realisation artefact rather than from denoising.

### 4.3 Dose coverage

Evaluation doses are deliberately **off the training grid** — none is a multiple
of five — so every one is an interpolation rather than a memorised level. One dose
sits below the training floor as an explicit extrapolation probe and is reported
separately.

Both the dominant task (arbitrary dose → full dose) and the full
arbitrary-to-arbitrary matrix are scored. Intermediate targets carry a caveat: a
target below full dose is a *noisy* image, so the best an error-minimising model
can output is the conditional mean, which is smoother than the target it is
compared against. Those rows read lower by construction, and the do-nothing
baseline on each row is the honest comparator.

---

## 5. Corrections log

Defects found and fixed, in the order they were discovered. Each was invisible in
the training loss.

| # | defect | consequence |
|---|---|---|
| 1 | Training and evaluation used different simulators | Model measured out of distribution; 2.7× noise disagreement at 66% dose |
| 2 | Evaluation patients present in the training set | Reported generalisation was partly memorisation (abdomen only; chest was clean) |
| 3 | Similarity metric was a saturating global variant | 0.9995 reported where the standard metric reads 0.916 |
| 4 | No do-nothing baseline reported | Concealed that the model was worse than the source above ~63% dose |
| 5 | Image losses scored on a point containing part of the answer | Optimised an easier problem than inference solves |
| 6 | Velocity target scaled as the inverse dose gap | Gradient budget allocated by which gaps were drawn; ~1400× span |
| 7 | Chest dose mislabelled as 25% instead of 10% | Whole fitted curve distorted, worst at high dose; 11 patients also missing |
| 8 | Amplitude normalised by the interpolated anchor, not the tabulated one | Every abdomen amplitude ~15% too high |
| 9 | Conditioner fed the encoder the wrong window | Dose prediction error 47.7% instead of 4.3% |
| 10 | Anatomy embedding collapsed to a constant | Conditioning carried no anatomy despite three terms acting on it |
| 11 | Per-term losses computed and never printed | A dose objective sat flat for 23 epochs unnoticed |
| 12 | Embeddings entered the network without decorrelation | Conditioning acted as a bias; 1.8% variation between anatomies |
| 13 | State-space core returned its input; no gradient | 10.5% of the network frozen at initialisation in every checkpoint |
| 14 | Reference scan's stabiliser disabled upstream | Finite forward, undefined backward — silent corruption |
| 15 | Dose gap floored to be positive | Downward transitions would move the image the wrong way |
| 16 | Distillation term omitted from the total | The parametric dose field would have received no gradient at all |

### 5.1 What the pattern suggests

Every one of these produced a plausible loss curve. Several produced *good*
numbers. The ones that survived longest were those where a component silently
degraded to a no-op — a returned input, an unprinted metric, a term missing from
a sum — rather than raising an error.

Two habits caught most of them:

- **Check that an aggregate decomposes.** A total loss that matches the sum of
  its parts *excluding* one term is how the missing distillation term was found,
  and it looked entirely healthy otherwise.
- **Measure the component, not the code.** Reading an implementation established
  what it was *supposed* to do; probing a trained checkpoint established what it
  did. Several confident readings of the code were wrong, and in every case the
  measurement settled it.

---

## 6. Summary

Two acquisitions per patient are turned into a continuous dose axis by noise
insertion, calibrated against the acquisitions themselves, with the anchor dose
set per anatomy because chest and abdomen are acquired at different fractions of
routine dose. Every dose is synthesised at load time rather than stored, which
makes dose continuous and lets the noise realisation be drawn independently
where genuine denoising is wanted.

Two representations are pretrained on that axis with frozen backbones and small
heads: an anatomy embedding made dose-invariant by adversarial confusion, and a
dose embedding shaped to trace a smooth trajectory. Both are protected against
representational collapse by an explicit variance constraint, after a version
without one collapsed to a constant.

Those representations condition a velocity network trained by flow matching over
dose. It learns the derivative of the image with respect to dose, supervised
against the straight-line rate between a source and target constructed at
continuously sampled doses in either direction. A parametric curve supplies the
target embedding at inference, where the target image does not yet exist.

Evaluation is on held-out patients, at off-grid doses, against the identical
simulator used for training, with a standard similarity metric and the
do-nothing baseline printed on every row.
