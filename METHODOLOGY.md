# Complete Methodology: Data Simulation → Pretraining → Fine-Tuning

This is the single end-to-end reference for the whole system in this repository. It ties together three pipeline stages that on disk are three separate scripts, and explains how the output of each stage becomes the input of the next.

```text
STAGE 1                STAGE 2                  STAGE 3
Data Simulation    →   Pretraining          →   Fine-Tuning (active model)
simulation_overall_dataset.py      pretrain.py               medsem-dose-trajectory.py
                                                  + src/dose_trajectory_*.py

real HDCT (100%)        e_a (anatomy, 256-d)      DoseConditionedUNet
+ real LDCT (25%)        e_d (dose, 1024-d)        learns:
   ↓ physics noise        learned from the          low-dose CT
   model calibrated       simulated dose ladder      → higher-dose CT
   per-patient                                       conditioned on
   ↓                                                  (e_a, e_d_source, e_d_target)
19 synthetic dose
levels per slice
(5%...95%) + 100%
   ↓
.npy dose ladder
on disk, organized
as anatomy/patient/dose%/slice.npy
```

Two companion documents already exist with exhaustive line-by-line detail and Mermaid diagrams for stages 2 and 3:

- [`pretrain_explained.md`](../pretrain_explained.md) — Stage 2 internals (loss math, schedules, dataset balancing)
- [`DETAILED_ARCHITECTURE.md`](DETAILED_ARCHITECTURE.md) — Stage 3 internals (U-Net, pipeline, trainer, every Mermaid flow)

This document is the connective narrative: what problem each stage solves, what physically/statistically happens to the data, and how the artifacts (checkpoints, `.npy` files) flow from one stage to the next. Where a topic is covered exhaustively elsewhere, this document summarizes it and points to the section rather than duplicating hundreds of lines of diagrams.

---

## 0. The Clinical Problem And The Data

Source data is the **Mayo Clinic 2020 Low-Dose CT Grand Challenge** dataset, organized on disk (outside this repo, at `/DATA/grp9/Mayo_2020/`) as:

```text
HDCT/{patient_id}/*.dcm      # full-dose ("normal-dose") DICOM slices
LDCT/{patient_id}/*.dcm      # real acquired 25% low-dose DICOM slices
```

Patient IDs starting with `C` are chest/lung cases; `L` are abdomen cases (this convention is hard-coded in `discover_patients_by_anatomy()`).

Real paired data only exists at **two** dose levels per patient: 100% (HDCT) and 25% (LDCT). Clinically, you cannot re-scan a patient at 5%, 10%, 50%, 80%, etc. — that radiation dose was never delivered. So a dense dose ladder (5%, 10%, ..., 95%, 100%) needed to be **simulated** from the two real anchors before any dose-conditioned model could be trained or evaluated across many dose levels. That simulation is Stage 1.

---

## 1. Stage 1 — Data Simulation (`simulation_code/simulation_overall_dataset.py`)

### 1.1 Goal

Turn each patient's **one real HDCT volume + one real LDCT (25%) volume** into a full **19-level synthetic dose ladder** (5%, 10%, 15%, ..., 95%, plus the 100% anchor itself), per slice, saved as `.npy` arrays in Hounsfield Units (HU). This synthetic ladder is what both Stage 2 (pretraining) and Stage 3 (fine-tuning) actually train on — the dataset's `DOSE_MAP` / `available_doses` machinery in later stages just consumes these folders as if they were real acquisitions.

### 1.2 Why image-domain noise injection, not a sinogram simulator

The script's docstring explicitly records the design decision and the reason: an ASTRA forward/back-projection roundtrip (simulate→reconstruct) was tried first and rejected because:

- Roundtrip PSNR (projecting and reconstructing with **zero** added noise) was only ≈30.8 dB — i.e. ASTRA's own discretization error (~116 HU) was larger than the actual scanner noise it was trying to add, swamping the signal.
- Real LDCT noise σ ≈ 15 HU; ASTRA's simulated noise came out ≈153 HU (10× too large).
- A projector cannot reproduce scanner-specific noise *texture* (ring artifacts, detector correlation patterns).

So the method instead **adds calibrated noise directly to the real HDCT image**, using noise statistics and noise *texture* both measured from real data. This is the same family of method used in RED-CNN-style low-dose CT simulation literature (Chen et al. 2017; Wolterink et al. 2017; Shan et al. 2018), with an added two-component physical noise model (McCollough et al. 2009; Zabic et al. 2013) and ICRU-87-style Noise Power Spectrum validation.

### 1.3 The physics: two-component noise model

CT noise is modeled as the sum of two independent variance contributions:

```text
σ²_total(dose) = σ²_quantum(dose) + σ²_electronic
              = K_quantum / dose   + σ²_electronic      (σ_electronic is constant)
```

- **Quantum noise** — photon-counting (Poisson) noise. Its variance is inversely proportional to dose: halve the dose, double the quantum noise variance. This dominates at low dose.
- **Electronic noise** — scanner detector/readout floor noise. Independent of dose; the constant that prevents noise from going to zero as dose increases.

Both terms are **calibrated per patient, per anatomy** from the one pair of real images available (HDCT vs. real LDCT-25%):

```text
sigma_elec_base = clip(0.12 × σ_total_measured_at_25%,  anatomy_prior_min, anatomy_prior_max)
sigma_electronic = sigma_elec_base × ELECTRONIC_NOISE_SCALE   (= 0.5)

K_quantum = (σ_total_measured_at_25%² − σ_electronic²) × 0.25
```

Anatomy-specific electronic-noise priors reflect real physics: chest/lung scans see more electronic noise because of high-contrast air–tissue interfaces (Kalender 2011), while abdomen scans are smoother and more quantum-dominated (Hsieh 2009):

```text
lungs:    σ_electronic prior ∈ [3.0, 5.0] HU
abdomen:  σ_electronic prior ∈ [1.5, 3.5] HU
```

After calibration, the noise at *any* dose can be predicted:

```text
σ_quantum(d)   = sqrt(K_quantum / d) × quantum_scale
σ_electronic   = constant × electronic_scale
σ_total(d)     = sqrt(σ_quantum(d)² + σ_electronic²)
```

A binary-search **tuning step** (`tune_to_reference_slice`) then refines `quantum_scale` per patient so that the simulated noise std at the real 25% anchor matches the *actual* measured 25% noise std as closely as possible (maximizing PSNR between simulated-25% and real-25%), followed by a small local grid refinement.

### 1.4 Noise texture synthesis (not just i.i.d. Gaussian)

Rather than drawing pure white Gaussian noise (which would have the wrong spatial frequency content / no ring artifacts), the quantum component is synthesized by:

1. Taking the real **difference image** `real_LDCT − HDCT` for some slice of that same patient (this is the true noise field the scanner actually produced).
2. Normalizing it to zero-mean, unit-std.
3. Rescaling it to the *target* σ_quantum for the dose being simulated.

This preserves the scanner's actual spatial noise correlation structure (texture, ring patterns, frequency content) — something a synthetic noise generator cannot replicate. The electronic component is separately synthesized as Gaussian noise passed through an anatomy-specific blur kernel (anisotropic blur for chest = rib-direction correlation; isotropic blur for abdomen = uniform tissue), then renormalized to its target σ_electronic. The two independent noise fields are summed (variances add because they're uncorrelated):

```text
sim(dose) = HDCT + taper(dose) × ( noise_quantum(σ_quantum(dose)) + noise_electronic(σ_electronic) )
```

### 1.5 Anchor handling (why PSNR is finite, not infinite, at 25% and 100%)

Two special cases avoid a model artifact where "predicting the real anchor exactly" trivially gives infinite PSNR (which would be unrealistic and would let downstream models cheat):

- **At dose == 0.25 (the real LDCT anchor):** the simulated image is the *real* LDCT image plus a tiny deterministic sub-HU "scanner-floor jitter" (σ < 0.5 HU, seeded reproducibly per patient/slice/dose so it's deterministic, not random noise each run).
- **At dose == 1.00 (the HDCT anchor):** similarly, a tiny jitter is added, but it's specifically restricted to pixel locations *outside* the clinical soft-tissue CT display window (`WL=40, WW=400` HU) used later by the dose-embedding network — so the perturbation is invisible to the e_d embedding extractor but still prevents an exact-identity image (finite, ~80–90 dB PSNR rather than `inf`).

### 1.6 Smooth taper above the real anchor dose

Above the real 25% anchor and approaching 100%, injected noise is smoothly tapered toward zero rather than cut off abruptly:

```text
taper(dose) = clip((1 - dose) / (1 - 0.25), 0, 1) ^ HIGH_DOSE_TAPER_POWER[anatomy]

HIGH_DOSE_TAPER_POWER = { lungs: 2.00, abdomen: 0.70 }
```

Lungs use a steeper taper power (noise vanishes faster as dose increases) because their real scanner-difference field is large; abdomen uses a gentler taper because its noise embeddings already sit close to the HDCT manifold even at moderate doses.

### 1.7 Output and validation

For every patient × every slice × 20 dose values (`5%, 10%, ..., 95%, 100%`), a `.npy` HU array is written to:

```text
/DATA/grp9/Mayo_2020/LDCT_Simulated_Correct/{anatomy}/{patient_id}/{dose}%/slice_{i:04d}.npy
```

This exact `anatomy/patient/dose%/slice.npy` layout is what both `CTAnatomyDataset` (Stage 2 pretraining) and `DoseTrajectoryDataset` (Stage 3 fine-tuning) scan directly.

A full validation suite is run per-patient against the real LDCT-25% reference (not just visual inspection):

| Validation | What it checks |
|---|---|
| First-order stats (mean, std, skew, kurtosis) | Simulated noise distribution shape matches real noise |
| PSNR / SSIM / RMSE / MAE / NRMSE | Pixel-level fidelity, sim-vs-real and sim-vs-HDCT |
| Noise Power Spectrum (NPS), 2D + radial (ICRU Report 87 method) | Spatial-frequency content matches real scanner noise, not just variance |
| Kolmogorov–Smirnov + chi-square tests | Statistical distribution match (not just first two moments) |
| Bland–Altman | Systematic bias vs. real noise across the HU range |
| e_a / e_d embedding PCA (uses the **frozen, already-pretrained** Stage 2 checkpoint) | Confirms simulated dose levels fall on a smooth, anatomy-consistent trajectory in embedding space, with no discontinuous jump at 100% |

Note the chain dependency here: the final embedding-PCA validation step (`run_final_embedding_pca`) is run *after* Stage 2 pretraining exists, loading `pretrain_best_ep*.pth` purely to sanity-check the simulation — it does not train anything. This is also where the inverse coupling is visible: Stage 1 calibration choices (taper power, anchor jitter, ANCHOR_JITTER_SIGMA) were iteratively tuned by looking at how the simulated dose ladder behaves in the Stage 2 e_d embedding space, ensuring there is no artificial discontinuity at 100% dose (see §1.8).

### 1.8 Why this matters downstream — the "100% discontinuity" problem

If the 100% (HDCT) images were fed to the pretraining ViT completely noise-free while every other dose (5–95%) carried simulated noise, the ViT backbone would place 100%-dose images on a qualitatively different feature manifold than the noisy ones — a discontinuous jump in `e_d` space rather than the smooth dose continuum the whole system depends on. Stage 1's anchor jitter at 100% (§1.5) and Stage 2's matching "epsilon noise bridge" (§2, "DOSE FIX 3" below) are two sides of the same fix, applied at different stages, so that 100% dose is treated as the **continuous limit** of the noisy spectrum rather than a categorically different input type.

---

## 2. Stage 2 — Pretraining (`pretrain.py`)

### 2.1 Goal

Before any denoising/dose-translation model is trained, two reusable embedding spaces are learned from the simulated dose ladder produced in Stage 1:

| Embedding | Symbol | Dim | Backbone | Captures |
|---|---|---|---|---|
| Anatomy embedding | `e_a` | 256 | Frozen MedSAM ViT-B image encoder → trainable attention pool | *What body region* (chest vs. abdomen), invariant to dose/noise |
| Dose embedding | `e_d` | 1024 | Frozen ViT-B/16 (timm) → trainable head | *How noisy* the image is, ordered continuously along the dose axis |

These two embeddings are the **conditioning signal** that the Stage 3 model will use to know which anatomy it's reconstructing and to navigate from a source dose level toward a target dose level. Critically, both backbones (MedSAM, ViT-B/16) stay **frozen** — only small new heads on top are trained. This keeps Stage 2 cheap and keeps the embedding space anchored to general-purpose, already-robust visual features rather than overfitting from scratch on a relatively small CT dataset.

### 2.2 Architecture

```text
CT slice (B,1,512,512), windowed to [0,255] via WL=40/WW=400
   │
   ├─→ FrozenMedSAMEncoder (frozen, ~91M params)  → (B,256,64,64) spatial features
   │        └─→ MultiHeadSpatialPool (trainable, ~264K params)
   │                4 attention heads pool the spatial map → e_a (B,256)
   │
   └─→ Frozen ViT-B/16 backbone (frozen, ~86M params) → (B,768) CLS token
            └─→ Head1: Linear(768→1024→1024) (trainable, ~1.6M params) → e_d (B,1024)
```

`MultiHeadSpatialPool` mechanics: a `1×1` conv produces 4 spatial attention maps over the MedSAM feature map, softmax-normalized per head; each head does a weighted (attention-pooled) sum over spatial positions; the 4 pooled 256-d vectors are concatenated (1024-d) and projected + layer-normed down to the 256-d `e_a`.

### 2.3 Supervision — seven loss terms

There is no ground-truth "anatomy label" or "dose label" beyond what is structurally known (which folder/patient a slice came from), so the embeddings are shaped by a combination of contrastive, regression, classification, and adversarial objectives:

```text
L_total = L_contrastive                      (anatomy clustering on e_a)
        + λ_c(step) × L_consistency          (dose ordering on e_d, λ_c warms 0.05→0.30)
        + 0.5 × L_diversity                  (4 attention heads must specialize)
        + 0.5 × L_auxiliary                  (explicit anatomy classifier on e_a)
        + 1.0 × L_dose                       (explicit dose regressor on e_d)
        + 0.3 × L_confusion                  (adversarial: strip dose info out of e_a)
        + 0.1 × L_ed_reg                     (keep e_d near unit norm)
```

Brief intuition for each (full math derivation is in [`pretrain_explained.md`](../pretrain_explained.md) §3):

- **`L_contrastive`** (supervised contrastive, τ=0.07): pulls `e_a` of same-anatomy slices together, pushes different-anatomy slices apart — this is the primary anatomy signal.
- **`L_consistency`**: builds a target similarity matrix where same-dose pairs should have `e_d` cosine similarity ≈1 and far-dose pairs ≈0, using a smooth exponential target `exp(-5×|dose_i - dose_j|)` (not a hard threshold — an earlier binary same/different split caused sharp gradient discontinuities and 107° trajectory kinks in PCA space; this is documented as "DOSE FIX 2"). Cross-anatomy pairs get the target scaled by 0.6 (weaker signal).
- **`L_diversity`**: penalizes pairs of the 4 attention heads whose attention maps are too similar (cosine sim > 0.1), forcing each head to specialize spatially.
- **`L_auxiliary`**: a small classifier head decodes `e_a` → {chest, abdomen} directly, giving an explicit, measurable anatomy signal beyond the implicit contrastive pull.
- **`L_dose`**: a small regressor head decodes `e_d` → dose fraction directly (MSE against the known simulated dose label, e.g. 0.05, 0.50, 1.00), giving `e_d` an explicit ordinal dose axis.
- **`L_confusion`**: a Gradient-Reversal-Layer (GRL) adversarial probe tries to predict dose *from `e_a`*; because the GRL negates gradients flowing back into `e_a`, this actively pushes anatomy-space toward being dose-invariant (same patient at 5% and 100% dose should have near-identical `e_a`).
- **`L_ed_reg`**: soft penalty keeping `‖e_d‖₂` near 1 for numerically stable cosine-similarity computations downstream.

### 2.4 Training details worth knowing for downstream interpretation

- **Two-tier learning rate**: the new heads (pool, classifiers, regressor) train at `2e-4`; the ViT `head1` trains 10× slower (`2e-5`) since it sits closer to the frozen backbone's existing feature space.
- **WarmupCosine LR schedule** over the whole run; gradient accumulation (`accum_steps=2`) to simulate a larger effective batch; gradient clipping at `max_norm=1.0` (especially important given the GRL injects large reversed gradients into `e_a`).
- **`λ_c` (consistency loss weight) warmup**: ramps quadratically from 0.05 to 0.30 over the first 30% of training, so the dose structure in `e_d` is imposed gradually, after the anatomy structure in `e_a` has already started forming. An earlier bug ("DOSE FIX 4") had the step counter never passed into this schedule, silently freezing `λ_c` at 0.05 for the whole run.
- **Epsilon noise bridge ("DOSE FIX 3")**: during training only, images labeled dose ≥0.98 (the 100% anchor) get an imperceptible Gaussian perturbation (σ≈1.5 in [0,255] pixel space, ≈0.6% of dynamic range) before entering the ViT, specifically to prevent the backbone from treating "perfectly clean" HDCT as a categorically different input distribution from the noisy dose ladder — see §1.8 above for why this matters. This perturbation is disabled at inference.
- **`CTAnatomyDataset`** reads exactly the `anatomy/patient/dose%/slice.npy` tree that Stage 1 wrote, balancing the chest/abdomen counts so the contrastive loss always has same-anatomy positives in a batch, and using `DOSE_MAP` (5%, 10%, ..., 95%, 100%, plus the `HDCT_npy` legacy alias) to assign each slice its ground-truth dose fraction label.
- **Validation metrics per epoch**: `val_loss`, `anatomy_acc` (decodability of `e_a`), `dose_MAE` (decodability of `e_d`), `avg_head_sim` (attention head diversity). Best checkpoint saved on `val_loss` improvement, e.g. `pretrain_best_ep005.pth`.

### 2.5 What gets carried into Stage 3

Each checkpoint stores `attn_pool`, `medclip_head1`, plus the auxiliary/adversarial heads and optimizer/scaler state. Only **two** of those state dicts matter downstream — `attn_pool` (→ produces `e_a`) and `medclip_head1` (→ produces `e_d`). Stage 3's `DAPretrainedConditioner` (`src/da_pretrained.py`) loads exactly these two, wraps them around the same frozen MedSAM and ViT backbones, freezes everything, and reuses it purely as a feature extractor — no further training of the embedding space happens in Stage 3.

---

## 3. Stage 3 — Fine-Tuning: Dose-Trajectory Image Translation (`medsem-dose-trajectory.py`)

### 3.1 Goal

Train the actual image-to-image model: given a CT slice at some lower dose, predict the same anatomy/patient/slice at a *higher* dose, using the Stage 2 embeddings purely as frozen conditioning signals (not as something being learned anymore).

```text
same anatomy + same patient + same slice
lower-dose CT image  →  higher-dose CT image
```

This is **not** a diffusion/flow sampler with an iterative Euler integration loop — despite the script's name, training is a single direct forward pass per step (model → loss → backprop). The "flow"/"trajectory" terminology refers to the model's job of moving along the dose axis in embedding space (low dose → high dose), not to an SDE/ODE sampling procedure.

Full line-by-line detail, every class, and every Mermaid diagram for this stage is in [`DETAILED_ARCHITECTURE.md`](DETAILED_ARCHITECTURE.md). Below is the consolidated picture.

### 3.2 Data: real dose pairs only, never invented

`DoseTrajectoryDataset` (`data/dose_trajectory_dataset.py`) walks the **same** `anatomy/patient/dose_folder/slice.npy` tree that Stage 1 produced and Stage 2 consumed, groups slices by exact `(anatomy, patient, slice_name)`, and keeps a group only if at least two dose folders exist for that slice. For each training sample it then:

1. Picks a random real `source_dose` that has at least one higher real dose available for that same slice.
2. Picks a random real `target_dose` greater than `source_dose`.
3. Optionally picks a real `mid_dose` strictly between them, if a real dose folder exists there and `--available_doses` includes it.

This is an important distinction from Stage 1: Stage 1 *invented* the synthetic dose ladder physically (noise injection); Stage 3 only ever *samples* from whichever doses are listed in `--available_doses` and physically exist as folders — it never synthesizes a missing percentage on the fly. Images are normalized with a fixed CT window (`level=-500, width=3000`, i.e. HU [-2000, 1000] → [0, 1]) before entering the model — this is a wider window than Stage 2's clinical soft-tissue window, because the U-Net needs to see the full HU range it must reconstruct, not just the diagnostic display range.

### 3.3 Conditioning: reusing the frozen Stage 2 embeddings

For every source/target (and optional midpoint) image, the frozen `DAPretrainedConditioner` produces `(e_a, e_d)` exactly as in Stage 2 — same MedSAM+pool, same ViT+head1, loaded from the Stage 2 checkpoint and never updated again. Two encode modes exist:

- `_encode_no_grad`: used for the real source/target/midpoint images — no gradient needed since these are fixed inputs.
- `_encode_with_input_grad`: used for the model's *prediction* — gradients flow back from embedding-space losses, through the frozen conditioner (whose weights don't update), into the image pixels, and from there into the U-Net's parameters. This is how dose/anatomy/manifold/order losses can shape the generator even though the conditioner itself is frozen.

### 3.4 The model: `DoseConditionedUNet`

A FiLM + Mamba (state-space) conditioned U-Net (`src/dose_trajectory_backbone.py`, building blocks in `src/da_backbone.py` and `src/emamba2.py`):

- Inputs: source image pixels, `source_dose` scalar, `target_dose` scalar, source `e_a`, source `e_d`, target `e_d`.
- A fused condition vector is built once per forward pass: `dose_mlp([source_dose, target_dose, target_dose−source_dose]) + ea_mlp(e_a) + ed_source_mlp(e_d_source) + ed_target_mlp(e_d_target)`.
- That fused vector FiLM-modulates every ResNet block (`hidden = hidden*(1+scale) + shift`), and a Mamba (`SS2D`) block after each FiLM block adds wider spatial context using `e_a` as a context token.
- Default channel widths `32→32→64→128→256` (4 U-Net resolutions), output is either a learned residual added to the source image, or a direct prediction, depending on a CLI flag.

### 3.5 Losses — image fidelity + embedding-space shaping + temporal/dose smoothness

```text
total = λ_l1·L1 + λ_ssim·SSIM + λ_dose·dose + λ_consistency·consistency
      + λ_anatomy·anatomy + λ_manifold·manifold + λ_order·order + λ_smooth·smooth
```

- **`l1`, `ssim`**: direct pixel/structural fidelity against the real target-dose image — the primary reconstruction signal.
- **`dose`** = `1 − cos(prediction e_d, target e_d)`: pushes the predicted image's dose-appearance to match the real target dose's embedding.
- **`anatomy`** = `1 − cos(prediction e_a, source e_a)`: keeps anatomy identity fixed across the dose change — the model should denoise, not hallucinate a different body region.
- **`manifold`**: an `OnlineDoseManifoldBank` keeps a running, anatomy-conditioned EMA of dose-embedding centroids observed during training (real source/target embeddings); this loss penalizes prediction embeddings that drift away from the known anatomy-dose manifold, and also lets `predict()` *estimate* a target embedding by interpolation when no real target image is available at inference (separate from, and not to be confused with, Stage 1's dataset-level dose simulation — this interpolation happens purely in embedding space, at inference time, and creates no new training images).
- **`order`**: encourages `(prediction e_d − source e_d)` to point in the same direction as the real `(target e_d − source e_d)` — i.e. the predicted dose change should move the *right way* along the dose axis, not just *somewhere* plausible.
- **`consistency`** + **`smooth`** (active only when a real midpoint dose exists for that slice): compares a single direct `source→target` prediction against a two-step `source→midpoint→target` prediction (consistency), and checks that the embedding-space "velocity" `(midpoint e_d − source e_d)/(mid_dose − source_dose)` is close to the next segment's velocity (smoothness) — together these encourage the model's behavior across dose levels to be a smooth, composable trajectory rather than a set of independently-fit point predictions.

### 3.6 Training loop and evaluation

`DoseTrajectoryTrainer` (`src/dose_trajectory_trainer.py`) runs standard Adam optimization with AMP, periodic checkpointing (`checkpoints/{name}/sample/model-{milestone}.pt`) and 4-panel preview images (source / target / prediction / prediction-minus-source). Evaluation (`trainer.test()`, requires `--epoch`) uses **fixed, deterministic dose pairs** (`--eval_pairs`, e.g. `5-20,20-50,5-100`) rather than random sampling, supplies the real target image's `e_d` for prediction (so evaluation always has ground truth to condition on, unlike a pure inference scenario), and reports PSNR/SSIM/RMSE/L1 plus the same dose/anatomy/order cosine metrics used in training, aggregated per fixed pair.

---

## 4. End-To-End Artifact Flow

```text
Stage 1 (simulation_overall_dataset.py)
  real HDCT (.dcm) + real LDCT-25% (.dcm)
    → per-patient noise calibration (σ_quantum, σ_electronic)
    → 19-level synthetic dose ladder + 100% anchor, written as .npy
  writes: /DATA/.../LDCT_Simulated_Correct/{anatomy}/{patient}/{dose%}/slice_XXXX.npy

Stage 2 (pretrain.py)
  reads:  the same anatomy/patient/dose%/slice.npy tree
  trains: MultiHeadSpatialPool (→ e_a) and ViT Head1 (→ e_d), frozen backbones
  writes: pretrain_best_ep*.pth  { attn_pool, medclip_head1, ... }

Stage 3 (medsem-dose-trajectory.py)
  reads:  the same anatomy/patient/dose%/slice.npy tree (real dose pairs only)
  loads:  pretrain_best_ep*.pth → frozen DAPretrainedConditioner (e_a, e_d extractor)
  trains: DoseConditionedUNet (FiLM + Mamba), conditioned on (e_a, e_d_source, e_d_target)
  writes: checkpoints/{name}/sample/model-{milestone}.pt
```

---

## 5. File Map — Active Pipeline vs. Legacy/Unused Code

The repository contains more files than the active three-stage pipeline above uses. To avoid confusion when reading the codebase, here is what's actually wired up versus what's leftover/alternate code:

### Active (used by the three stages above)

| File | Stage | Role |
|---|---|---|
| `simulation_code/simulation_overall_dataset.py` | 1 | Physics-based dose-ladder simulation + validation |
| `pretrain.py` | 2 | `e_a`/`e_d` embedding pretraining; also exports `MultiHeadSpatialPool`, `FrozenViTWithTrainableHeads` reused by Stage 3 |
| `medsem-dose-trajectory.py` | 3 | Entry point, argument parsing, wiring |
| `data/dose_trajectory_dataset.py` | 3 | Real-dose-pair sampling |
| `data/transforms.py` | 2, 3 | CT windowing/normalization, spatial augmentation |
| `src/da_conditioning.py` | 3 | `ConditioningOutput`, `BaseConditioner`, `build_conditioner()` factory |
| `src/da_pretrained.py` | 3 | `DAPretrainedConditioner` — loads Stage 2 checkpoint, frozen |
| `src/dose_trajectory_backbone.py`, `src/da_backbone.py`, `src/emamba2.py` | 3 | `DoseConditionedUNet` and its FiLM/Mamba building blocks |
| `src/dose_trajectory_pipeline.py` | 3 | Forward pass, all losses, `OnlineDoseManifoldBank` |
| `src/dose_trajectory_trainer.py`, `src/pipeline_trainer.py`, `src/util.py` | 3 | Training loop, checkpointing, metrics, SSIM |

### Present but not part of the active pipeline

| File / folder | What it is | Why it's not active |
|---|---|---|
| `src/da_clip.py`, `src/DACLIP.py`, `src/model_clipiqa.py` | An alternate CLIP-IQA-based conditioner (`build_conditioner("clip", ...)`) | `build_conditioner` supports `"clip"` as an alternative to `"medsem"`, but `medsem-dose-trajectory.py` only ever calls it with `"medsem"`. A parallel/earlier conditioning approach, not deleted. |
| `src/daflow.py` | Flow/diffusion normalization helpers (`normalize_to_neg_one_to_one`, etc.) | Not imported by the active entry script; appears to be scaffolding from an earlier diffusion-style design that the direct-regression `DoseConditionedUNet` superseded. |
| `data/dose_dataset.py`, `data/mayo16_dataset.py`, `data/base_dataset.py`, `data/Utransform.py` | Earlier/alternate dataset loaders and an HU-normalization debugging script | Superseded by `data/dose_trajectory_dataset.py`; not imported by any active-stage file. `Utransform.py` is a standalone diagnostic tool for checking `.npy` HU scaling, run manually, not part of training. |
| `data/pdf_dataset.py`, `data/pdf_dataset_adapter.py` | Dataset classes used by the generic `PipelineTrainer` class in `src/pipeline_trainer.py` | `PipelineTrainer` is a more generic trainer class that exists alongside `DoseTrajectoryTrainer`, but the active entry script instantiates `DoseTrajectoryTrainer`, not `PipelineTrainer`. |
| `datasets/generation/*` (`celeba.py`, `ffhq.py`, `lsun.py`, `vision.py`, ...) | Generic natural-image dataset loaders (faces, scenes) | Unrelated to CT data; leftover from a general-purpose generative-modeling template this project was likely bootstrapped from. |
| `visualization_code/*.py` | Standalone plotting/analysis scripts (cluster viz, dose separability, embedding PCA) | Used manually for analysis/figures, not invoked during training or inference. |

---

## 6. One-Paragraph Summary

Two real acquisitions per patient (100% HDCT, 25% LDCT) are turned into a dense, physically-calibrated synthetic dose ladder (Stage 1), because clinical data alone never contains intermediate dose levels. That dose ladder is then used to pretrain two frozen-backbone, lightweight-head embedding spaces — an anatomy embedding `e_a` that is deliberately made dose-invariant via adversarial training, and a dose embedding `e_d` that is deliberately shaped to be continuous and ordinally meaningful across the dose axis (Stage 2). Finally, those frozen embeddings condition a FiLM+Mamba U-Net that is trained, using only real (simulated-but-saved) dose pairs, to translate a lower-dose CT slice into a higher-dose one, with losses that enforce pixel fidelity, correct movement along the dose axis in embedding space, anatomy preservation, and — when a real intermediate dose exists — consistency and smoothness across multi-step dose trajectories (Stage 3).
