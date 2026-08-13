# EXPLAIN.md — Complete Walkthrough of the CT Low-Dose Reconstruction Pipeline

This document explains the entire system end-to-end, following one concrete example slice
through every stage. It covers:

1. [The dataset](#1-the-dataset)
2. [Phase 1 — Dose simulation](#2-phase-1--dose-simulation-simulation_codesimulation_overall_datasetpy) (worked example on real slices)
3. [Phase 2 — Pretraining](#3-phase-2--pretraining-pretrainpy) (every loss, activation, optimizer)
4. [Phase 3 — The main flow-based model](#4-phase-3--the-main-model-dose-flow) (how flow matching works here, every loss)
5. [Evaluation metrics and stored results](#5-evaluation--all-metrics-and-where-results-are-stored)
6. [Full data-flow summary](#6-end-to-end-data-flow-one-picture)

Source files referenced:

| Stage | File |
|---|---|
| Simulation | [simulation_overall_dataset.py](simulation_code/simulation_overall_dataset.py) |
| Pretraining | [pretrain.py](pretrain.py) |
| Flow pipeline (losses) | [dose_flow_pipeline.py](src/dose_flow_pipeline.py) |
| Velocity network (U-Net) | [dose_trajectory_backbone.py](src/dose_trajectory_backbone.py) |
| Conditioner (frozen encoders) | [da_pretrained.py](src/da_pretrained.py) |
| Trainer / evaluation | [dose_trajectory_trainer.py](src/dose_trajectory_trainer.py) |
| Dataset for flow | [dose_trajectory_dataset.py](data/dose_trajectory_dataset.py) |
| Entry point | [medsem-dose-trajectory.py](medsem-dose-trajectory.py) |

---

## 1. The Dataset

### 1.1 Source data — Mayo Clinic 2020 (AAPM Low Dose CT Grand Challenge)

The raw input is paired DICOM CT data at two roots, configured at
[simulation_overall_dataset.py:85-87](simulation_code/simulation_overall_dataset.py#L85-L87):

```python
HDCT_ROOT   = "/DATA/grp9/Mayo_2020/HDCT"     # Full dose  (100%)
LDCT_ROOT   = "/DATA/grp9/Mayo_2020/LDCT"     # Real 25% dose
OUTPUT_ROOT = "/DATA/grp9/Mayo_2020/LDCT_Simulated_Correct"
```

Critically, **the dataset only ever gives you two dose levels: 100% and 25%.** Every other
dose level in this project is synthesized. This is the entire reason Phase 1 exists.

**Patient naming convention** ([simulation_overall_dataset.py:554-582](simulation_code/simulation_overall_dataset.py#L554-L582)):

| Prefix | Anatomy | Label |
|---|---|---|
| `C*` (e.g. `C081`, `C004`, `C027`) | Chest / Lungs | `lungs` → class 1 |
| `L*` (e.g. `L014`, `L019`, `L058`) | Abdomen | `abdomen` → class 0 |

`discover_patients_by_anatomy()` takes the **intersection** of patient IDs present in both
HDCT and LDCT roots — a patient with only one of the two is skipped and logged, because
without a pair you cannot calibrate the noise model.

Each patient folder contains a stack of `.dcm` / `.IMA` files, one per axial slice
(typically ~200–400 slices per patient).

### 1.2 What a raw slice actually is

A DICOM pixel array is stored as integers. It is converted to **Hounsfield Units (HU)**,
the physical CT density scale, by `load_hu()`
([simulation_overall_dataset.py:543-547](simulation_code/simulation_overall_dataset.py#L543-L547)):

```python
HU = pixel_array * RescaleSlope + RescaleIntercept
HU = clip(HU, -1024, 3071)
```

The HU scale is physically anchored:

| Tissue | HU |
|---|---|
| Air | −1000 |
| Lung | −700 to −600 |
| Fat | −100 to −50 |
| Water | 0 |
| Soft tissue / muscle | +40 to +80 |
| Bone | +400 to +1000+ |

The clip range `[-1024, 3071]` = 4096 levels, which is where the constant `4095.0` in the
PSNR formula comes from.

### 1.3 The simulated dataset (Phase 1 output)

After simulation, the on-disk layout becomes:

```
/DATA/grp9/Mayo_2020/LDCT_Simulated_Correct/
└── {anatomy}/            # lungs | abdomen
    └── {patient_id}/     # C081, L014, ...
        ├── 5%/   slice_0000.npy, slice_0001.npy, ...
        ├── 10%/  slice_0000.npy, ...
        ├── 15%/  ...
        ...
        ├── 95%/  ...
        └── 100%/ slice_0000.npy, ...
```

**20 dose levels** (5%, 10%, …, 95%, 100%) × N slices × M patients. Defined at
[simulation_overall_dataset.py:125-128](simulation_code/simulation_overall_dataset.py#L125-L128):

```python
DOSES     = [0.05, 0.10, ..., 0.95]   # 19 levels
SIM_DOSES = DOSES + [1.00]            # 20 total
```

Files are float32 `.npy` arrays in HU. **The key property is spatial alignment**: `slice_0042.npy`
in `5%/`, `50%/`, and `100%/` are all the *same anatomical slice* — pixel-for-pixel identical
anatomy, differing only in noise. That perfect alignment is what makes the supervised
dose-to-dose training in Phase 3 possible at all.

### 1.4 Anatomy/dose labels used downstream

- Pretraining ([pretrain.py:610-614](pretrain.py#L610-L614)):
  ```python
  ANATOMY_MAP = {"abdomen": 0, "lungs": 1}
  DOSE_MAP    = {f"{pct}%": pct/100.0 for pct in range(5, 101, 5)}
  DOSE_MAP["HDCT_npy"] = 1.00        # legacy alias
  ```
- Flow dataset ([dose_trajectory_dataset.py:16-22](data/dose_trajectory_dataset.py#L16-L22)):
  ```python
  ANATOMY_LABELS = {"abdomen": 0, "abdominal": 0, "lungs": 1, "lung": 1, "chest": 1}
  ```

---

## 2. Phase 1 — Dose Simulation ([simulation_code/simulation_overall_dataset.py](simulation_code/simulation_overall_dataset.py))

### 2.1 The physics being modeled

CT noise has two physically distinct sources:

$$\sigma^2_{total}(d) = \underbrace{\sigma^2_{quantum}(d)}_{\text{photon statistics}} + \underbrace{\sigma^2_{electronic}}_{\text{detector readout}} = \frac{K_{quantum}}{d} + \sigma^2_{electronic}$$

| Component | Physical origin | Dose behaviour |
|---|---|---|
| **Quantum** | Finite photon count → Poisson statistics. Halve the dose, halve the photons, variance doubles. | $\sigma^2 \propto 1/d$ — **dominates at low dose** |
| **Electronic** | Detector readout / amplifier noise. Present even with zero photons. | **Constant** — dominates at high dose |

So at 5% dose quantum noise swamps everything; at 95% dose the electronic floor is what
remains. A single-component Gaussian model cannot reproduce both regimes, which is why this
two-term form matters.

### 2.2 Worked example: patient `L014` (abdomen), slice 128

Let us follow one real slice through the whole simulation.

#### Step 0 — Load the full stack

[simulation_overall_dataset.py:1672-1683](simulation_code/simulation_overall_dataset.py#L1672-L1683)

```python
hdct_slices = [load_hu(pydicom.dcmread(f)) for f in hdct_files]  # e.g. 256 slices, each 512×512 HU
ldct_slices = [load_hu(pydicom.dcmread(f)) for f in ldct_files]  # 256 slices, real 25% dose
nm = EnhancedCTNoiseModel(hdct_slices, ldct_slices, anatomy="abdomen")
```

Say for our example slice:
- `hdct_slices[128]` → 512×512 array, HU range roughly `[-1024, +1500]`
- `ldct_slices[128]` → same anatomy, visibly grainier

#### Step 1 — Build the real noise field (the difference stack)

[simulation_overall_dataset.py:196-209](simulation_code/simulation_overall_dataset.py#L196-L209)

```python
diff_stack = np.stack([ldct - hdct for hdct, ldct in zip(hdct_slices, ldct_slices)])
self.sigma_total_real = float(np.std(diff_stack))     # e.g. 14.8 HU
```

**This is the single most important design decision in the simulation.** `diff_stack[i]` is the
*actual scanner noise* at 25% dose for slice i — with all of its real spatial correlations,
ring artefacts, streaks, and reconstruction-kernel frequency signature. Synthetic Gaussian
noise has none of that structure.

For our example, suppose `σ_total@25% = 14.8 HU`.

#### Step 2 — Decompose into quantum and electronic components

[simulation_overall_dataset.py:225-247](simulation_code/simulation_overall_dataset.py#L225-L247)

```python
sigma_min, sigma_max = ELECTRONIC_NOISE_PRIORS["abdomen"]     # (1.5, 3.5)
sigma_elec_base = np.clip(0.12 * 14.8, 1.5, 3.5)              # = 1.776
sigma_elec      = 1.776 * ELECTRONIC_NOISE_SCALE              # × 0.5 = 0.888 HU

var_quantum_at_real = 14.8**2 - 0.888**2                      # = 219.04 - 0.789 = 218.25
K_quantum           = 218.25 * 0.25                           # = 54.56
```

The heuristic "electronic noise ≈ 12% of total, clipped to an anatomy-specific literature
prior" comes from the references in the file header (McCollough 2009, Zabic 2013). The
anatomy priors at [simulation_overall_dataset.py:141-144](simulation_code/simulation_overall_dataset.py#L141-L144):

| Anatomy | σ_electronic prior (HU) | Why |
|---|---|---|
| `lungs` | 3.0 – 5.0 | Air–tissue interfaces raise the detector floor (Kalender 2011) |
| `abdomen` | 1.5 – 3.5 | Uniform soft tissue, more quantum-dominated (Hsieh 2009) |

With `K_quantum = 54.56`, the model can now *predict* noise at any dose:

$$\sigma_{quantum}(d) = \sqrt{54.56 / d}, \qquad \sigma_{total}(d) = \sqrt{\sigma_q^2 + 0.888^2}$$

| Dose $d$ | $\sigma_{quantum}$ | $\sigma_{total}$ |
|---|---|---|
| 0.05 | √(54.56/0.05) = 33.0 HU | 33.0 HU |
| 0.25 | √(54.56/0.25) = 14.8 HU | 14.8 HU ← matches real |
| 0.50 | √(54.56/0.50) = 10.4 HU | 10.5 HU |
| 0.95 | √(54.56/0.95) = 7.6 HU | 7.6 HU |

Notice that at 25% the model reproduces the measured value by construction — that's the
calibration anchor.

#### Step 3 — Per-patient tuning by binary search

[simulation_overall_dataset.py:249-328](simulation_code/simulation_overall_dataset.py#L249-L328)

The formula above is theory. Real data deviates, so `tune_to_reference_slice()` fits a
scalar `quantum_scale` so that the *simulated* 25% slice best matches the *real* 25% slice.

```python
lo, hi = (0.45, 1.35)          # abdomen bounds
target_std = std(real_ldct - hdct)     # 14.8 HU
for it in range(18):                   # binary search
    mid = (lo + hi) / 2
    self.quantum_scale = mid
    sim = self.simulate_dose(hdct_slice, 0.25, slice_idx)
    std_sim = std(sim - hdct)
    psnr_val = psnr(real_ldct, sim)
    if psnr_val > best["psnr"]: best = {...}     # track best by PSNR
    if std_sim - target_std > 0: hi = mid        # too noisy → shrink
    else:                       lo = mid         # too clean → grow
```

Then a 9-point refinement sweep in `linspace(best*0.95, best*1.05, 9)` polishes the result.
Note the search *decides* on σ error but *keeps* the best-PSNR scale — a deliberate choice,
since matching the human-visible image is the real goal.

Output for our example, roughly: `quantum_scale ≈ 0.97`, `PSNR@25% ≈ 85 dB`.

Every iteration is logged to `noise_parameter_tuning.csv`.

#### Step 4 — Generating a slice at an arbitrary dose, e.g. 50%

Now `simulate_dose(hdct_slices[128], 0.50, slice_idx=128)` runs
([simulation_overall_dataset.py:483-526](simulation_code/simulation_overall_dataset.py#L483-L526)):

**4a. Compute target sigmas:**
```python
sigma_quantum = sqrt(54.56/0.50) * 0.97 = 10.09 HU
sigma_elec    = 0.888 HU
```

**4b. Synthesize quantum noise from a real difference image**
([simulation_overall_dataset.py:355-381](simulation_code/simulation_overall_dataset.py#L355-L381)):
```python
noise_raw  = self._noise_stack[128].copy()          # REAL scanner noise, slice 128
noise_norm = (noise_raw - mean(noise_raw)) / std(noise_raw)   # unit std, texture preserved
noise_q    = noise_norm * 10.09                     # rescale to target sigma
```
The normalize-then-rescale trick keeps *shape* (correlations, rings, frequency content)
while changing only *amplitude*. This is what synthetic Gaussian noise cannot do.

**4c. Synthesize electronic noise** ([simulation_overall_dataset.py:383-402](simulation_code/simulation_overall_dataset.py#L383-L402)):
```python
raw     = rng.normal(0, 0.888, size=(512,512))
blurred = gaussian_filter(raw, sigma=1.0)     # abdomen: isotropic
                                              # lungs would use (1.5, 0.8) — anisotropic
noise_e = renormalize(blurred) * 0.888        # blur changed std, so renormalize
```
The blur imposes **spatial correlation** — real detector noise is not white. Lungs get an
anisotropic kernel `(1.5, 0.8)` to mimic rib-direction correlation; abdomen gets isotropic `1.0`.

**4d. Apply the high-dose taper** ([simulation_overall_dataset.py:457-472](simulation_overall_dataset.py#L457-L472)):
```python
span  = (1.0 - 0.50) / (1.0 - 0.25) = 0.6667
power = HIGH_DOSE_TAPER_POWER["abdomen"] = 0.70
taper = 0.6667 ** 0.70 = 0.757
```
The taper goes 1.0 at 25% → 0.0 at 100%. **Why it exists:** above the 25% anchor, the model is
extrapolating past its only real measurement. Without the taper, the synthetic residual texture
would persist all the way to 100%, and the simulated 100% image would never converge to the real
HDCT. Lungs use a stronger power (2.00) because their residual scanner texture is much larger.

**4e. Combine and clip:**
```python
sim = hdct + 0.757 * (noise_q + noise_e)
sim = np.clip(sim, -1024, 3071).astype(np.float32)
```
Quantum and electronic noise are added as *independent fields*, so their variances add —
matching the physical model $\sigma^2_{tot} = \sigma^2_q + \sigma^2_e$.

#### Step 5 — The two special anchor cases

The 25% and 100% doses are handled differently because real ground truth exists there.

**At exactly 25%** ([simulation_overall_dataset.py:508-512](simulation_code/simulation_overall_dataset.py#L508-L512)):
```python
anchor = self._ldct_stack[slice_idx]           # use the REAL LDCT
jitter = self.synthesize_anchor_jitter(...)    # σ = 0.18 HU (abdomen)
return clip(anchor + jitter, ...)
```
The real image is used directly, not a simulation. A sub-HU jitter is added so PSNR is
finite (~80–90 dB) rather than infinite — an exact-identity image would make the metric
meaningless and would give the downstream model a degenerate training pair.

**At 100%** ([simulation_overall_dataset.py:503-507](simulation_code/simulation_overall_dataset.py#L503-L507)) — two jitters:

1. **`synthesize_hdct_preserving_jitter`** ([:425-442](simulation_code/simulation_overall_dataset.py#L425-L442)) — perturbs
   *only* pixels already saturated outside the e_d display window (WL=40, WW=400, i.e.
   outside `[-160, +240]` HU). Those pixels get clipped to 0 or 1 during windowing anyway, so
   this changes the HU array without changing anything the encoder sees.
2. **`synthesize_visible_anchor_jitter`** ([:444-455](simulation_code/simulation_overall_dataset.py#L444-L455)) — a tiny
   σ=0.02 HU (abdomen) perturbation that *is* visible to e_d, so simulated-100% and real-HDCT
   are not bit-identical in embedding space either.

Both use **seeded local RNGs** derived from anatomy + slice index + dose, so they are fully
deterministic and reproducible.

#### Step 6 — Save

[simulation_overall_dataset.py:1713-1719](simulation_code/simulation_overall_dataset.py#L1713-L1719)
```python
for i, hdct_hu in enumerate(hdct_slices):
    for d in SIM_DOSES:
        sim = nm.simulate_dose(hdct_hu, d, slice_idx=i)
        np.save(out_dir / f"{int(d*100)}%" / f"slice_{i:04d}.npy", sim)
```
For 256 slices × 20 doses = **5120 `.npy` files for this one patient**.

### 2.3 Simulation validation suite

`run_validation_for_patient()` ([:1126-1251](simulation_code/simulation_overall_dataset.py#L1126-L1251)) runs on the
middle slice of each patient and produces:

**A. First-order + image-quality metrics** (`{pid}_metrics_table.csv`),
computed by `compute_comprehensive_metrics()` ([:623-658](simulation_code/simulation_overall_dataset.py#L623-L658)):

| Metric | Formula / meaning |
|---|---|
| `std_real`, `std_sim` | σ of (real−HDCT) vs (sim−HDCT). **The core check.** |
| `std_error_pct` | `100·\|σ_sim − σ_real\| / σ_real` |
| `var_real`, `var_sim` | Variance |
| `skew_real/sim` | 3rd moment — noise asymmetry |
| `kurt_real/sim` | 4th moment — tail heaviness |
| `mse`, `rmse`, `mae` | Pixelwise error, sim vs real LDCT |
| `nrmse` | RMSE / dynamic range |
| `psnr_sim_vs_real` | $20\log_{10}(4095/\text{RMSE})$ |
| `psnr_sim_vs_hdct` | Same, against full dose |
| `ssim` | skimage SSIM, `data_range=4095` |

**B. Distribution tests** (`{pid}_distribution_tests.csv`), `validate_noise_distribution()`
([:661-693](simulation_code/simulation_overall_dataset.py#L661-L693)):
- **Kolmogorov–Smirnov two-sample test** — H₀: simulated and real noise come from the same
  distribution. Subsampled to 50 000 pixels for speed. `ks_pass = (p > 0.05)`.
- **Chi-square** on 60 histogram bins spanning ±300 HU.

**C. Noise Power Spectrum** (`{pid}_nps_table.csv`), `compute_nps_2d()`
([:700-748](simulation_code/simulation_overall_dataset.py#L700-L748)) — the ICRU Report 87 method:
```python
for _ in range(200):                       # 200 random ROIs
    roi  = noise_image[y:y+64, x:x+64]
    roi -= roi.mean()                      # remove DC
    fft  = np.fft.fft2(roi * hanning_window)   # Hanning avoids edge leakage
    nps_sum += |fftshift(fft)|²
nps_2d = nps_sum / 200
radii, radial = radial_profile(nps_2d)     # azimuthal average → 1D curve
```
This is the **frequency-domain proof** that the noise texture is right. Two noise fields can
have identical σ but completely different NPS — one grainy, one blotchy. Matching NPS peak
frequency is a much stronger claim than matching σ.

**D. Embedding PCA** (`run_final_embedding_pca()`, [:883-979](simulation_code/simulation_overall_dataset.py#L883-L979)) —
extracts E_a and E_d from the pretrained encoders for HDCT/real-LDCT/sim-at-various-doses and
plots them, verifying that simulated doses form a **smooth ordered trajectory** in embedding
space rather than scattered clusters. Outputs `ea_pca_2d_by_anatomy.png`,
`ed_pca_2d_lungs.png`, `ed_pca_2d_abdomen.png`, `embedding_pca_points.csv`.

### 2.4 Why not ASTRA (projection-domain simulation)?

Stated in the architecture summary ([:1909-1916](simulation_code/simulation_overall_dataset.py#L1909-L1916)):

| Issue | Number |
|---|---|
| ASTRA forward+back roundtrip PSNR with **zero** added noise | ≈ 30.8 dB (116 HU base error) |
| Real LDCT noise σ | ≈ 15 HU |
| ASTRA-simulated noise σ | ≈ 153 HU (10× too high) |

The reconstruction error alone dwarfs the noise being simulated, so the physics gain is lost
in numerical artefacts. Image-domain injection with real texture wins decisively.

### 2.5 Simulation results (from [README.md](README.md))

| Method | PSNR (Sim 25%) | SSIM (Sim 25%) |
|---|---:|---:|
| ASTRA + Poisson-Gaussian | 25.317 | 0.884 |
| U-Net Based Simulation | 33.167 | 0.941 |
| Adaptive Hybrid Physics (ALARA) | 38.423 | 0.963 |
| **Ours (real difference patches)** | **85.479** | **0.999** |

### 2.6 Simulation outputs on disk

```
simulation_code/simulation_outputs_new/
├── simulation_log_<timestamp>.txt      # full mirrored terminal log
├── cross_patient_summary.csv           # per-patient σ_elec, quantum_scale, PSNR@25%, SSIM@25%
├── selected_high_dose_factors.csv      # taper power + jitter σ per anatomy, with reasons
├── final_embeddings/
│   ├── ea_pca_2d_by_anatomy.png
│   ├── ed_pca_2d_lungs.png
│   ├── ed_pca_2d_abdomen.png
│   ├── embedding_pca_points.csv
│   └── ed_pca_average_points.csv
└── validation/{anatomy}/{pid}/
    ├── {pid}_metrics_table.csv
    ├── {pid}_distribution_tests.csv
    ├── {pid}_nps_table.csv
    └── noise_parameter_tuning.csv
```

> **Note on the current repo state:** the six `simulation_log_*.txt` files checked in are
> **0 bytes** — the logs were not committed with content. The numeric results quoted above
> come from [README.md](README.md), not from these log files.

---

## 3. Phase 2 — Pretraining ([pretrain.py](pretrain.py))

### 3.1 Goal: two disentangled embeddings

| Embedding | Dim | Source | Should encode | Should **not** encode |
|---|---|---|---|---|
| **e_a** (anatomy) | 256 | MedSAM ViT-B → MultiHeadSpatialPool | *what organ / what patient* | dose |
| **e_d** (dose) | 1024 | timm ViT-B/16 → head1 | *how noisy / what dose* | — |

Separating these is what allows the flow model to change dose while holding anatomy fixed.

### 3.2 What is trained vs frozen

| Module | Params | Status |
|---|---:|---|
| MedSAM ViT-B image_encoder | ~91 M | **FROZEN** |
| timm ViT-B/16 backbone | ~86 M | **FROZEN** |
| `MultiHeadSpatialPool` | ~264 K | trained from scratch |
| ViT `head1` (768→1024→1024) | ~1.6 M | trained from scratch |
| `aux_classifier` (256→128→2) | ~33 K | trained |
| `dose_regressor` (1024→256→1) | ~263 K | trained |
| `ea_dose_probe` (256→128→1) | ~33 K | trained (adversarial) |

Only ~2.2 M parameters are trained on top of ~177 M frozen foundation-model weights. This
is why it converges in a handful of epochs on modest data.

### 3.3 Input preprocessing

[pretrain.py:697-719](pretrain.py#L697-L719) — soft-tissue CT window, **WL=40, WW=400**:
```python
lo, hi = 40 - 400/2, 40 + 400/2      # = [-160, +240] HU
arr = clip((arr - lo) / (hi - lo), 0, 1) * 255.0    # → [0, 255] float32
arr = F.interpolate(arr, size=(512, 512))
```
Everything below −160 HU (air, lung) saturates to 0; everything above +240 HU (bone)
saturates to 255. This is the window that makes the "HDCT-preserving jitter" trick in the
simulator invisible to e_d.

### 3.4 e_a path — MultiHeadSpatialPool

[pretrain.py:90-127](pretrain.py#L90-L127)

MedSAM outputs `(B, 256, 64, 64)`. To get a vector:
```python
raw_attn     = self.attn_heads(x)              # Conv2d(256→4, k=1)  → (B, 4, 64, 64)
attn_flat    = raw_attn.flatten(2)             # (B, 4, 4096)
attn_weights = F.softmax(attn_flat, dim=-1)    # ← ACTIVATION: softmax over space
x_flat       = x.flatten(2)                    # (B, 256, 4096)
pooled_heads = torch.bmm(attn_weights, x_flat.permute(0,2,1))   # (B, 4, 256)
pooled       = pooled_heads.flatten(1)         # (B, 1024)
e_a          = self.proj(pooled)               # Linear(1024→256) + LayerNorm → (B, 256)
```

- **Softmax over the spatial dimension** makes each head a learned *attention map* — a
  probability distribution over 4096 locations. Head 1 might focus on liver, head 2 on spine, etc.
- **4 heads** give 4 independent spatial views, concatenated.
- **`bmm` instead of a fixed reshape** means it works at any spatial resolution.
- **LayerNorm** at the output stabilizes the scale of e_a for the contrastive loss.
- **Weight init:** Xavier uniform on both conv and linear, zeros on biases ([:111-115](pretrain.py#L111-L115)).

### 3.5 e_d path — FrozenViTWithTrainableHeads

[pretrain.py:376-550](pretrain.py#L376-L550)

```python
x3 = x_in.repeat(1, 3, 1, 1)                        # grayscale → 3-channel
x3 = F.interpolate(x3, size=(224, 224))             # ViT-B/16 native size
x3 = (x3/255.0 - IMAGENET_MEAN) / IMAGENET_STD      # ImageNet normalization
with torch.no_grad():
    features = self.backbone(x3)                    # (B, 768)  FROZEN
return self.head1(features)                         # (B, 1024) TRAINED
```

`head1` = `Linear(768→1024) → ReLU(inplace) → Linear(1024→1024)`, Xavier-init, zero bias.

**Activation used: ReLU.** A simple 2-layer MLP head — the representational work is done by
the frozen backbone; head1 only needs to *re-project* ViT features into a dose-sensitive space.

#### DOSE FIX 3 — the epsilon noise bridge

[pretrain.py:530-536](pretrain.py#L530-L536)
```python
if self._epsilon_active and dose_labels is not None:
    is_full = (dose_labels >= 0.98).float().view(-1,1,1,1)
    noise   = torch.randn_like(x_in) * 1.5          # σ=1.5 in [0,255] ≈ 0.4 HU
    x_in    = (x_in + is_full * noise).clamp(0, 255)
```

**The problem it solves:** an ImageNet ViT produces categorically different features for a
*perfectly clean* image versus *any* noisy image. HDCT therefore landed on a separate "clean
manifold", producing a **1.156 PCA jump** between 100% and 95% — a discontinuity that would
wreck a continuous flow model.

**The fix:** during training only, inject σ=1.5/255 (≈0.6% of dynamic range) noise into
full-dose images. head1 then learns that full dose is the *limit* of a continuous noisy
spectrum, not a distinct category. Toggled by `set_train()` / `set_eval()` — **fully disabled
at inference**, so it never affects saved embeddings.

### 3.6 The loss functions — in detail

Total objective ([pretrain.py:1263-1282](pretrain.py#L1263-L1282)):

$$\mathcal{L} = \mathcal{L}_{contra} + \lambda_c \mathcal{L}_{consis} + 0.5\,\mathcal{L}_{div} + 0.5\,\mathcal{L}_{aux} + 1.0\,\mathcal{L}_{dose} + 0.3\,\mathcal{L}_{conf} + 0.1\,\mathcal{L}_{reg}$$

---

#### Loss 1 — `AnatomyContrastiveLoss` (on e_a), weight 1.0

[pretrain.py:134-163](pretrain.py#L134-L163). Supervised contrastive loss (Khosla et al. 2020), τ = 0.07.

```python
e_norm = F.normalize(e_a, dim=-1)                  # unit sphere
sim    = (e_norm @ e_norm.T) / 0.07                # cosine similarity / temperature
pos_mask = (labels_i == labels_j) & ~eye           # same anatomy, not self
neg_mask = ~eye                                    # everything but self
for i in range(B):
    denom = torch.logsumexp(sim[i][neg_mask[i]], dim=0)
    loss += -(sim[i][pos_mask[i]] - denom).mean()
```

$$\mathcal{L}_i = -\frac{1}{|P(i)|}\sum_{p \in P(i)} \left[ \frac{z_i \cdot z_p}{\tau} - \log \sum_{a \neq i} \exp\frac{z_i \cdot z_a}{\tau} \right]$$

**Purpose:** pull same-anatomy embeddings together, push different-anatomy apart.
**Why τ=0.07:** low temperature sharpens the softmax, giving strong gradients on the hardest
negatives — standard SimCLR/SupCon value.
**Activation:** L2 normalization (projection onto the unit hypersphere) + implicit softmax
inside `logsumexp`.
**Note:** it is anatomy-supervised, so `e_a` is driven to cluster by organ regardless of dose.

---

#### Loss 2 — `CrossModalConsistencyLoss` (on e_d), weight λ_c (warms 0.05 → 0.3)

[pretrain.py:166-233](pretrain.py#L166-L233). **This is the heart of the dose-smoothness work.**

```python
e_d_n     = F.normalize(e_d, dim=-1)
sim_d     = e_d_n @ e_d_n.T                              # (B,B) cosine
dose_dist = |dose_i - dose_j|                            # (B,B)
same_anat = (anat_i == anat_j)

exp_target = exp(clamp(-5.0 * dose_dist, -50, 0))        # ← continuous target
T          = where(same_anat, exp_target, 0.6 * exp_target)

weight = 1.0 / (dose_dist + 0.1)
weight = weight / weight.mean()                          # unit-mean normalization

loss = row_mean( weight * (sim_d - T)² * (1 - I) )
```

$$T(i,j) = w_{anat}(i,j)\cdot e^{-k|d_i - d_j|}, \quad k=5.0,\ w_{anat}\in\{1.0,\ \alpha{=}0.6\}$$

**What it enforces:** the cosine similarity between two dose embeddings should decay
*exponentially* with their dose gap. Two 50% images → target 1.0. A 50% and a 5% image →
$e^{-5(0.45)} = 0.105$.

**Why this exact form (DOSE FIX 2):** the original version used a *binary* split —
`same_dose = (dose_dist < 1e-3)`, target 1.0 if same, exponential otherwise. That threshold
created a **gradient discontinuity** at the boundary, which manifested as **107° turns in the
PCA trajectory** — the dose manifold folded back on itself instead of running smoothly.
Making the target continuous everywhere removed the discontinuity.

**The `weight` term:** `1/(dose_dist + 0.1)` up-weights nearby dose pairs (5% vs 10% gets
weight 10, 5% vs 100% gets weight ~1.05). Local ordering is what the flow model needs, so
local pairs get stronger gradient. Normalizing to unit mean keeps the loss scale stable
regardless of what dose pairs happen to land in a batch.

**The `alpha=0.6` anatomy weight:** cross-anatomy pairs still get a target, just a damped one.
Fully zeroing them would tell the model "abdomen and lung at the same dose are unrelated",
which would leak anatomy into e_d.

**Gradient flows only to e_d** — `e_a` is passed but never used in the computation graph
(verified by the sanity check at [:1590-1599](pretrain.py#L1590-L1599): `e_a.grad is None`).

**λ_c warmup** ([:278-283](pretrain.py#L278-L283)):
```python
warmup_end = 0.3 * total_steps
lambda_c = 0.05 + (0.3 - 0.05) * (step/warmup_end)**2     # quadratic ramp
```
Early training lets the anatomy contrastive loss establish structure first; the dose
constraint ramps in quadratically over the first 30% of steps. **DOSE FIX 4** was that
`step` was never actually passed to the criterion, so λ_c was permanently stuck at 0.05.

---

#### Loss 3 — `AttentionDiversityLoss` (on attn_weights), weight λ_d = 0.5

[pretrain.py:236-251](pretrain.py#L236-L251)

```python
attn_norm = F.normalize(attn_weights, dim=-1)
head_sim  = bmm(attn_norm, attn_norm.transpose(1,2))     # (B, 4, 4)
sim       = head_sim[off_diagonal].abs()
penalty   = F.relu(sim - 0.1)                            # ← hinge activation
return penalty.mean()
```

**Purpose:** prevent the 4 attention heads from collapsing onto the same spatial region.
**The `relu(sim - 0.1)` hinge:** cosine similarity up to 0.1 is free; beyond that it is
penalized linearly. Without slack the heads would be forced to be perfectly orthogonal,
which is over-constrained — some overlap is natural and useful.
**Weight reduced 2.0 → 0.5** (FIX 3) because a strong diversity penalty was fighting the
contrastive loss for control of the pooling.

---

#### Loss 4 — Auxiliary anatomy classification, weight 0.5

```python
logits = self.aux_classifier(e_a)          # Linear(256→128) ReLU Dropout(0.1) Linear(128→2)
l_aux  = nn.CrossEntropyLoss()(logits, anatomy_labels)
```
**Purpose:** a direct, easy-to-optimize supervision signal that e_a must be linearly decodable
into anatomy. Contrastive loss alone gives clustering but not necessarily separability by a
linear probe. **Activations:** ReLU + Dropout(0.1), then implicit softmax inside CrossEntropy.

---

#### Loss 5 — Dose regression, weight 1.0 (the largest auxiliary weight)

```python
dose_pred = self.dose_regressor(e_d)       # Linear(1024→256) ReLU Dropout(0.1) Linear(256→1) Sigmoid
l_dose    = nn.MSELoss()(dose_pred.squeeze(1), dose_labels)
```
**Purpose:** e_d must contain enough information to *recover the actual dose value*. This is
the strongest and most direct constraint that e_d is a dose embedding.
**Sigmoid activation on the output** bounds the prediction to `[0,1]`, exactly matching the
dose-fraction label range — no wasted capacity predicting impossible values.
**MSE** (rather than L1) penalizes large dose errors quadratically, which matters more than
tiny errors for a smooth manifold.
**Weight 1.0** — equal to the primary contrastive loss, reflecting how central this is.

---

#### Loss 6 — Adversarial dose confusion via Gradient Reversal, weight 0.3

[pretrain.py:308-325](pretrain.py#L308-L325), [:1277-1278](pretrain.py#L1277-L1278)

```python
class GradientReverseFn(torch.autograd.Function):
    def forward(ctx, x, lambd):  return x.view_as(x)          # identity forward
    def backward(ctx, grad):     return -ctx.lambd * grad, None   # NEGATE backward

dose_pred_from_ea = self.ea_dose_probe(self.grl(e_a))
L_confusion = self.dose_mse(dose_pred_from_ea.squeeze(1), dose_labels)
```

**This is the disentanglement enforcer, and it is the cleverest part of the pretraining.**

The `ea_dose_probe` is a small network *trying to predict dose from e_a*. The Gradient
Reversal Layer is the identity on the forward pass but **multiplies the gradient by −1** on
the backward pass. Consequence:

- The **probe** minimizes the loss → it gets better at extracting dose from e_a.
- The **pooling network** receives a negated gradient → it is pushed to *maximize* the probe's
  loss → it removes dose information from e_a.

It is a minimax game (from Ganin & Lempitsky's domain-adversarial training). At equilibrium,
**e_a contains no recoverable dose information**. Without this, e_a would drift into encoding
noise level, and the flow model's "hold anatomy fixed while changing dose" premise would break.
`Sigmoid` output again bounds the probe to `[0,1]`.

---

#### Loss 7 — e_d norm regularization, weight 0.1

```python
L_ed_reg = (e_d.norm(dim=-1) - 1).pow(2).mean()
```
Pulls `||e_d||` toward 1. Since the consistency loss operates on *normalized* embeddings,
the raw magnitude is otherwise unconstrained and can drift arbitrarily, causing numerical
instability under AMP. This anchors it near the unit sphere.

---

### 3.7 Optimizer, scheduler, and training mechanics

**Optimizer — Adam with two parameter groups** ([pretrain.py:805-811](pretrain.py#L805-L811)):
```python
Adam([
    {"params": new_params,  "lr": args.lr},        # 2e-4 — pool, aux, dose_reg, probe
    {"params": head_params, "lr": args.lr * 0.1},  # 2e-5 — ViT head1
], weight_decay=1e-4)
```
**Why the 10× lower LR on head1:** it sits directly on top of a frozen pretrained backbone,
consuming well-conditioned ImageNet features. A high LR would destroy that structure. The
pooling and heads are random-init and need the full LR.
**Adam** (not AdamW) with `weight_decay=1e-4` — note this is L2-into-gradient, coupled decay.
**Betas:** PyTorch defaults `(0.9, 0.999)`.

**Scheduler — `WarmupCosineScheduler`** ([:557-585](pretrain.py#L557-L585)):
```python
if step <= warmup_steps:                    # 5% of total steps
    scale = step / warmup_steps             # linear warmup from 0
else:
    scale = lr_min/base + 0.5*(1 - lr_min/base)*(1 + cos(pi * progress))
```
Linear warmup avoids destroying the random-init heads in the first steps; cosine decay to
`lr_min=1e-6` allows fine convergence at the end.

**Other mechanics:**
- **Gradient accumulation:** `accum_steps = 2` → effective batch = `batch_size × 2`
- **AMP:** `torch.amp.GradScaler("cuda")` — mixed precision. Note the consistency loss
  explicitly forces `.float()` ([:193](pretrain.py#L193)) because `exp()` on fp16 is unstable.
- **Gradient clipping:** `clip_grad_norm_(..., max_norm=1.0)` ([:1202-1209](pretrain.py#L1202-L1209))
- **WeightedRandomSampler** ([:826-851](pretrain.py#L826-L851)): default `abdomen_weight=4.0`,
  `lungs_weight=1.0` to correct anatomy imbalance.
- **Train/val split:** last 10% of each anatomy's shuffled samples → val ([:647-653](pretrain.py#L647-L653)).
  Train uses `balance_anatomy=False` (keep all data); val uses `True` (fair comparison).

### 3.8 Pretraining validation metrics

`val_epoch()` ([:1324-1377](pretrain.py#L1324-L1377)) reports:

| Metric | Meaning |
|---|---|
| `loss` | total + 0.5·aux + 1.0·dose |
| `anatomy_acc` | % correct 2-way classification from e_a — should be near 100% |
| `dose_MAE` | mean absolute dose error from e_d — should be small |
| `avg_head_sim` | mean off-diagonal attention head cosine — should stay < 0.1 |

Checkpoints save `attn_pool`, `medclip_head1`, `aux_classifier`, `dose_regressor`,
`ea_dose_probe`, optimizer, scaler, scheduler step ([:1380-1397](pretrain.py#L1380-L1397)).
Best-by-val-loss is saved as `pretrain_best_ep{NNN}.pth`; every 10th epoch as `periodic`.

PCA plots are written every `--visualize_every` epochs into `embedding_plots/` — these are the
31 images in [PCA_analysis_of_dose_anatomy_features/](PCA_analysis_of_dose_anatomy_features/):
- `epoch_NNN_e_a_pca_selected_patients.png` — e_a colored by dose (should show **no** dose gradient)
- `epoch_NNN_ea_pca_2patients_per_anatomy.png` — e_a colored by anatomy (should show **clean separation**)
- `epoch_NNN_ed_pca_{lungs,abdomen}_2patients.png` — e_d colored by dose (should show a **smooth ordered gradient**)

---

## 4. Phase 3 — The Main Model: Dose Flow

### 4.1 The core idea — flow matching with *dose* as time

Standard rectified flow (see [daflow.py](src/daflow.py) for the vanilla version) interpolates
between noise and data over an artificial time variable $t \in [0,1]$, and trains a network to
predict velocity $\frac{dx}{dt}$.

**This project's key insight:** replace artificial time with **physical dose**.

| Standard rectified flow | Dose flow (this project) |
|---|---|
| $t \in [0,1]$, arbitrary | $d \in [0.05, 1.0]$, **physical dose fraction** |
| $x_0$ = Gaussian noise | $x_{source}$ = a real low-dose CT image |
| $x_1$ = clean data | $x_{target}$ = a real higher-dose CT image |
| Predict $dx/dt$ | Predict $dx/dd$ — **rate of image change per unit dose** |
| Intermediate states are meaningless | Intermediate states are **real physical images** |

This matters enormously:
1. Every point on the trajectory corresponds to an actual acquirable CT image.
2. Both endpoints of a training pair are real (simulated-from-real) images — no Gaussian prior.
3. The trajectory is *short*. Denoising from pure Gaussian noise needs 50–1000 diffusion steps;
   going 25% → 50% dose is a small correction, so a handful of Euler steps suffice.
4. Because the model is conditioned on `(source_dose, target_dose)` continuously, it
   **generalizes zero-shot to dose levels never seen in training**.

### 4.2 The conditioner — frozen Phase-2 encoders

[da_pretrained.py:88-164](src/da_pretrained.py#L88-L164)

`DAPretrainedConditioner` loads the Phase-2 checkpoint and freezes everything:
```python
self.medsam_encoder = CpuSafeMedSAMEncoder(medsam_ckpt)      # frozen
self.attn_pool      = MultiHeadSpatialPool(256, 256, 4)      # loaded from ckpt["attn_pool"]
self.vit            = FrozenViTWithTrainableHeads()          # head1 from ckpt["medclip_head1"]
for module in (...): for p in module.parameters(): p.requires_grad = False
```

Two forward modes:
- **`forward()`** — under `torch.no_grad()`, for encoding source/target/mid images.
- **`forward_with_input_grad()`** ([:166-186](src/da_pretrained.py#L166-L186)) — **no** `no_grad`,
  so gradients flow *through* the frozen encoders back into the *image*. Parameters remain
  frozen; only the input receives gradient. This is what makes the embedding-space losses
  (dose/anatomy/manifold/order) differentiable w.r.t. the generated image.

`_prepare_images()` auto-detects the input range (`[0,1]` → ×255; `[-1,1]` → ×127.5+127.5) so
the encoders always see `[0,255]`, matching pretraining.

### 4.3 The velocity network — `DoseConditionedUNet`

[dose_trajectory_backbone.py:35-208](src/dose_trajectory_backbone.py#L35-L208)

A U-Net with `dim=32`, `dim_mults=(1,2,4,8)` → channel widths `[32, 32, 64, 128, 256]`.

**Conditioning vector** ([:136-155](src/dose_trajectory_backbone.py#L136-L155)) — `cond_dim = 32*4 = 128`:
```python
dose_features = stack([source_dose, target_dose, target_dose - source_dose], dim=1)   # (B, 3)
cond = dose_mlp(dose_features)      # Linear(3→128) SiLU Linear(128→128)
     + ea_mlp(e_a)                  # Linear(256→128)
     + ed_source_mlp(e_d_source)    # Linear(1024→128)
     + ed_target_mlp(e_d_target)    # Linear(1024→128)
```
The explicit `target_dose - source_dose` term gives the network the **step size** directly
rather than forcing it to subtract. All four signals are **summed** into one 128-d vector.

**`FiLMResnetBlock`** ([:17-32](src/dose_trajectory_backbone.py#L17-L32)) — Feature-wise Linear Modulation:
```python
scale, shift = self.cond(cond).chunk(2, dim=1)      # SiLU → Linear(128 → 2*dim_out)
hidden = self.norm(self.proj(x))                    # WeightStandardizedConv2d + GroupNorm
hidden = hidden * (1 + scale[:,:,None,None]) + shift[:,:,None,None]
return self.act(hidden) + self.res_conv(x)          # SiLU + residual
```
FiLM lets the dose/anatomy condition **modulate every feature channel** — the same convolution
behaves differently depending on the dose transition requested.
**Activations: SiLU (Swish, $x\cdot\sigma(x)$)** throughout — smooth and non-monotonic, standard
in modern diffusion/flow U-Nets, better gradient flow than ReLU for continuous regression.
**Normalization: GroupNorm** (not BatchNorm) — batch size is 1 by default, so BatchNorm
statistics would be meaningless. **WeightStandardizedConv2d** normalizes conv weights,
which pairs well with GroupNorm for training stability.

**`MambaBlock`** ([da_backbone.py:149-183](src/da_backbone.py#L149-L183)) — the state-space component:
```python
shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = ada_ln_modulation(cond).chunk(6)
x = x + gate_msa * self.mamba(modulate(norm1(x), shift_msa, scale_msa), context)  # SS2D
x = x + gate_mlp * self.attn_block(modulate(norm2(x), shift_mlp, scale_mlp), context)
```
- **SS2D** — 2D selective state-space scan (Mamba). Linear complexity in sequence length,
  unlike attention's quadratic — essential at 512×512 resolution.
- **adaLN-Zero conditioning** — produces 6 modulation parameters (shift/scale/gate for both
  sub-blocks). `nn.init.constant_(weight, 0)` and `bias, 0` mean **gates start at exactly 0**,
  so each Mamba block is initially an identity function. Training gradually opens the gates —
  a well-known DiT stabilization trick.
- **`context = e_a.unsqueeze(1)`** — the anatomy embedding is fed as cross-attention context,
  so the state-space scan is anatomy-aware.

**Structure:** 4 down stages (FiLM-ResNet → Mamba → Downsample), a middle (FiLM-ResNet →
Mamba), 4 up stages (concat skip → FiLM-ResNet → Mamba → Upsample), then concat with the
initial residual → final FiLM-ResNet → `Conv2d(dim→1, k=1)`.

**Activation checkpointing** ([:131-134](src/dose_trajectory_backbone.py#L131-L134)) trades compute for
memory — necessary to fit 512×512 with Mamba blocks.

**Important:** the entry point passes `predict_residual=False`
([medsem-dose-trajectory.py:107](medsem-dose-trajectory.py#L107)), so `forward()` returns the raw
`final_conv` output. **This output is interpreted as the velocity $v = dx/dd$**, not as an image.

### 4.4 Training data — `DoseTrajectoryDataset`

[dose_trajectory_dataset.py:106-316](data/dose_trajectory_dataset.py#L106-L316)

Groups files by `(anatomy, patient, slice_name)`, keeping only slices present at ≥2 dose levels.
Then per item ([:254-263](data/dose_trajectory_dataset.py#L254-L263)):
```python
source_dose = random.choice([d for d in available if any(o > d for o in available)])
target_dose = random.choice([d for d in available if d > source_dose])
mid_dose    = random.choice([d for d in available if source_dose < d < target_dose])
```
**Always `source_dose < target_dose`** — the flow runs strictly low→high dose. The
optional `mid` sample enables the consistency and smoothness losses.

**Preprocessing** ([:145-167](data/dose_trajectory_dataset.py#L145-L167)):
```python
transforms.CTWindowNormalizer(level=-500, width=3000)    # [-2000, +1000] HU → [0,1]
```
Note this is a **much wider window than pretraining's WL=40/WW=400**. The flow model must
reconstruct the full HU range including lung and bone; the conditioner internally re-windows
to its own range. Train adds `RandomFlip` and `RandomRotate90`; test does not.

Three independent transform instances (indices 0/1/2) are used for source/target/mid — but note
they are seeded from the same base seed (`seed`, `seed+1`), so flips/rotations stay consistent
across the triplet.

### 4.5 The forward pass — `DoseFlowPipeline.forward()`

[dose_flow_pipeline.py:427-613](src/dose_flow_pipeline.py#L427-L613)

**Step 1 — Encode and update the manifold bank:**
```python
source_condition = self._encode_no_grad(source)     # → .ea (256), .ed (1024)
target_condition = self._encode_no_grad(target)
self.manifold_bank.update(source_condition.ed, source_dose, anatomy_label)
self.manifold_bank.update(target_condition.ed, target_dose, anatomy_label)
```

**Step 2 — Continuous flow supervision** ([:356-406](src/dose_flow_pipeline.py#L356-L406)) — **the core**:
```python
alpha         = torch.rand_like(start_dose).clamp(1e-4, 1-1e-4)      # random point on segment
sampled_dose  = start_dose + alpha * (end_dose - start_dose)
sampled_image = start_image + alpha * (end_image - start_image)      # linear interpolation
sampled_ed    = start_ed    + alpha * (end_ed - start_ed)

pred_velocity = self.model(sampled_image, sampled_dose, end_dose, e_a, sampled_ed, end_ed)

target_velocity = (end_image - start_image) / (end_dose - start_dose)   # CONSTANT along segment
velocity_loss   = (pred_velocity - target_velocity)².flatten(1).mean(dim=1)
```

**Worked example.** Take source = 25% dose slice, target = 75% dose slice. Suppose
`alpha = 0.4`:
- `sampled_dose = 0.25 + 0.4·(0.50) = 0.45`
- `sampled_image = 0.6·x_25 + 0.4·x_75` — a synthetic intermediate on the straight line
- `sampled_ed = 0.6·e_d(25%) + 0.4·e_d(75%)`
- The model sees this image, is told "you are at 0.45, go to 0.75", and must output
  `target_velocity = (x_75 - x_25) / 0.50`

**Why the target velocity is constant:** rectified flow deliberately learns *straight-line*
trajectories. Along the segment from source to target, the velocity is the same everywhere.
Straight paths mean **few Euler steps are needed at inference** — this is the whole
efficiency argument for rectified flow over diffusion.

**Why sample a random alpha:** the model must be correct at *every* point along the path, not
just at the endpoints. Randomizing alpha each step gives dense coverage of the trajectory.

**Step 3 — Midpoint auxiliary branch** ([:485-574](src/dose_flow_pipeline.py#L485-L574)) — when a mid
sample exists, three extra Euler predictions are computed:
```python
direct_endpoint = euler(source, source_dose → target_dose)   # one big jump
pred_mid        = euler(source, source_dose → mid_dose)      # first half
pred_two_step   = euler(pred_mid, mid_dose → target_dose)    # second half
```
These feed the consistency and smoothness losses below. Local velocity losses replace the
direct one for mid-having samples: `velocity_loss[mid_indices] = 0.5*(velocity_1 + velocity_2)`.

### 4.6 Every loss in the flow model, in detail

Default weights ([dose_flow_pipeline.py:28-38](src/dose_flow_pipeline.py#L28-L38)):

| Loss | Weight | Space | Purpose |
|---|---:|---|---|
| `velocity` | **1.0** | pixel | The flow-matching objective |
| `l1` | **1.0** | pixel | Endpoint pixel accuracy |
| `ssim` | **0.5** | pixel | Structural fidelity |
| `dose` | **0.3** | embedding | Prediction has the target's dose |
| `consistency` | **0.3** | pixel | Path-independence |
| `anatomy` | **0.1** | embedding | Anatomy preserved |
| `manifold` | **0.1** | embedding | Stay on the learned manifold |
| `order` | **0.05** | embedding | Move in the right direction |
| `smooth` | **0.05** | pixel | No acceleration along the path |

---

#### 4.6.1 `velocity` (weight 1.0) — the flow matching loss

$$\mathcal{L}_{vel} = \left\| v_\theta(x_d, d, d_{target}, e_a, e_d) - \frac{x_{target} - x_{source}}{d_{target} - d_{source}} \right\|_2^2$$

**Reason:** this *is* flow matching. Everything else is a refinement on top.
**Logic:** if the network correctly predicts the rate of change of the image per unit dose,
then integrating that velocity reconstructs the target. MSE (not L1) because velocity is an
unbounded regression target where large errors must be punished hard.
**Clipping:** `velocity_clip = 20.0` on both prediction and target ([:236-246](src/dose_flow_pipeline.py#L236-L246)).
Since the target is a *division* by a possibly small dose gap, it can explode; clipping bounds it.

---

#### 4.6.2 `l1` (weight 1.0) — endpoint reconstruction

```python
losses["l1"] = F.l1_loss(prediction, target)
```
**Reason:** velocity loss supervises the *derivative*; L1 supervises the *destination*. A small
systematic velocity bias integrates into a large endpoint error that the velocity loss barely
notices.
**Why L1 not L2:** L1 produces sharper images. L2 averages over plausible outputs and
blurs — a well-established result in image restoration. Sharp organ boundaries are
clinically essential.

---

#### 4.6.3 `ssim` (weight 0.5) — structural similarity

[dose_flow_pipeline.py:13-25](src/dose_flow_pipeline.py#L13-L25)
```python
losses["ssim"] = 1.0 - compute_ssim(prediction.clamp(0,1), target.clamp(0,1))
```
$$\text{SSIM} = \frac{(2\mu_p\mu_t + c_1)(2\sigma_{pt} + c_2)}{(\mu_p^2 + \mu_t^2 + c_1)(\sigma_p^2 + \sigma_t^2 + c_2)}$$
with $c_1 = (0.01)^2$, $c_2 = (0.03)^2$ for `max_val=1.0`.

**Reason:** L1 is a per-pixel metric and is blind to structure. SSIM compares **luminance,
contrast, and covariance**, correlating far better with radiologist perception. An image can
have low L1 but destroyed texture.
**Note:** this is a *global* (whole-image) SSIM, not the windowed 11×11 Gaussian SSIM. Cheaper,
but weaker — it cannot detect locally-degraded regions that average out globally.
**As a loss:** `1 - SSIM`, so 0 is perfect.

---

#### 4.6.4 `dose` (weight 0.3) — dose embedding cosine loss

```python
losses["dose"] = 1.0 - F.cosine_similarity(prediction_condition.ed, target_condition.ed, dim=1).mean()
```
**Reason:** pixel losses can be satisfied by an image that is *numerically* close but has the
wrong *noise character*. This loss asks the frozen Phase-2 e_d encoder: "does this generated
image have the dose signature of the target?"
**Logic:** it is a perceptual loss in dose space. Because e_d was explicitly trained to be a
smooth dose manifold, this is a meaningful and well-conditioned supervision signal.
**Cosine, not L2:** e_d direction encodes dose; magnitude is not meaningful (and was
regularized toward 1 in pretraining anyway).
**Gradient path:** requires `forward_with_input_grad()` so gradients reach the image.

---

#### 4.6.5 `consistency` (weight 0.3) — path independence

```python
consistency = (pred_two_step - direct_endpoint).abs().flatten(1).mean(dim=1)
```
**Reason:** going 5% → 100% **directly** must give the same answer as going 5% → 50% → 100%.
**Logic:** this is a *self-supervised* constraint requiring no ground truth — it enforces that
the learned velocity field is a genuine, well-defined ODE flow rather than a collection of
disconnected input-output mappings. It is exactly what makes **multi-step Euler inference
valid**, and directly underwrites zero-shot generalization to unseen doses.
Analogous to consistency models in the diffusion literature.

---

#### 4.6.6 `anatomy` (weight 0.1) — anatomy preservation

```python
losses["anatomy"] = 1.0 - F.cosine_similarity(prediction_condition.ea, source_condition.ea, dim=1).mean()
```
**Reason:** the model must change *only* dose. Anatomy must survive untouched.
**Note the asymmetry:** this compares against the **source** e_a, not the target. Denoising
must not invent, remove, or shift structures. Because the GRL in pretraining made e_a
dose-invariant, e_a(source) and e_a(target) should already be nearly identical — so this is a
strong hallucination guard.
**Weight 0.1** is low because it is a *constraint*, not an objective — it should not dominate.

---

#### 4.6.7 `manifold` (weight 0.1) — stay on the learned dose manifold

[dose_flow_pipeline.py:45-114](src/dose_flow_pipeline.py#L45-L114)

`OnlineDoseManifoldBank` maintains EMA centroids of e_d, indexed by `(anatomy, dose_level)`:
```python
centroids[anat, dose] = (1-0.05)*centroids[anat, dose] + 0.05*new_embedding
```
The loss is the distance to the **nearest** valid centroid:
```python
distances = ||embedding - anchors||₂ ;  losses.append(distances.min())
```
**Reason:** the union of all real CT images at all doses forms a low-dimensional manifold in
e_d space. An output that falls *off* that manifold is an artefact, even if its pixels look fine.
**Logic:** the bank is a running, online, non-parametric model of where valid images live.
Taking the **minimum** distance (not the distance to the matching dose) is deliberate — the
prediction must be *some* valid CT image, not necessarily pinned to one specific dose centroid.
That job belongs to the `dose` loss.
**Momentum 0.05** = slow EMA, so centroids are stable estimates rather than reflecting the last batch.

The bank is also used at **inference** via `interpolate()` ([:129-148](src/dose_flow_pipeline.py#L129-L148)),
which linearly interpolates centroids to supply a target e_d for a dose level with no
ground-truth image available — this is what enables prediction to an arbitrary unseen dose.

---

#### 4.6.8 `order` (weight 0.05) — directional / monotonicity loss

```python
losses["order"] = -F.cosine_similarity(
    prediction_condition.ed - source_condition.ed,     # the step actually taken
    target_condition.ed - source_condition.ed,         # the step that should be taken
    dim=1).mean()
```
**Reason:** enforces that the prediction moved **in the right direction** along the dose manifold.
**Logic:** compares two *displacement vectors* in e_d space. The negative sign means minimizing
the loss maximizes cosine similarity, i.e. aligns the vectors. Range `[-1, +1]`: −1 is perfect
alignment, +1 is exactly backwards.
**Why it matters:** without it, a model could reduce the `dose` loss by wandering to the target
embedding along a curved or looping path. This is the loss that most directly fixes the
"107° PCA turn" pathology that motivated DOSE FIX 2 in pretraining. It penalizes direction
independent of magnitude — hence low weight, since it is a shaping term.

---

#### 4.6.9 `smooth` (weight 0.05) — second-order smoothness

```python
pixel_velocity_1 = (pred_mid       - source)   / (mid_dose - source_dose)
pixel_velocity_2 = (pred_two_step  - pred_mid) / (target_dose - mid_dose)
smooth = (pixel_velocity_2 - pixel_velocity_1).abs().flatten(1).mean(dim=1)
```
**Reason:** penalizes **acceleration** — velocity in the first half should match velocity in
the second half.
**Logic:** this is the explicit *straightness* prior of rectified flow. A straight path has
zero acceleration by definition. Straighter paths → larger Euler steps are accurate → fewer
inference steps needed. It is the finite-difference second derivative $d^2x/dd^2 \approx 0$.

---

### 4.7 Numerical safety machinery

This pipeline has unusually heavy NaN/Inf defense, because dividing by small dose gaps and
back-propagating through frozen ViTs under AMP is genuinely fragile:

| Guard | Location | Behaviour |
|---|---|---|
| `_sanitize_velocity` | [:236-241](src/dose_flow_pipeline.py#L236-L241) | `nan_to_num` + clamp to ±20 |
| Non-finite direct velocity | [:473-483](src/dose_flow_pipeline.py#L473-L483) | Zero all other losses, return source as prediction |
| `drop_nonfinite` on midpoint | [:388-390](src/dose_flow_pipeline.py#L388-L390) | Drop the midpoint branch, keep training |
| Non-finite total loss | [trainer:295-318](src/dose_trajectory_trainer.py#L295-L318) | Skip the optimizer step, count consecutive |
| Non-finite gradients | [trainer:324-339](src/dose_trajectory_trainer.py#L324-L339) | Skip step, log the offending parameter name |
| CUDA OOM | [trainer:205-226](src/dose_trajectory_trainer.py#L205-L226) | `empty_cache()`, skip step, continue |
| Hard stop | [trainer:305-314](src/dose_trajectory_trainer.py#L305-L314) | Raise after 20 consecutive non-finite totals |

Diagnostic values logged every step: `max_abs_raw_velocity`, `raw_velocity_finite_frac`,
`raw_velocity_nan_frac`, `raw_velocity_inf_frac`, `nonfinite_direct`,
`nonfinite_midpoint_velocity`, `nonfinite_midpoint_euler`, `midpoint_aux_dropped`.

### 4.8 Inference — `predict()`

[dose_flow_pipeline.py:615-653](src/dose_flow_pipeline.py#L615-L653)

```python
schedule = self._dose_schedule(source_dose, target_dose)
# e.g. 0.05 → 1.00 gives [0.05, 0.10, 0.15, ..., 0.95, 1.00] — every known dose level

for next_value in schedule[1:]:
    next_ed = target_ed if final_step else manifold_bank.interpolate(next_dose, anatomy)
    velocity = model(current, current_dose, next_dose, e_a, current_ed, next_ed)
    current  = current + velocity * (next_dose - current_dose)     # ← Euler step
    current  = current.clamp(0.0, 1.0)
    current_dose, current_ed = next_dose, next_ed
```

**This is explicit Euler integration of the ODE $\frac{dx}{dd} = v_\theta(x, d)$.** The
manifold bank supplies the target e_d at each intermediate dose, so the model always knows
where it is heading even without a ground-truth image at that level. Processing is per-sample
(loop over the batch) because each sample may need a different dose schedule.

---

## 5. Evaluation — All Metrics and Where Results Are Stored

### 5.1 Metrics computed at evaluation

[dose_trajectory_trainer.py:388-515](src/dose_trajectory_trainer.py#L388-L515)

**Pixel-space metrics** (helpers in [pipeline_trainer.py:58-79](src/pipeline_trainer.py#L58-L79)):

| Metric | Formula | Direction |
|---|---|---|
| **PSNR** | $10\log_{10}(1.0^2/\text{MSE})$, `max_val=1.0` | ↑ higher better |
| **SSIM** | Global luminance·contrast·structure, `max_val=1.0` | ↑ (max 1.0) |
| **RMSE** | $\sqrt{\text{MSE}}$ | ↓ lower better |
| **L1** | `F.l1_loss(prediction, target)` | ↓ |

**Embedding-space metrics** (unique to this project):

| Metric | Formula | Meaning |
|---|---|---|
| **`dose_cos`** | $\cos(e_d^{pred}, e_d^{target})$ | Does the output have the target's dose signature? ↑ toward 1 |
| **`anatomy_cos`** | $\cos(e_a^{pred}, e_a^{source})$ | Is anatomy preserved? ↑ toward 1 |
| **`order_cos`** | $\cos(e_d^{pred} - e_d^{src},\ e_d^{tgt} - e_d^{src})$ | Did it move the right direction? ↑ toward 1 |

These three mirror the `dose`, `anatomy`, and `order` training losses, evaluated with
`_encode_no_grad`. They answer a question PSNR cannot: *is the image physically plausible as a
CT scan at the requested dose?*

### 5.2 Per-dose-pair breakdown

Metrics are also aggregated by dose transition ([trainer:446-449](src/dose_trajectory_trainer.py#L446-L449)):
```python
pair_key = f"{source_pct}->{target_pct}"          # e.g. "5->100"
pair_metrics.setdefault(pair_key, []).append((psnr, ssim, rmse, l1, dose_cos, anatomy_cos, order_cos))
```
Default eval pairs ([medsem-dose-trajectory.py:33](medsem-dose-trajectory.py#L33)):
`5-20, 10-25, 20-50, 25-75, 5-100, 20-100`

This spread deliberately tests both **small steps** (5→20) and **extreme jumps** (5→100), plus
mid-range transitions. Logged as:
```
Pair 5->100 | psnr=... ssim=... rmse=... l1=... dose_cos=... anatomy_cos=... order_cos=... n=...
```

### 5.3 Reported results ([README.md](README.md))

| Domain | Dataset | PSNR (dB) | SSIM (%) |
|---|---|---:|---:|
| **In-Domain** | Mayo 2020 | **48.15** | **99.91** |
| **Cross-Domain** | Mayo 2016 | **49.09** | **99.92** |

Evaluated over 19+ simulated dose levels, 5–100% range. The cross-domain result on Mayo 2016
(a dataset never seen in training) being *slightly better* than in-domain is the strongest
evidence for genuine generalization rather than memorization.

Simulation-stage results are in [§2.5](#25-simulation-results-from-readmemd).

### 5.4 Where everything is stored

**Flow model outputs** — `checkpoints/{args.name}/`:
```
checkpoints/{name}/
├── train.log                       # every log_every steps: full loss dict + pred stats
├── test.log                        # evaluation-mode log
├── sample/
│   ├── model-{step}.pt             # {step, model, optimizer, scaler, pipeline_name}
│   └── sample-{step}.png           # 4-panel: source | target | pred | (pred−source)
└── test_dose_flow_{milestone}/
    └── plots/
        └── {sample_name}.png       # per-item 4-panel with PSNR/SSIM/dose_cos in the title
```

`sample_name` format ([dose_trajectory_dataset.py:291-298](data/dose_trajectory_dataset.py#L291-L298)):
`{anatomy}_{patient}_{slice}_{src:03d}to{tgt:03d}` — e.g. `abdomen_L014_slice_0128_025to075`.

**Training log line contents** ([trainer:356-370](src/dose_trajectory_trainer.py#L356-L370)) — every scalar
in the loss dict plus prediction health stats:
`pred_min`, `pred_mean`, `pred_max`, `pred_frac_black` (fraction ≤1e-4),
`pred_frac_white` (fraction ≥1-1e-4). The black/white fractions catch mode collapse — a
model that outputs all-black would show `pred_frac_black` near 1.0.

**Pretraining outputs** — `{output_dir}/`:
```
pretrain_output_.../
├── pretrain_best_ep{NNN}.pth       # best by val loss
├── pretrain_periodic_ep{NNN}.pth   # every 10 epochs
└── embedding_plots/
    ├── epoch_NNN_e_a_pca_selected_patients.png
    ├── epoch_NNN_e_d_pca_selected_patients.png
    ├── epoch_NNN_ea_pca_2patients_per_anatomy.png
    ├── epoch_NNN_ed_pca_lungs_2patients.png
    └── epoch_NNN_ed_pca_abdomen_2patients.png
```
The committed copies of these are in
[PCA_analysis_of_dose_anatomy_features/](PCA_analysis_of_dose_anatomy_features/) — epochs 2, 4, 6, 8, 10.

**Simulation outputs** — see [§2.6](#26-simulation-outputs-on-disk).

### 5.5 Flow model training configuration

[medsem-dose-trajectory.py:41-89](medsem-dose-trajectory.py#L41-L89)

| Setting | Default | Note |
|---|---|---|
| `train_num_steps` | 200 000 | Step-based, not epoch-based |
| `train_batch_size` | 1 | 512×512 + Mamba + frozen ViTs is memory-heavy |
| `train_lr` | 2e-4 | Adam, `betas=(0.9, 0.99)` |
| `max_grad_norm` | 1.0 | Gradient clipping |
| `image_size` | 512 | |
| `model_dim` | 32 | Base U-Net width |
| `save_and_sample_every` | 10 000 | Checkpoint + preview |
| `test_every` | 20 000 | Evaluation cadence |
| `test_after_step` | 100 000 | No eval before this |
| `manifold_momentum` | 0.05 | Centroid EMA |
| `available_doses` | 5,10,…,100 | All 20 levels |
| `seed` | 42 | |

**Optimizer** ([trainer:59-63](src/dose_trajectory_trainer.py#L59-L63)):
```python
Adam([p for p in self.pipeline.parameters() if p.requires_grad], lr=2e-4, betas=(0.9, 0.99))
```
The `requires_grad` filter is what excludes the frozen conditioner — **only the
`DoseConditionedUNet` is trained.** `beta2=0.99` (rather than 0.999) gives faster adaptation
of the second-moment estimate, useful when gradient scale varies with the sampled dose gap.
**No LR scheduler here** — constant LR with AMP + gradient clipping.

---

## 6. End-to-End Data Flow (One Picture)

```
┌─ PHASE 1: SIMULATION ────────────────────────────────────────────────────┐
│                                                                          │
│  HDCT DICOM (100%)     LDCT DICOM (25%, real)                            │
│        │                       │                                         │
│        └───────┬───────────────┘                                         │
│                ▼                                                         │
│      diff_stack = LDCT − HDCT     ← REAL scanner noise texture           │
│                ▼                                                         │
│      Calibrate:  σ_elec = clip(0.12·σ_tot, prior)·0.5                    │
│                  K_q    = (σ_tot² − σ_elec²)·0.25                        │
│                ▼                                                         │
│      Tune quantum_scale by 18-step binary search @ 25% (max PSNR)        │
│                ▼                                                         │
│      For d in {5%,...,100%}:                                             │
│         σ_q = √(K_q/d)·scale ;  σ_e = const                              │
│         noise_q = normalize(real_diff[i]) · σ_q     ← texture preserved  │
│         noise_e = renorm(gaussian_blur(N(0,σ_e)))   ← anatomy-specific   │
│         sim = HDCT + taper(d)·(noise_q + noise_e)                        │
│         (25% and 100% use real anchors + sub-HU jitter)                  │
│                ▼                                                         │
│      {anatomy}/{patient}/{d%}/slice_NNNN.npy   ← 20 doses, aligned       │
└──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─ PHASE 2: PRETRAINING ───────────────────────────────────────────────────┐
│  slice.npy → window(WL=40,WW=400) → [0,255] → 512×512                    │
│      ├──► MedSAM ViT-B (FROZEN) → (B,256,64,64)                          │
│      │        └─► MultiHeadSpatialPool (TRAIN) ──► e_a (B,256)           │
│      └──► timm ViT-B/16 (FROZEN) → (B,768)                               │
│               └─► head1 (TRAIN) ─────────────────► e_d (B,1024)          │
│                                                                          │
│  Losses:  L_contra(e_a)          1.0   SupCon, τ=0.07                    │
│         + λ_c·L_consis(e_d)   0.05→0.3 exp(-5·Δdose) target              │
│         + 0.5·L_div(attn)        0.5   relu(cos−0.1)                     │
│         + 0.5·L_aux(e_a)         0.5   CrossEntropy anatomy              │
│         + 1.0·L_dose(e_d)        1.0   MSE + Sigmoid                     │
│         + 0.3·L_conf(GRL(e_a))   0.3   ADVERSARIAL — strips dose from e_a│
│         + 0.1·L_reg(e_d)         0.1   ‖e_d‖ → 1                         │
│  Adam(2e-4 / 2e-5), WarmupCosine, AMP, accum=2, clip=1.0                 │
└──────────────────────────────────────────────────────────────────────────┘
                 │  pretrain_best_ep{NNN}.pth  (frozen from here on)
                 ▼
┌─ PHASE 3: DOSE FLOW ─────────────────────────────────────────────────────┐
│  (source@d_s, target@d_t, mid@d_m)  d_s < d_m < d_t, same slice          │
│      window(WL=-500,WW=3000) → [0,1] → 512×512                           │
│                 ▼                                                        │
│  Conditioner (FROZEN Phase-2) → e_a, e_d for source/target/mid           │
│                 ▼                                                        │
│  α~U(0,1);  x_α = (1−α)x_s + αx_t ;  d_α = d_s + α(d_t−d_s)              │
│                 ▼                                                        │
│  DoseConditionedUNet(x_α, d_α, d_t, e_a, e_d_α, e_d_t) → v = dx/dd       │
│     cond = MLP(d_s,d_t,Δd) + Lin(e_a) + Lin(e_d_s) + Lin(e_d_t)          │
│     FiLM-ResNet (SiLU/GroupNorm/WS-Conv) + Mamba SS2D (adaLN-Zero)       │
│                 ▼                                                        │
│  target_v = (x_t − x_s)/(d_t − d_s)     ← constant: STRAIGHT path        │
│                                                                          │
│  Losses:  1.00·velocity     MSE(v_pred, v_target)                        │
│         + 1.00·l1           endpoint pixel accuracy                      │
│         + 0.50·ssim         structural fidelity                          │
│         + 0.30·dose         1−cos(e_d_pred, e_d_tgt)                     │
│         + 0.30·consistency  |2-step − direct|  → path independence       │
│         + 0.10·anatomy      1−cos(e_a_pred, e_a_src) → no hallucination  │
│         + 0.10·manifold     min dist to EMA dose centroids               │
│         + 0.05·order        −cos(Δe_d_pred, Δe_d_tgt) → right direction  │
│         + 0.05·smooth       |v₂ − v₁| → zero acceleration                │
│  Adam(2e-4, β=(0.9,0.99)), AMP, clip=1.0, 200k steps, bs=1               │
└──────────────────────────────────────────────────────────────────────────┘
                 │
                 ▼
┌─ INFERENCE ──────────────────────────────────────────────────────────────┐
│  schedule = [d_src, ...all known doses..., d_tgt]                        │
│  for next_d in schedule[1:]:                                             │
│      next_ed = manifold_bank.interpolate(next_d, anatomy)                │
│      v       = model(x, d, next_d, e_a, e_d, next_ed)                    │
│      x       = clamp(x + v·(next_d − d), 0, 1)      ← EULER STEP         │
│                                                                          │
│  Metrics: PSNR, SSIM, RMSE, L1 | dose_cos, anatomy_cos, order_cos        │
│  Aggregated overall AND per dose-pair (5→20, 10→25, 20→50, 25→75,        │
│                                        5→100, 20→100)                    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Summary of the Design Logic

**Why simulation?** The dataset gives you 2 dose levels. A variable-dose model needs many.
Simulating in the image domain with *real* difference-image texture beats projection-domain
(ASTRA) simulation by ~60 dB, because ASTRA's reconstruction roundtrip error alone (116 HU)
dwarfs the noise being modeled (15 HU).

**Why two embeddings?** To change dose without changing anatomy, you must be able to *name*
those two factors separately. The GRL adversarial loss is what actually forces the separation —
without it e_a would silently absorb noise level.

**Why flow instead of diffusion?** Diffusion starts from an isotropic Gaussian prior — physically
wrong for CT and requiring many steps. Dose flow's trajectory is *physical*: every intermediate
state is a real acquirable image, the path is short, and the model is conditioned on continuous
dose so it interpolates to unseen levels for free.

**Why nine losses?** Three tiers:
- **Pixel accuracy** (velocity, l1, ssim) — is the output correct?
- **Semantic validity** (dose, anatomy, manifold) — is it a *plausible CT image at the right dose*?
- **Trajectory geometry** (consistency, order, smooth) — is the velocity field a well-defined,
  straight, direction-correct ODE flow? This tier is what makes zero-shot dose generalization work.
