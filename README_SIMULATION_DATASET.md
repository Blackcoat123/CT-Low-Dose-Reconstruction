# Dose Simulation and Dataset Construction

### `simulation_code/simulation.py` (v3.0) → `mayo_dataset_2020_Simulated`

Complete description of how the multi-dose CT dataset is generated: the projection-domain
noise physics, the estimated projection→image transfer operator, the statistical estimation
framework and why each parameter is assigned to the estimator it uses, the identifiability
argument that makes a two-component split recoverable from a single dose observation, the
dose-dependent Poisson:Gaussian composition, the validation suite, and how the resulting
`.npy` archive is consumed by both training phases.

This document describes *what is happening and why*, at the level required for a Methods
section. Line references are given only so claims can be checked.

> **Version note.** This describes **v3.0** (`simulation.py`). The predecessor
> `simulation_com.py` (v2.0) is retained in the repository for ablation. §3 gives a
> point-by-point comparison; every v2.0 heuristic that v3.0 removes is named explicitly.

---

## Table of Contents

1. [Why a Simulated Dataset Is Necessary](#1-why-a-simulated-dataset-is-necessary)
2. [Why Image-Domain Injection, Not Projection-Domain Reconstruction](#2-why-image-domain-injection-not-projection-domain-reconstruction)
3. [What Changed in v3.0, and Why](#3-what-changed-in-v30-and-why)
4. [The Projection-Domain Physics](#4-the-projection-domain-physics)
5. [The Transfer Operator T](#5-the-transfer-operator-t)
6. [Identifiability: Extra Equations from One Dose](#6-identifiability-extra-equations-from-one-dose)
7. [The Estimation Framework](#7-the-estimation-framework)
8. [The Calibration Cascade](#8-the-calibration-cascade)
9. [Noise Composition Across the Dose Axis](#9-noise-composition-across-the-dose-axis)
10. [The Forward Model](#10-the-forward-model)
11. [Validation Suite](#11-validation-suite)
12. [Dataset Structure and Consumption](#12-dataset-structure-and-consumption)
13. [Reproduction](#13-reproduction)
14. [Claims and Limitations](#14-claims-and-limitations)

---

## 1. Why a Simulated Dataset Is Necessary

### 1.1 The data problem

The method in this work — learning a continuous velocity field `v(x, d) = dx/dd` along the
dose axis — requires **pixel-aligned observations of the same patient at many dose levels**.
That data cannot be acquired:

- **Ethical.** Scanning one patient 20 times at different doses is not permissible.
  Radiation dose is cumulative and the marginal scan carries risk with no diagnostic benefit.
- **Physical.** Even if permitted, sequential scans are not pixel-aligned. Breathing,
  cardiac motion, peristalsis, and repositioning mean slice *k* of scan 1 and slice *k* of
  scan 2 are different anatomy. The alignment the flow formulation depends on is destroyed.

The Mayo Clinic 2020 dataset provides what is realistically obtainable: **two** dose levels
per patient — a full-dose acquisition (HDCT) and a quarter-dose reconstruction (LDCT, 25 %)
from the same raw projection data, and therefore genuinely pixel-aligned.

Two levels suffice to train a fixed 25 %→100 % denoiser. They are **not** enough to learn a
dose-continuous velocity field, which needs supervision distributed across the whole axis.
The simulation closes that gap: it turns a real 2-point pair into a **20-point trajectory**,
aligned by construction because every level is generated from the same HDCT slice.

### 1.2 What the real pair contributes

```
                 ┌──────────────────────────────────────────────┐
   HDCT  ───────▶│  the image every dose level is built from     │
                 └──────────────────────────────────────────────┘
                                    │
   LDCT 25% ────▶ difference  n = LDCT − HDCT
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          ▼                         ▼                         ▼
   NOISE TEXTURE            CALIBRATION TARGET        VALIDATION REFERENCE
   real scanner             σ, NPS, ROI variances     simulated 25% is
   correlations             identify every            compared against the
   sampled directly         parameter of T            real 25% acquisition
```

The real LDCT is never copied into the dataset (a change from v2.0 — see §3). It is used
**only** as the source of noise texture and as the calibration and validation reference.

---

## 2. Why Image-Domain Injection, Not Projection-Domain Reconstruction

The textbook approach is projection-domain: forward-project to a sinogram, add Poisson noise
at reduced dose, reconstruct with FBP. Libraries such as **ASTRA** implement this. This
pipeline deliberately does not, for three measured reasons:

| Failure | Magnitude | Consequence |
|---|---|---|
| FBP round-trip error with **zero** noise added | PSNR ≈ 30.8 dB ⇒ ≈ **116 HU** base error | The simulation artefact is ≈ **8× larger** than the ≈15 HU effect being modelled |
| Simulated noise magnitude | σ ≈ **153 HU** vs real σ ≈ **15 HU** | Off by an order of magnitude |
| Noise texture | Idealised Poisson forward model | Cannot reproduce vendor kernel correlation, ring structure — the very thing a network learns |

Correct projection-domain simulation needs the scanner's true geometry, bowtie filter,
detector response, tube-current modulation, and the vendor's proprietary reconstruction
kernel. None are published for clinical scanners, so the forward model is necessarily a guess.

**The reframing adopted here.** Rather than model the physics that *produces* the noise,
**sample the noise the real scanner actually produced** and rescale it by the physical law
governing its magnitude. The difference image `LDCT − HDCT` is a direct observation of real
scanner noise at 25 % dose, carrying true spatial correlations, ring artefacts and frequency
content for free — no forward model required.

> **v3.0's contribution.** v2.0 stopped there and rescaled by a fitted scalar. v3.0 keeps the
> sampled texture but replaces the scalar with an **estimated variance transfer operator**
> derived from the actual projection→image physics. We get the authenticity of sampling
> *and* a principled, physics-derived magnitude law.

---

## 3. What Changed in v3.0, and Why

### 3.1 The five removals

| # | v2.0 (`simulation_com.py`) | Why it was a problem | v3.0 (`simulation.py`) |
|---|---|---|---|
| 1 | **25 % anchor special-cased** — returned the *real LDCT slice* + jitter | Two of twenty levels were categorically different objects. Validating "simulated 25 % vs real 25 %" was near-tautological: it compared the real slice against itself plus sub-HU jitter | Simulated by the same model as every other dose. The 25 % validation becomes a **genuine test** |
| 2 | **100 % anchor special-cased** — HDCT + two hand-built jitters, one masked to out-of-CT-window pixels | Representation-driven, not physical. Nothing in detector physics motivates perturbing only out-of-window pixels | The model's own prediction of a full-dose acquisition, continuous with 95 % by construction |
| 3 | **`high_dose_taper_factor`** = `((1−d)/0.75)^p`, p = 2.00 lungs / 0.70 abdomen | Hand-chosen for embedding smoothness, not derived. Made everything above 25 % systematically less noisy than physics predicts | **Deleted.** The high-dose roll-off *emerges* from the fitted transfer operator |
| 4 | **`σ_e = 0.12 × σ_total`** fixed split | An assumed constant. Cannot express that the composition ratio *moves with dose* | Estimated from data by two independent methods (§6) |
| 5 | **`ELECTRONIC_NOISE_SCALE = 0.5`**, and hard clipping to an anatomy range | A fudge factor; clipping is an improper prior (infinite density at the boundary) | Proper Gaussian priors, MAP estimation (§7.3) |

### 3.2 Why the taper is no longer needed — the core structural argument

This is the single most important change, so it is worth stating precisely.

**v2.0's model was** `σ(d) = √(K/d + σ_e²)`. At `d = 1` this is **strictly positive**:

```
σ(1.0) = √(K + σ_e²)  >  0
```

But v2.0 *defined* the 100 % level as `HDCT + tiny jitter`, i.e. σ ≈ 0. So the model and the
dataset disagreed at exactly one point, leaving a **discontinuity between 95 % and 100 %**.
The taper was a patch: force the noise to zero as `d → 1` so the sequence meets the copied-in
HDCT smoothly.

```
        v2.0                                  v3.0
   σ                                     σ
   │╲                                    │╲
   │ ╲___ model says σ(1)>0              │ ╲___
   │     ╲                               │     ╲___
   │      ╲  ← taper forced              │         ╲___  ← model evaluated
   │       ╲    down to 0                │             ╲    at d=1, no patch
   │        ●  ← but 100% was            │              ●
   └─────────┴──── d=1   HDCT copy       └──────────────┴──── d=1
     DISCONTINUITY PATCHED BY HAND         CONTINUOUS BY CONSTRUCTION
```

In v3.0 there is nothing to patch. `T` is evaluated at `d = 1` exactly as at any other dose
and returns the residual full-dose noise the fitted detector floor implies. Verified on the
test phantom:

```
d=0.85  σ=7.635      d=0.95  σ=7.182
d=0.90  σ=7.399      d=1.00  σ=6.982      ← smooth, monotone, no step
```

---

## 4. The Projection-Domain Physics

[simulation.py:307](simulation_code/simulation.py#L307)

### 4.1 Where the statistics actually live

Poisson and Gaussian statistics are properties of the **detector**, i.e. the projection
domain. A CT image is a *filtered backprojection* of those measurements. Treating image noise
as directly Poisson is a category error — this is what v3.0 fixes.

A detector element receiving `N₀·d` incident photons through attenuation path `p` measures

```
N ~ Poisson(N₀ · d · e^(−p))   +   read-out ~ Normal(0, σ_e²)
```

CT reconstruction operates on the **line integral** `p̂ = −log(N / N₀d)`. Propagating variance
through the logarithm (delta method: `Var[g(N)] ≈ g'(N)² · Var[N]`, with `g'(N) = −1/N`):

```
                    1              Var[N]        N          1
var_quantum   =  ─────  · Var[N] = ──────  =  ─────  =  ─────────────
                   N²                N²         N²        N₀ d e^(−p)

                    1                        σ_e²
var_electronic =  ─────  · σ_e²        =  ───────────────
                   N²                      (N₀ d e^(−p))²
```

Generalising the dose exponents so they can be **estimated rather than assumed**
([simulation.py:335](simulation_code/simulation.py#L335)):

```
var_quantum(p, d)    = (1 / N_full) · d^(−α_q)          α_q ≈ 1   (theory: exactly 1)
var_electronic(p, d) = (σ_e² / N_full²) · d^(−α_e)      α_e ≈ 2   (theory: exactly 2)

where  N_full = N₀ · e^(−p)
```

### 4.2 The two facts that drive everything

> **FACT 1 — different DOSE exponents.**
> ```
> var_quantum    ~ d^(−1)
> var_electronic ~ d^(−2)
> ```
> The electronic term grows **faster** as dose falls. Therefore the Poisson:Gaussian ratio
> is **dose-dependent** — it is not a fixed split. This is why v2.0's constant 12 % cannot be
> right, and it is the basis of §9.

> **FACT 2 — different ATTENUATION exponents.**
> ```
> var_quantum    ~ e^(+p)     (one power of transmission)
> var_electronic ~ e^(+2p)    (two powers — divided by N²)
> ```
> Both grow with attenuation but at **different rates**. This is what makes the two
> components separable from a *single* dose observation using ROIs at different local
> attenuation. It is the basis of §6.1.

Without Fact 2, a one-dose split would be unidentifiable and we would be forced back onto an
assumption. Fact 2 is what turns v2.0's heuristic into v3.0's estimate.

### 4.3 The dimensionless read-out floor

`σ_e_proj` is expressed in **units of √photons**, so it is dimensionless with respect to the
nominal flux `N₀` ([simulation.py:243](simulation_code/simulation.py#L243)):

```
var_e     σ_e_proj²
───── =  ────────────────────────
var_q     N_full · d^(α_e − α_q)
```

It reads directly as *"the read-out noise equals the shot noise of `σ_e_proj²` photons."*
This matters practically: `N₀ = 2×10⁵` is nominal, and its arbitrary value is absorbed by the
fitted gains, so the model is insensitive to it. During development an earlier
parameterisation put `σ_e_proj` on a raw electron scale, which produced an electronic share
of 0.04 % — physically absurd. The dimensionless form makes the prior interpretable and the
estimate stable.

---

## 5. The Transfer Operator T

[simulation.py:378](simulation_code/simulation.py#L378)

### 5.1 Why a scalar will not do

FBP is linear, so noise propagates through the ramp filter and backprojection. For a
stationary field the variance transfer is a **weighted integral over spatial frequency**:

```
              1     ⌠ f_nyq
var_img  =  ─────   ⎮        |H(f)|² · NPS_proj(f)  df
             2π     ⌡ 0
```

Not a scalar multiply. `H(f)` is the reconstruction kernel — ramp times apodisation — and the
integral's value depends on the **shape** of the projection-domain spectrum, not only its
magnitude. Two noise sources with equal projection variance but different spectra transfer to
*different* image variances.

### 5.2 Two paths, two spectra, two gains

This is the key modelling decision. The two components do not enter reconstruction
identically:

```
   QUANTUM PATH                          ELECTRONIC PATH
   ────────────                          ───────────────
   white at the detector                 correlated by the read-out chain
   NPS_proj(f) = 1                       NPS_proj(f) = 1/(1 + (f/f_c)²)
   (flat)                                (Lorentzian, f_c = 0.18)

   ramp weights by |f| →                 ramp suppresses its DC content →
   HIGH frequencies dominate             relatively more at LOW frequency

           │                                       │
           ▼                                       ▼
       G_q = ∫|H|²·1 df                    G_e = ∫|H|²·L(f) df
           │                                       │
           └──────────────┬────────────────────────┘
                          ▼
     σ_img(d) = √( β_q·G_q·var_q(d)  +  β_e·G_e·var_e(d) )
```

The Lorentzian is the transform of an exponential spatial autocorrelation, which is what
detector crosstalk and finite amplifier bandwidth produce
([simulation.py:439](simulation_code/simulation.py#L439)).

**The reconstruction kernel** ([simulation.py:421](simulation_code/simulation.py#L421)) is
ramp × Butterworth apodisation:

```
                         |f|
   |H(f)|  =  ────────────────────────────
              1 + (|f| / f_cutoff)^(2·order)
```

The ramp `|f|` is exact for FBP. Clinical scanners apodise it to control noise; a Butterworth
window with **fitted** cutoff and order covers the standard vendor kernels without needing
their proprietary definitions.

### 5.3 Why the taper falls out for free

The high-dose roll-off that v2.0 imposed by hand is now a *consequence* of this structure. As
`d → 1`, `var_q ~ d^(−1)` and `var_e ~ d^(−2)` both decrease toward their minimum, and the
combination through fixed gains yields a smooth monotone decline that reaches a small,
non-zero residual at full dose — exactly the physical expectation, since real full-dose CT is
not noiseless. **Nothing is forced to zero, so nothing needs a patch.**

Verified separability of the two bases on the test phantom (they must be distinguishable for
§6.2 to work at all):

```
  f       quantum_norm   electronic_norm    ratio
  0.010     0.00163         0.00562         0.29
  0.261     0.89554         1.00000         0.90
  0.700     0.05526         0.01187         4.66
  correlation of normalised bases = 0.81   (distinguishable, not collinear)
```

---

## 6. Identifiability: Extra Equations from One Dose

**The problem.** One observed dose gives one scalar σ — one equation, two unknowns
(`κ_e` and the scale). Not identifiable. v2.0 resolved this by *assuming* `σ_e = 0.12·σ_total`.
v3.0 finds **two independent sources of additional equations**.

### 6.1 Source A — multi-ROI attenuation regression

[simulation.py:541](simulation_code/simulation.py#L541)

**Physical basis.** From Fact 2 (§4.2), the two components scale differently with local
attenuation. Working in `u = exp(+p_local)` (median-normalised), local ROI variance obeys

```
var_local(u)  ≈  a · u  +  b · u²
                 ↑        ↑
            quantum   electronic
```

Regressing many ROIs at different local attenuation therefore yields **many equations from a
single dose acquisition**, and

```
κ_e  =  b / (a + b)      evaluated at the median ROI (u = 1)
```

**Four safeguards**, each fixing a failure observed during development:

| Safeguard | Line | Problem it prevents |
|---|---|---|
| ROI homogeneity screen (σ_HU < 120) | [:585](simulation_code/simulation.py#L585) | A tissue boundary inside the window contaminates variance with *structure*, not noise |
| Air rejection (mean HU > −900) | [:588](simulation_code/simulation.py#L588) | No photons attenuated ⇒ no meaningful local statistics |
| **NNLS** instead of ordinary least squares | [:637](simulation_code/simulation.py#L637) | Both coefficients are variances, hence non-negative. Unconstrained LS returns a negative coefficient cancelling against the other — meaningless split, and it produced **R² = −12.7** in testing |
| Conditioning + degeneracy guards | [:633](simulation_code/simulation.py#L633), [:620](simulation_code/simulation.py#L620) | If ROIs span too narrow an attenuation range the columns are collinear and any split is numerical noise. **Declines rather than reporting an artefact** |

**A calibration detail that mattered.** The path proxy uses a **60 mm effective chord**
([simulation.py:233](simulation_code/simulation.py#L233)), not a true ~250 mm patient chord.
With a full chord, `exp(path)` spans three orders of magnitude, the `u²` column dominates
completely, and NNLS loads the entire signal onto one coefficient. Only the *relative*
spacing of `u` across ROIs matters for the separation, so a shorter chord preserves the
information while keeping the design matrix conditioned.

Result on a phantom with genuinely attenuation-dependent noise: **R² = 0.952**, κ_e = 0.412.

### 6.2 Source B — NPS two-basis spectral separation

[simulation.py:718](simulation_code/simulation.py#L718)

**Physical basis.** From §5.2 the two components have different spectral signatures after
reconstruction. Fitting the measured NPS with a two-basis model separates them again —
**independently of Source A**, through a completely different mechanism.

```
NPS_model(f; κ_e) = |H(f)|² · [ (1 − κ_e)·1  +  κ_e·L(f) ]
```

**Why the likelihood is on log-NPS.** A spectral estimate averaged over `n` ROIs is
approximately χ² with `2n` degrees of freedom, which for large `n` is close to log-normal.
A Gaussian likelihood on **log**-NPS is therefore the actual maximum-likelihood criterion,
not a convenience. The scale is profiled out by mean-centring, since only the *shape*
identifies the mix.

**The two-stage profile fit — a real bug this uncovered.** Fitting `{κ_e, cutoff, order}`
jointly **does not work**, and the reason is structural rather than numerical:

```
log NPS(f) = log|H(f)|²           +  log[ (1 − κ_e) + κ_e·L(f) ]
             └────────┬────────┘      └───────────┬───────────┘
             LARGE additive term          SMALL term, ~10× less
             shape set by {cutoff, order}  log-amplitude
```

Measured signal amplitudes confirmed the imbalance:

```
  κ_e = 0.05  →  signal amplitude 0.048
  κ_e = 0.18  →  signal amplitude 0.184
  κ_e = 0.40  →  signal amplitude 0.469
```

A joint optimiser spends the kernel's freedom absorbing the mix signal and slides κ_e onto a
bound — which is exactly what happened, **even on a phantom whose noise came from the model's
own kernel family**. The fix is a **profile likelihood**: concentrate out the nuisance
parameters before estimating the parameter of interest.

```
   STAGE 1                              STAGE 2
   ───────                              ───────
   Fit {cutoff, order} ALONE      →     Fit κ_e ALONE
   at fixed neutral mix κ_e=0.05        with kernel FROZEN
   3 multi-starts, Nelder-Mead          bounded scalar minimisation
   captures dominant spectral shape     small residual shape no longer
                                        competing with a larger free term
```

After the fix, ground-truth recovery on a model-family phantom:

| Parameter | True | Recovered |
|---|---|---|
| κ_e | 0.18 | **0.110** |
| kernel order | 2.00 | **1.940** |

**Bound-railing detection** ([simulation.py:831](simulation_code/simulation.py#L831)): an
estimate sitting on its constraint boundary is not an estimate — it means the likelihood kept
improving in a direction the physics forbids. Such fits are flagged **invalid** so fusion
falls back on the other source, rather than silently propagating a boundary artefact.

### 6.3 Fusion and the agreement check

[simulation.py:1380](simulation_code/simulation.py#L1380)

```
if both valid:   κ_e = weighted mean, weight_A = R², weight_B = 1.0
                 agreement = clip(1 − |κ_A − κ_B| / 0.75, 0, 1)
elif one valid:  use it, agreement = NaN
else:            fall back on the ANATOMY PRIOR prediction — evaluate the
                 projection model at the prior read-out floor and read off the
                 electronic share it implies
```

Two points worth stating for the paper:

1. **The agreement score is a genuine internal consistency check.** Two different physical
   mechanisms — attenuation scaling and spectral shape — should agree if the model is right.
   It is bounded in [0,1] so it can be averaged across a cohort (an earlier relative-difference
   form could go negative and was not meaningful).
2. **Even the fallback is physically derived.** It evaluates the projection model at the
   anatomy prior rather than reinstating a hard-coded constant — v2.0's 12 % does not reappear
   anywhere in v3.0.

---

## 7. The Estimation Framework

Each parameter is estimated by the method **its own structure justifies**. This mapping is
the methodological core of the script and is exported to `estimator_assignment.csv` with its
full reasoning ([simulation.py:1847](simulation_code/simulation.py#L1847)).

### 7.1 Binary search — for the monotone scalar root

**Assigned to: `κ_e`** ([simulation.py:878](simulation_code/simulation.py#L878))

Raising κ_e moves variance from the quantum path (dose exponent α_q) to the electronic path
(α_e > α_q). Because the paths scale differently with dose, the anchor-to-reference noise
**ratio** is strictly monotonic in κ_e. Verified:

```
  κ_e=0.005 → σ=3.399e-03      κ_e=0.378 → σ=2.689e-03
  κ_e=0.191 → σ=3.064e-03      κ_e=0.750 → σ=1.705e-03
  strictly monotone: True
```

> **Why bisection and not MLE here.** A strictly monotone scalar equation has exactly one
> root. Bisection converges geometrically (bracket halves every iteration), needs no
> derivatives, and cannot land in a local minimum. MLE would need an iterative search with a
> convergence criterion and could stall on a flat likelihood ridge; for a 1-D monotone root it
> offers **nothing** bisection does not already give, at higher cost. This is the textbook
> case *for* bisection — which is precisely why it is used here and not in §7.2 or §7.3.

**The scale-invariance fix — a real bug.** Bisecting on raw σ **does not work**, because the
gains carry arbitrary units, so the bracket generally does not contain the target at all.
Testing showed the target σ=15.0 against an achievable bracket of [0.00127, 0.00135] — a
100 % failure rate. The fix is to bisect on a **shape-invariant ratio**:

```
              σ_img(anchor)                    where reference = min(1, 2×anchor)
R(κ_e)  =  ──────────────────
            σ_img(reference)
```

Any common gain factor **cancels**, so `R` depends only on the component *mix*, never on the
scale. This cleanly separates concerns: bisection owns the mix, the gains and final rescale
own the level. Now converges in **16–22 iterations**.

### 7.2 Maximum likelihood — for non-monotone and coupled parameters

**Assigned to: `n_eff`** ([simulation.py:972](simulation_code/simulation.py#L972))

Reconstructed CT noise is spatially correlated — neighbouring pixels are not independent
because each is a weighted sum of overlapping rays. `n_eff` quantifies that: the number of
independent samples an ROI variance estimate effectively contains. It sets the **variance of
the variance**.

> **Why MLE and not bisection.** `n_eff` is not identified by matching any single moment — it
> is identified by the **dispersion** of local variance estimates across ROIs. Under the
> standard result that a sample variance from `n_eff` independent normals is scaled-χ² with
> `n_eff − 1` d.o.f., the likelihood of the observed collection of ROI variances has an
> **interior maximum** and is non-monotone. There is no sign change for bisection to bracket.
> MLE maximises that χ² likelihood directly.

**Assigned to: `β_q`, `β_e`, `kernel_cutoff`, `kernel_order`**
([simulation.py:1038](simulation_code/simulation.py#L1038))

The gains are a **coupled pair**: raising β_q and lowering β_e can leave total variance
unchanged while altering spectral shape. Only the joint likelihood over the whole frequency
axis separates them — neither bisection (1-D, monotone) nor a moment match (one equation) can.

**The (log total, logit mix) reparameterisation — a real bug.** Fitting two free positive
gains let the simplex drive one to its floor (`β_q = 1e-09`) and compensate with the other —
a "solution" carrying no mix information that silently discards one physical component. The
fix:

```
   β_q = (1 − share_e) · total          total   = exp(log_total)
   β_e =      share_e  · total          share_e = sigmoid(logit_mix), clipped to [0.005, 0.995]
```

Two benefits: the near-degenerate total-variance direction is factored out, and the mix is
bounded in (0,1) **by construction** so the optimiser cannot leave the admissible region. The
clip keeps it off the exact endpoints, because a single-component fit is a modelling
statement the data cannot support — both sources are known to be present. After the fix,
`β_q = 1.02e+02` instead of the 1e-09 floor.

### 7.3 Bayesian MAP — for weakly identified parameters

**Assigned to: `α_e`, `α_q`, `σ_e_proj`** ([simulation.py:1129](simulation_code/simulation.py#L1129))

| Parameter | Prior | Why a prior is required |
|---|---|---|
| `α_e` | N(2.0, 0.35²), bounds [1.2, 2.8] | **Weakly identified.** A dose exponent describes the curve *between* doses; we observe **one** dose. Raw MLE would return a confident value determined by numerical noise |
| `α_q` | N(1.0, 0.08²), bounds [0.85, 1.25] | Poisson statistics fix this at *exactly* 1.0. The tight prior prevents model error being absorbed into a physically wrong exponent |
| `σ_e_proj` | N(75, 25²) lungs / N(55, 20²) abdomen | Genuine literature prior knowledge per anatomy. v2.0 encoded it by **clipping to a range** — an improper prior with infinite density at the boundary and zero outside. A Gaussian expresses the same belief smoothly and lets strong evidence override it |

> **Why MAP and not MLE.** MLE on a weakly identified parameter returns a confident answer
> with no support: the likelihood is nearly flat, so the maximiser is set by numerical noise.
> MAP regularises with explicit, stated beliefs — and the reported posterior curvature says
> honestly how much the single observation actually constrains α_e.

**The double-counting fix — a real bug.** The MAP objective originally *also* penalised the
distance between modelled and data-driven κ_e. That double-counts: the mix is already owned
by bisection. Decomposing the objective showed the κ term (σ=0.06) overwhelming the α_e prior,
so α_e was being used to chase a κ_e target it **cannot reach through a dose exponent**:

```
  α_e    κ_modelled   nll_κ    nll_prior   total
  2.00     0.0319      5.00      0.000      5.00
  2.50     0.0618      3.55      1.020      4.57
  2.80     0.0908      2.38      2.612      4.99   ← rails to the bound
```

Removing the term:

| | Before | After | Theory |
|---|---|---|---|
| α_e | **2.800** (railed) | **2.026** | 2.0 |
| α_q | — | **1.067** | 1.0 |

**Posterior width reporting** ([simulation.py:1228](simulation_code/simulation.py#L1228)): a
Laplace approximation gives the posterior std of α_e. Observed **0.357 against a prior std of
0.35** — meaning the single dose observation added *essentially nothing*, and α_e is
prior-driven. That is worth admitting in the paper rather than hiding.

### 7.4 Summary table

| Parameter | Estimator | One-line justification |
|---|---|---|
| `κ_e` | **Binary search** | Strictly monotone 1-D root on a scale-invariant ratio |
| `n_eff` | **MLE** (χ² on ROI variances) | Identified by dispersion; non-monotone, interior maximum |
| `β_q`, `β_e` | **MLE** (Nelder-Mead, log-NPS) | Coupled 2-D pair; only the joint spectral likelihood separates them |
| `cutoff`, `order` | **MLE** (profile, stage 1) | Multivariate; dominant additive term in log-NPS |
| `α_e` | **Bayesian MAP** (loose prior) | Weakly identified from one dose; posterior width reported |
| `α_q` | **Bayesian MAP** (tight prior) | Poisson theory fixes it; prevents absorbing model error |
| `σ_e_proj` | **Bayesian MAP** (anatomy prior) | Real literature knowledge; proper prior replaces v2.0's clipping |
| κ_e initialisation | **NNLS regression + NPS fit** | Supplies the extra equations that make the split identifiable |

---

## 8. The Calibration Cascade

[simulation.py:1339](simulation_code/simulation.py#L1339). Per patient, in the order the
physics dictates:

```
 STEP 1  MEASURE
         σ_observed = std(LDCT − HDCT) over all slices
         mean_path  = mean(μ) × 250 mm
                │
 STEP 2  SOURCE A ──────────────────────────────┐
         multi-ROI attenuation regression (NNLS) │
         → κ_e^A, R²,  valid?                    │
                │                                │  two INDEPENDENT
 STEP 3  SOURCE B ──────────────────────────────┤  estimates of the
         NPS → two-stage profile MLE             │  same quantity
         → κ_e^B, cutoff, order,  valid?         │
                │                                │
         FUSE ◀─────────────────────────────────┘
         κ_e_data = R²-weighted mean;  agreement = 1 − |κ_A − κ_B|/0.75
                │
 STEP 4  MLE  → n_eff                       (ROI variance dispersion)
                │
 STEP 5  MLE  → β_q, β_e                    (log-NPS, logit-mix parameterisation)
                │
 STEP 6  BISECTION → κ_e                    (scale-invariant ratio target)
         _apply_mix(κ_e): rewrite gains as (1−κ_e, κ_e)×total, PRESERVING scale
                │
 STEP 7  MAP  → σ_e_proj, α_q, α_e          (priors; no κ_e term — see §7.3)
         + Laplace posterior std of α_e
                │
 STEP 8  UNIT RESCALE + HONEST VERIFICATION
```

### 8.1 Why STEP 8 is reported the way it is

The gains carry arbitrary units (`N₀` is nominal), so a single common factor is **required**
to put σ in HU. That factor is a *unit conversion*, not a fit: one degree of freedom fixed by
one measurement. It **cannot** compensate a wrong component mix or a wrong dose exponent —
both are already fixed by STEPS 5–7.

> **Honest reporting.** Because this rescale forces the anchor σ to match *exactly*, the
> post-rescale error is identically zero and carries **no information**. An earlier version
> reported "error 0.000 %" as if it were a result — it was a tautology. v3.0 logs an explicit
> note that the anchor level is fixed by construction, and directs the reader to the
> **informative** checks: cross-method κ_e agreement and NPS correlation. The convergence
> flag tests the *shape* of the dose response, not the level the rescale fixes.

### 8.2 A complete worked run

Real output on a phantom with attenuation-dependent noise, true κ_e = 0.18:

```
observed sigma @ 25% = 15.000 HU, mean path = 1.543
[multi-ROI ] kappa_e = 0.4118  (R^2 = 0.952, n = 66, valid)
[spectral  ] kappa_e = 0.1140  (kernel cutoff = 0.178, order = 1.92)
[fused     ] kappa_e = 0.2592  (cross-method agreement = 0.603)
[MLE       ] n_eff = 4.46      (logL = -2571.34)
[MLE       ] beta_q = 3.4651e+05, beta_e = 4.4598e+04  (logL = 7.64)
[bisection ] kappa_e = 0.259239  (target ratio = 1.437453, 19 iterations, converged)
[MAP       ] sigma_e_proj = 62.6798, alpha_q = 1.0681, alpha_e = 2.1022
[MAP       ] alpha_e posterior std = 0.3766  (prior std = 0.35)
[verify    ] anchor sigma matched to 15.000 HU by unit rescale x4.3729e+03
[verify    ] NOTE: the anchor level is fixed by construction; the informative
             checks are the cross-method kappa_e agreement and the NPS correlation.
[compose   ] @ 25%: Poisson 92.73% / Gaussian 7.27%
```

The two independent methods bracket the true value (0.114 and 0.412 → fused 0.259 vs true
0.180) and their disagreement is quantified rather than hidden — which is exactly the point of
having two.

---

## 9. Noise Composition Across the Dose Axis

[simulation.py:1617](simulation_code/simulation.py#L1617). **This is the central
quantitative result of v3.0** and the thing v2.0 structurally could not express.

### 9.1 The mathematics

From Fact 1 (§4.2):

```
var_q(d) ∝ d^(−α_q)                    var_q(d)
                            ⟹        ─────────  ∝  d^(α_e − α_q)
var_e(d) ∝ d^(−α_e)                    var_e(d)
```

With α_e ≈ 2 and α_q ≈ 1 the ratio scales roughly as **d¹**. So as dose **falls**, the ratio
falls: the **electronic share grows**. Percentage composition:

```
                    var_q(d)                                    var_e(d)
Poisson%(d) = 100 · ─────────────────       Gaussian%(d) = 100 · ─────────────────
                 var_q(d) + var_e(d)                          var_q(d) + var_e(d)
```

### 9.2 Measured behaviour

Real output across all 20 dose levels:

```
  Dose | σ_total | σ_quantum | σ_electronic | Poisson% | Gauss% |  q/e  | shift vs anchor
  -----|---------|-----------|--------------|----------|--------|-------|----------------
    5% |  40.573 |    34.117 |       21.959 |    70.71 |  29.29 |  2.41 |   −22.02 pp
   10% |  25.835 |    23.562 |       10.597 |    83.17 |  16.83 |  4.94 |    −9.55 pp
   15% |  20.197 |    18.975 |        6.920 |    88.26 |  11.74 |  7.52 |    −4.47 pp
   20% |  17.057 |    16.272 |        5.114 |    91.01 |   8.99 | 10.12 |    −1.72 pp
   25% |  15.000 |    14.444 |        4.045 |    92.73 |   7.27 | 12.75 |    +0.00 pp  ← anchor
   50% |  10.165 |     9.976 |        1.952 |    96.31 |   3.69 | 26.11 |    +3.58 pp
   75% |   8.134 |     8.033 |        1.275 |    97.54 |   2.46 | 39.71 |    +4.82 pp
  100% |   6.953 |     6.889 |        0.942 |    98.16 |   1.84 | 53.47 |    +5.44 pp
```

**Reading it.** At full dose the noise is 98 % Poisson — the detector floor is negligible when
photons are plentiful. At 5 % dose the electronic share has grown to **29 %**: photon counts
have collapsed while the read-out floor is unchanged, so it now dominates a third of the
variance. **A fixed-split model cannot represent this** and mis-extrapolates in *both*
directions from its calibration anchor.

### 9.3 Rate of change

The table also exports `d(Poisson%)/d(dose)`, computed by central difference, showing **where
on the dose axis composition moves fastest**:

```
    5%  dP/dd = +437.171     ← composition changes violently at low dose
   25%  dP/dd =  +27.933
   45%  dP/dd =   +9.030
   65%  dP/dd =   +4.386
   85%  dP/dd =   +2.577     ← nearly static at high dose
```

A ~170× difference between the 5 % and 85 % ends. This has a direct methodological
consequence: the low-dose regime is where the noise model matters most and where a
fixed-split approximation fails hardest — which is precisely the clinically valuable regime.

Verified monotonicity across all 20 levels: σ **strictly decreasing** with dose, Poisson%
**strictly increasing** with dose.

---

## 10. The Forward Model

[simulation.py:1569](simulation_code/simulation.py#L1569)

### 10.1 One code path, no branches

```python
σ_q(d), σ_e(d)  =  T[ projection variances at dose d ]
texture_q       =  real scanner difference field, normalised to unit variance
texture_e       =  correlated Gaussian, unit variance, blur from FITTED kernel cutoff
sim             =  clip( HDCT + σ_q(d)·texture_q + σ_e(d)·texture_e,  −1024, 3071 )
```

**There is no branch on the dose value.** 25 % is computed exactly as 30 % is; 100 % exactly
as 95 % is. Compare v2.0, which had two `if` statements returning entirely different objects.

### 10.2 Why the components are synthesised separately

Generating two independent unit-variance fields and scaling each by its own σ makes the
variances **add**, as the physics requires for uncorrelated sources. Scaling a single field to
the total would not. Verified empirically:

```
σ_q = 35.983, σ_e = 9.005     quadrature total = 37.093
std(texture_q) = 1.0000       std(texture_e) = 1.0000
corr(texture_q, texture_e) = +0.0001          ← independent
std(σ_q·t_q + σ_e·t_e) = 37.093               ← matches quadrature exactly
```

### 10.3 Texture sampling and the derived blur

- **Quantum texture** ([simulation.py:1522](simulation_code/simulation.py#L1522)) is sampled
  from the real `LDCT − HDCT` field, slice-matched where available, then normalised to unit
  variance. Normalising **strips magnitude while preserving structure** — the scanner's exact
  spatial correlation, ring artefacts and frequency content survive; the estimated operator
  then reimposes the physically correct amplitude.
- **Electronic texture** ([simulation.py:1549](simulation_code/simulation.py#L1549)) is
  low-pass correlated Gaussian. Its blur is **derived from the fitted kernel cutoff**
  (`blur = 0.35 / cutoff`), not chosen per anatomy as in v2.0: a lower cutoff means the
  reconstruction suppresses high frequencies more, which manifests as broader spatial
  correlation. One more hand-set constant becomes an estimate.

### 10.4 Clipping — a documented, visible effect

At very low dose, noise excursions can push air-valued pixels below `HU_MIN`, so clipping
makes realised σ slightly **lower** than predicted σ. On the test phantom at d = 0.05:
realised 31.96 vs predicted 37.09 — traced to **17.71 %** of pixels clipping at the lower
bound, because that phantom is heavily air-dominated.

This is **correct behaviour** (HU outside [−1024, 3071] is not representable, and real
scanners clip too), and real anatomy has far less out-of-range area. But it means realised σ
is a *lower bound* on modelled σ in air-dominated slices, so the validation CSV reports
**both** columns and the effect is visible rather than hidden.

### 10.5 Determinism

All texture selection and both noise fields are seeded from `(anatomy, slice index, dose)`.
Verified bitwise identical across repeated calls **and across separate `DoseSimulator`
instances** — the dataset is exactly reproducible.

---

## 11. Validation Suite

[simulation.py:1739](simulation_code/simulation.py#L1739)

### 11.1 The anchor test is now genuine

> **This is the single biggest validation improvement in v3.0.** In v2.0, 25 % was the *real
> LDCT slice copied in*, so "simulated 25 % vs real 25 %" compared the real slice against
> itself plus sub-HU jitter — a near-meaningless tautology reporting an artificially perfect
> score. In v3.0, 25 % is **simulated like every other dose**, so the comparison genuinely
> tests the forward model, and PSNR against real LDCT is finite rather than infinite.

### 11.2 Per-dose metrics

`{pid}_validation.csv` records, for all 20 levels: `std_sim` vs `sigma_model_predicted` (the
§10.4 clipping check), `poisson_pct` / `gaussian_pct`, PSNR against both real 25 % and HDCT,
SSIM, RMSE, MAE, and **skewness and kurtosis** for both real and simulated noise.

Skew and kurtosis are the informative entries: matching σ shows only that the *width* is
right; matching the third and fourth moments shows the **distribution shape** is right — a
much stronger claim that a naive Gaussian model would fail.

### 11.3 NPS — the decisive frequency-domain evidence

[simulation.py:1807](simulation_code/simulation.py#L1807)

Two noise fields can share σ, skewness and kurtosis while looking completely different — white
noise and correlated CT noise are indistinguishable by any pixel-histogram statistic. The NPS
measures how power distributes across **spatial frequencies**, which is what the
reconstruction kernel determines and what a network learns to recognise.

Method (ICRU 87) at [simulation.py:670](simulation_code/simulation.py#L670): 250 random 64×64
ROIs → subtract ROI mean (removes anatomical DC) → **Hanning window** (an unwindowed FFT of a
finite patch leaks spectrally) → `|FFT2|²` averaged → radial average → frequencies in
cycles/mm.

Measured agreement between simulated and real noise at the anchor:

```
   NPS peak_real = 0.1339 cycles/mm
   NPS peak_sim  = 0.1339 cycles/mm       ← exact match
   profile correlation = 0.9753
```

The peak frequency matching **exactly** and a 0.975 profile correlation is the strongest
single piece of evidence that the synthesised texture reproduces real scanner noise structure,
not merely its magnitude.

---

## 12. Dataset Structure and Consumption

### 12.1 On-disk layout

```
mayo_dataset_2020_Simulated/
├── lungs/                          ← Mayo C* patients (chest)
│   ├── C004/
│   │   ├── 5%/   slice_0000.npy, slice_0001.npy, …
│   │   ├── 10%/  …          ⋮
│   │   ├── 95%/  …
│   │   └── 100%/ …
│   └── C0NN/ …
└── abdomen/                        ← Mayo L* patients
    └── L0NN/ …
```

float32 HU arrays clipped to [−1024, 3071]. **For a fixed patient and slice index the 20 dose
files are pixel-aligned by construction** — all generated from the same HDCT slice. This is
what the entire dose-flow formulation rests on.

Anatomy assignment ([simulation.py:1717](simulation_code/simulation.py#L1717)) follows the
Mayo convention: **C\*** → lungs/chest, **L\*** → abdomen. Only patients present in *both*
roots are processed, since the real pair is required for calibration.

### 12.2 Scale

| Quantity | Value |
|---|---|
| Dose levels | 20 (5 %–100 % in 5 % steps) |
| Anatomy classes | 2 |
| Slices per patient | ~200–600 |
| **Aligned transition pairs per slice** | **C(20,2) = 190** ordered source→target pairs |

A conventional paired dataset offers **one** transition per slice (25 %→100 %). This offers
**190**, spanning short (5 %→10 %) and long (5 %→100 %) transitions — and because Phase 2
samples a random continuous point inside each interval every step, the effective supervision
is *continuous* rather than merely 190-fold.

### 12.3 How the two phases read it

| | Phase 1 (`CTAnatomyDataset`) | Phase 2 (`DoseTrajectoryDataset`) |
|---|---|---|
| Treats files as | Independent samples with (anatomy, dose) labels | **Aligned groups** indexed by (anatomy, patient, slice) |
| CT window | level 40, width 400 (soft tissue) | level −500, width 3000 (**much wider**) |
| Why | Only classifies and regresses | Reconstructs pixels; must cover lung parenchyma through dense bone |
| Augmentation | — | Flip + 90° rotation with a **shared seed across all three images** — independent augmentation would destroy alignment |

> **A discrepancy to verify before submission.** The two phases apply *different CT windows*
> to the same files, so the pixel values Phase 1's `e_d` was trained on are not the values
> Phase 2 feeds it at conditioning time. The conditioner's `_prepare_images`
> ([da_pretrained.py:142](src/da_pretrained.py#L142)) rescales by range detection rather than
> re-windowing, so the mismatch is not corrected. It does not invalidate the method (encoders
> are frozen and consistent *within* Phase 2), but a reviewer may ask.
>
> Note this concern is **narrower in v3.0**: v2.0's 100 % anchor design depended on the
> level-40/width-400 window specifically (it perturbed only out-of-window pixels). That
> coupling is gone.

---

## 13. Reproduction

Configured by module-level constants ([simulation.py:206](simulation_code/simulation.py#L206)):

```python
HDCT_ROOT   = ".../Mayo_2020/HDCT"                  # full-dose DICOM
LDCT_ROOT   = ".../Mayo_2020/LDCT"                  # real 25% DICOM
OUTPUT_ROOT = ".../Mayo_2020/LDCT_Simulated_v3"     # .npy output

REAL_LDCT_DOSE       = 0.25     # calibration anchor (still SIMULATED in the output)
N0_FULL_DOSE         = 2.0e5    # nominal flux; absorbed by the fitted gains
ATTENUATION_CHORD_MM = 60.0     # effective chord for the ROI regression
PROCESS_ALL_PATIENTS = True     # False → SELECTED_PATIENTS smoke test
```

```bash
python simulation_code/simulation.py
```

**Environment.** Requires `numpy`, `scipy`, `pydicom`, and optionally `scikit-image` (an SSIM
fallback is built in). `np.trapezoid` / `np.trapz` is handled for both NumPy 1.x and 2.x
([simulation.py:173](simulation_code/simulation.py#L173)).

**Outputs.**

```
simulation_outputs_v3/
├── simulation_v3_log_<timestamp>.txt        ← full run log
├── estimator_assignment.csv                 ← parameter → method + full reasoning
├── cross_patient_estimation_summary.csv     ← all fitted parameters, all patients
├── cross_patient_composition.csv            ← Poisson:Gaussian vs dose, all patients
└── patients/<anatomy>/<pid>/
    ├── <pid>_transfer_parameters.csv        ← the fitted operator
    ├── <pid>_composition.csv                ← per-dose composition + rate of change
    ├── <pid>_validation.csv                 ← per-dose metrics
    └── <pid>_nps_profile.csv                ← real vs simulated NPS

<OUTPUT_ROOT>/<anatomy>/<pid>/{5%…100%}/slice_XXXX.npy
```

`estimator_assignment.csv` is worth highlighting: it exports the parameter→estimator mapping
*with its justification* as a machine-readable table, so the methodology is auditable rather
than buried in prose.

---

## 14. Claims and Limitations

### 14.1 Claims

1. **Noise physics modelled where it actually lives.** Poisson and Gaussian statistics are
   projection-domain properties; image noise is obtained by an explicit variance transfer
   through the reconstruction kernel, not by asserting image-domain Poisson behaviour.
2. **A dose-dependent composition, not a fixed split.** Because α_e > α_q, the
   Poisson:Gaussian ratio evolves across the dose axis (98 %→71 % Poisson from full to 5 %
   dose), computed and exported at every level with its rate of change.
3. **Parameters estimated, not chosen — by physically-justified estimators.** Bisection for a
   monotone root, MLE for non-monotone and coupled parameters, MAP for weakly identified ones,
   with the assignment reasoning exported.
4. **Identifiability addressed rather than assumed.** Two independent separations —
   attenuation scaling and spectral shape — supply extra equations from a single dose, and
   their agreement is a reportable consistency check with explicit degeneracy guards.
5. **A homogeneous dose axis.** No anchor special-casing, no taper function; all 20 levels
   pass through one forward model, and continuity through d = 1 is structural.
6. **Authentic scanner texture, verified.** NPS peak frequency matches exactly with 0.975
   profile correlation; distribution shape checked via skew and kurtosis.
7. **Honest reporting built in.** Bound-railing detection, conditioning guards, posterior
   width for weakly identified parameters, and an explicit note that the anchor σ match is
   tautological.

### 14.2 Limitations

1. **Fixed texture across dose.** The quantum texture is sampled at 25 % and rescaled.
   Dose-dependent *texture* changes — photon-starvation streaks, beam hardening, non-linear
   kernel response at very low counts — are not reproduced. Accuracy is best near the anchor
   and degrades toward 5 %.
2. **α_e is prior-driven.** Posterior std ≈ 0.357 against a prior std of 0.35: the single dose
   observation adds essentially nothing. Resolving it needs a second real dose level.
3. **Stationarity assumption in the transfer integral.** Real FBP noise is non-stationary
   across the field of view; the operator treats it as stationary.
4. **Kernel family is assumed.** Butterworth apodisation covers standard vendor kernels but is
   not the proprietary definition. On a phantom whose noise came from a *different* family,
   the spectral estimator correctly detected railing and declined — the guard works, but the
   estimate is then unavailable.
5. **A parameterised Lorentzian for electronic correlation**, with `f_c = 0.18` fixed rather
   than fitted.
6. **Two anatomy classes, one scanner, one vendor.** Generalisation is untested.
7. **DICOM I/O path unexercised locally.** `pydicom` was unavailable in the development
   environment, so every component was verified through synthetic phantoms with a stub. The
   DICOM loading path will first execute on the cluster.
8. **The Phase 1 / Phase 2 CT window mismatch** (§12.3) still needs empirical confirmation.

### 14.3 Suggested ablations

| Ablation | Isolates |
|---|---|
| v2.0 vs v3.0 datasets, same Phase 1 + Phase 2 | Whether principled estimation improves downstream reconstruction |
| Fixed 12 % split vs estimated dose-dependent composition | The value of §9 specifically |
| α_e ∈ {1.5, 2.0, 2.5} held fixed | How much the weakly-identified exponent actually matters downstream |
| Scalar transfer vs frequency-integral transfer | Whether the kernel integral earns its complexity |
| With/without the taper (v2.0 exponents reapplied) | Whether the emergent roll-off differs materially from the hand-chosen one |

---

*See also: [README_PRETRAIN_LOSSES.md](README_PRETRAIN_LOSSES.md) for the Phase 1
representation-learning objective trained on this dataset, and
[README_DOSE_TRAJECTORY.md](README_DOSE_TRAJECTORY.md) for the Phase 2 dose-flow model that
learns transport along the dose axis this simulation creates.*
