<h1 align="center">Dose-Flow</h1>
<p align="center"><b>Denoising Is a Boundary Case: Learning the Full Radiation-Dose Operator Improves Low-Dose CT Restoration</b></p>
<p align="center">Dhanad Gupta &nbsp;·&nbsp; Kartvya Suryavanshi<br>Indian Institute of Technology Mandi</p>
<p align="center">
  <a href="paper/main.pdf">Paper (PDF)</a> &nbsp;·&nbsp;
  <a href="DATASET.md">Dataset card</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/Blackcoat123/dose-flow-ct-archives">Evaluation archives on Hugging Face</a> &nbsp;·&nbsp;
  <a href="docs/METHODOLOGY.md">Methodology notes</a>
</p>

---

Every learned low-dose CT denoiser maps *some* dose to *routine* dose: dose is perceived on the input side and never commanded on the output side. Dose-Flow treats radiation dose as a continuous coordinate and learns the **whole family of operators** Φ<sub>d→d'</sub> that carry a CT reconstruction from any dose to any other. Conventional restoration is the boundary case d' = 1.

<p align="center"><img src="paper/figs/fig_gain.png" width="420" alt="PSNR gain over the untouched input against source dose"></p>
<p align="center"><sub>PSNR gain over the untouched input on ten held-out patients. Released denoisers converge to a fixed output quality and fall <i>below</i> the input at high source dose; Dose-Flow, conditioned on both ends of the transfer, stays above it at every dose.</sub></p>

## Highlights

- **One field, any dose pair.** A velocity field over dose, trained by flow matching, serves restoration, dose reduction and translation between reduced doses with a single network evaluation per slice.
- **Target-side conditioning without the target.** A parametric Fourier-feature field supplies the dose embedding of the image that has not been produced yet.
- **Calibrated data construction.** One acquisition pair per patient becomes a continuous dose axis by noise insertion calibrated per anatomy (chest 10 %, abdomen 25 %), with a controlled choice between shared and independent noise realisations.
- **Honest evaluation.** Held-out patients, off-grid doses, the identity baseline on every row, and paired statistics on identical slices against RED-CNN, CoreDiff and FoundDiff.

## Results

Held-out patients (10), source doses 7–88 % to routine dose, 560 items common to all methods. PSNR in dB over a 3000 HU range, 11×11 Gaussian SSIM, RMSE in HU. Δ is the gain over returning the input unchanged. NFE = network evaluations per slice.

| Method | PSNR ↑ | SSIM ↑ | RMSE ↓ | ΔPSNR | ΔSSIM | NFE |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Identity (input unchanged) | 40.92 | 0.859 | 53.7 | – | – | 0 |
| RED-CNN (Chen et al., 2017) | 40.79 | 0.883 | 40.8 | −0.32 | +0.035 | 1 |
| CoreDiff (Gao et al., 2024) | 40.58 | 0.898 | 35.6 | −0.53 | +0.050 | 10 |
| FoundDiff (Chen et al., 2025) | 40.35 | 0.923 | 35.7 | −0.77 | +0.061 | 2 |
| **Dose-Flow (ours)** | **45.18** | **0.946** | **24.2** | **+4.26** | **+0.087** | 1 |

- Margins over the baselines are +4.4 dB (RED-CNN), +4.6 dB (CoreDiff) and +4.8 dB (FoundDiff), patient-bootstrap 95 % intervals excluding zero, Wilcoxon p < 10⁻⁶⁰.
- Unchanged on an archive with **independent** noise realisations (+4.36 dB), so the gain is denoising, not a shared-noise short-cut.
- Held-out gain **exceeds** the gain on training patients (+7.12 vs +6.58 dB on the same probe), and off-grid doses lie on the on-grid curve.
- **Downward transfer** (dose reduction): positive on all 36 source→target pairs, +2.60 dB on average under matched noise, +0.39 dB under independent noise.

<p align="center"><img src="paper/figs/fig_dose_curves.png" width="760" alt="PSNR and SSIM against source dose, abdomen and chest"></p>

`python paper/make_tables.py` reproduces every number above (and the per-dose tables) from the per-slice CSVs in `evaluation_results/` and `baselines/`.

## How it works

1. **Dose axis** (`simulation_code/`). For each slice the real reduced-dose residual n = x<sub>LDCT</sub> − HDCT is rescaled by a measured amplitude curve g(d), re-anchored per anatomy, with a clip-aware scale: x<sub>d</sub> = clip(HDCT + s(d)·n). *Matched* items reuse n across doses; *independent* items use a phase-randomised field with the same spectrum and local envelope.
2. **Representations** (`pretrain.py`). Frozen MedSAM and ViT-B/16 backbones with small heads give a dose-invariant anatomy embedding e<sub>a</sub> (adversarial gradient reversal, VICReg variance term) and a smooth dose embedding e<sub>d</sub>.
3. **Flow matching over dose** (`src/dose_flow_pipeline.py`). Source and target doses are drawn continuously in either direction; the velocity network is supervised at an interior state rendered at its own dose against the local secant, with a gap-weighted loss, plus L1/MSE/SSIM on the one-step prediction, a semigroup-consistency term and distillation of the parametric dose field.
4. **Network** (`src/dose_trajectory_backbone.py`). A 48/96/192/384 U-Net whose convolutional blocks are FiLM-modulated and whose state-space (SS2D) blocks use adaLN-zero gating, 18.3 M trainable parameters.
5. **Inference**: one Euler step from the source to the requested dose, with the target embedding from the parametric field.

The full derivation, every constant, and the corrections log are in the paper and `docs/METHODOLOGY.md`.

## Repository

```
├── paper/                     manuscript (main.tex, main.pdf), figures, make_tables.py, make_figures.py
├── src/                       model: pipeline, U-Net, SS2D blocks, conditioner, trainer
├── data/                      continuous dose-pair dataset and rendering
├── simulation_code/           noise insertion, TCIA preparation, ladder and test-set builders, release packaging
├── baselines/                 RED-CNN / CoreDiff / FoundDiff evaluators and result tables
├── evaluation_results/        per-item CSVs behind every table in the paper
├── scripts/                   SLURM launchers (train, pretrain, evaluate, build kernel)
├── third_party/selective_scan selective-scan CUDA kernel (verified against src/selective_scan_ref.py)
├── pretrain.py                encoder pretraining
├── medsem-dose-trajectory.py  training entry point
├── evaluate_heldout.py        evaluator
├── DATASET.md                 what the archives are and how they were simulated
└── docs/                      methodology notes, environment notes
```

## Setup

```bash
conda env create -f environment.yml -n Dflow2 && conda activate Dflow2
bash scripts/build_selective_scan.sh && bash scripts/verify_selective_scan.sh   # compiled SSM kernel
```

### Data: get the Mayo collection, then generate the archives

The raw data are the chest (`C*`) and abdomen (`L*`) cohorts of the TCIA collection
*Low Dose CT Image and Projection Data* (Mayo Clinic, DOI 10.7937/9npb-2637). Each
patient has a routine-dose and a pixel-aligned reduced-dose image series
(chest at 10 %, abdomen at 25 % of routine dose). Everything else is generated
from those two series by calibrated noise insertion (`DATASET.md` has the full
description).

```bash
# 1. Request access on TCIA (a licence agreement is required), then download the
#    chest and abdomen *image* series (full dose + low dose) with the NBIA Data Retriever.

# 2. Arrange the download into one full-dose and one low-dose folder per patient
python simulation_code/prepare_tcia.py --tcia_root <NBIA download folder> --out raw
#    -> raw/HDCT/<patient>/*.dcm  and  raw/LDCT/<patient>/*.dcm

# 3. Training ladder: 90 patients x 20 dose levels (5 %, 10 %, ..., 100 %), ~470 GB
python simulation_code/build_training_ladder.py \
    --hdct_root raw/HDCT --ldct_root raw/LDCT --out mayo_dataset_2020_Simulated_v2 \
    --exclude L004,L049,L077,L116,L145,C002,C027,C067,C111,C135      # the held-out patients

# 4. Held-out evaluation archives (or download them ready-made from the Hugging Face link above)
python simulation_code/make_heldout_testset.py \
    --hdct_root raw/HDCT --ldct_root raw/LDCT --output_root LDCT_Test_HeldOut   # -> _matched and _independent

# 5. MedSAM image-encoder weights (medsam_vit_b.pth) from https://github.com/bowang-lab/MedSAM
```

Verified: rebuilding the chest ladder with step 3 reproduces the released archive
exactly; for abdomen the released archive used per-patient fitted amplitudes and
the rebuilt one follows each slice's own residual, which agree to within about
10 % per slice. Step 2 is the only one that could not be re-run here because
the raw DICOM is no longer on our machine; it reads the series type from the
DICOM headers, so folder naming does not matter. Paths used by the SLURM scripts
are set at the top of each script in `scripts/`.

## Train and evaluate

```bash
sbatch scripts/pretrain_encoders.sh                                                   # e_a / e_d heads
NAME=dose_flow_v8 STEPS=120000 LOWDOSEP=0.75 sbatch --qos=qos_full scripts/train.sh   # 120k steps, one B200
sbatch --qos=qos_medium scripts/eval_heldout.sh                                       # checkpoint sweep + held-out tables
sbatch --qos=qos_medium scripts/eval_memorisation_probe.sh                            # train vs held-out, on/off grid
python paper/make_tables.py && python paper/make_figures.py
```

`scripts/train_boundary_control.sh` trains the boundary-only control (every pair targets routine dose), `scripts/eval_inference_schedule.sh` compares Euler schedules, EMA and TTA, and `scripts/eval_baselines_independent.sh` runs the baselines on the independent-noise archive.

## Citation

```bibtex
@misc{gupta2026doseflow,
  title  = {Denoising Is a Boundary Case: Learning the Full Radiation-Dose Operator Improves Low-Dose CT Restoration},
  author = {Gupta, Dhanad and Suryavanshi, Kartvya},
  year   = {2026},
  url    = {https://github.com/Blackcoat123/CT-Low-Dose-Reconstruction}
}
```

## Acknowledgements

Data from the Mayo Clinic / TCIA *Low Dose CT Image and Projection Data* collection (Moen et al., 2021). Baseline code and weights from the authors of RED-CNN, CoreDiff and FoundDiff; MedSAM for the frozen anatomy encoder; the VMamba selective-scan kernel.
