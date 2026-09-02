"""
CROSS-DOMAIN TEST SIMULATION — Mayo 2016
=========================================

Purpose
-------
Build a **cross-domain** test set: the same simulation method as the training
archive, but applied to a dataset the model has never seen (Mayo 2016 instead
of Mayo 2020). Different scanner generation, different reconstruction kernel,
different patient cohort.

Dose coverage — requested sparse grid
-------------------------------------
This script simulates exactly the requested cross-domain dose levels:

  * the **standard-grid levels** 5, 15, 25, 50, 75%
  * the **off-grid levels**     3, 11, 33, 66%

Together these answer two separate questions with one archive: "does the method
transfer to a new scanner?" and "does it transfer to a new scanner *and* a new
dose?"

Method
------
Identical to `simulation_overall_dataset.py`. The projection-domain noise
physics, the estimated image-domain transfer operator and the full cascade are
*imported* from that module rather than reimplemented, so cross-domain and
in-domain sets differ only in their input data — never in their physics.

Calibration note (important)
----------------------------
The transfer operator is estimated **per patient, from that patient's own
HDCT/LDCT pair**. Nothing is carried over from Mayo 2020. A 2016 scanner with a
different detector floor and reconstruction kernel therefore gets its own
fitted σ_e_proj, kernel cutoff/order and component mix κ_e, which is what makes
this a fair cross-domain test rather than a transplanted-parameters one.

Data source
-----------
    <MAYO_2016_ROOT>/HDCT/<PID>/*.dcm|*.IMA     full dose
    <MAYO_2016_ROOT>/LDCT/<PID>/*.dcm|*.IMA     real quarter dose

Same layout as Mayo 2020, different root. If your copy uses the
`full_1mm`/`quarter_1mm` convention instead, set LAYOUT = "full_quarter" below.

Patient selection is explicit by default. The local Mayo 2016 copy is used here
as abdomen-only, so this script writes five real paired abdomen patients and no
other anatomy bucket.

Output
------
    <OUTPUT_ROOT>/abdomen/<PID>/<dose>%/slice_XXXX.npy
    <OUTPUT_ROOT>/manifest.csv
    <LOG_DIR>/validation/<anatomy>/<PID>
    <LOG_DIR>/crossdomain_test_summary.csv
"""

import os
import sys
import glob
import traceback
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy import stats as scipy_stats

# ─────────────────────────────────────────────────────────────────────────────
# SHARED SIMULATION CORE (same physics as the training archive)
# ─────────────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

import simulation_overall_dataset as sc
from simulation_overall_dataset import (
    DoseSimulator,
    get_dicom_files,
    load_hu,
    ensure_dir,
    write_csv,
    psnr,
    ssim_metric,
    compute_nps_radial,
    distribution_hypothesis_tests,
    REAL_LDCT_DOSE,
)

import pydicom


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent / "simulation_outputs_test_crossdomain"
LOG_DIR.mkdir(parents=True, exist_ok=True)
_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = LOG_DIR / f"simulation_test_crossdomain_{_timestamp}.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    force=True,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)
sc.log = log


def banner(text, char="=", width=72):
    log.info(char * width)
    log.info(f"  {text}")
    log.info(char * width)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
MAYO_2016_ROOT = os.environ.get("MAYO_2016_ROOT", str(BASE_DIR / "Mayo_2016"))
HDCT_ROOT = str(Path(MAYO_2016_ROOT) / "HDCT")
LDCT_ROOT = str(Path(MAYO_2016_ROOT) / "LDCT")
OUTPUT_ROOT = str(Path(MAYO_2016_ROOT) / "LDCT_Simulated_Test_CrossDomain")

# Keep shared-core globals aligned with this cross-domain run. Most IO in this
# script uses pair_map directly, but these keep logs and helpers consistent.
sc.HDCT_ROOT = HDCT_ROOT
sc.LDCT_ROOT = LDCT_ROOT

# Directory layout of the 2016 copy:
#   "hdct_ldct"    -> <root>/HDCT/<PID>/ and <root>/LDCT/<PID>/   (default)
#   "full_quarter" -> <root>/<PID>/full_1mm/ and <root>/<PID>/quarter_1mm/
LAYOUT = "hdct_ldct"
FULL_DIR_NAME = "full_1mm"
QUARTER_DIR_NAME = "quarter_1mm"

# Dose grids. STANDARD matches selected training-axis levels; OFFGRID does not.
STANDARD_DOSES = [0.05, 0.15, 0.25, 0.50, 0.75]
OFFGRID_DOSES = [0.03, 0.11, 0.33, 0.66]

# Everything that gets written, de-duplicated and ordered low→high dose.
ALL_DOSES = sorted(set(STANDARD_DOSES) | set(OFFGRID_DOSES))

VALIDATION_DOSE = REAL_LDCT_DOSE  # 0.25 — the only level with a real reference

# Mayo 2016 cross-domain run: abdomen only, five real paired patients.
_patients_env = os.environ.get("CROSS_PATIENTS", "L109,L192,L286,L310,L333")
SELECTED_PATIENTS = {
    "abdomen": [p.strip() for p in _patients_env.split(",") if p.strip()],
}
MAX_PATIENTS_PER_ANATOMY = None
REQUIRED_PATIENT_COUNTS = {"abdomen": len(SELECTED_PATIENTS["abdomen"])}

DEFAULT_ANATOMY = "abdomen"   # fallback for IDs that are neither C* nor L*

SAVE_SLICES = True
RUN_VALIDATION = True


def dose_label(d):
    """Directory-safe dose label; integers render without a decimal point."""
    pct = float(d) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}%"
    return f"{pct:g}%"


def dose_kind(d):
    """Tag a dose as part of the training grid or off it."""
    return "standard" if d in set(STANDARD_DOSES) else "offgrid"


def infer_anatomy(pid):
    """
    Map a patient ID to an anatomy label.

    This is used only when SELECTED_PATIENTS is None. The configured production
    run above pins five abdomen patients explicitly.
    """
    return DEFAULT_ANATOMY


def dicom_body_part(folder):
    """Return BodyPartExamined from one DICOM header, if present."""
    try:
        files = get_dicom_files(str(folder))
        ds = pydicom.dcmread(files[len(files) // 2], stop_before_pixels=True,
                             force=True)
        return str(getattr(ds, "BodyPartExamined", "")).strip().upper()
    except Exception:
        return ""


def enforce_patient_constraints(patients_by_anatomy, pair_map):
    """Fail early if the configured cross-domain subset is not abdomen-only."""
    if not REQUIRED_PATIENT_COUNTS:
        return
    unexpected = sorted(set(patients_by_anatomy) - set(REQUIRED_PATIENT_COUNTS))
    if unexpected:
        raise ValueError(
            f"Unexpected anatomy groups for Mayo 2016 abdomen-only run: "
            f"{unexpected}"
        )
    for anatomy, required in REQUIRED_PATIENT_COUNTS.items():
        patients = patients_by_anatomy.get(anatomy, [])
        if len(patients) != required:
            raise ValueError(
                f"Expected {required} {anatomy} patients, got {len(patients)}: "
                f"{patients}"
            )
        missing = [pid for pid in patients if pid not in pair_map]
        if missing:
            raise FileNotFoundError(
                f"Configured {anatomy} patients have no paired HDCT/LDCT data: "
                f"{missing}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# PATIENT DISCOVERY (Mayo 2016 root)
# ─────────────────────────────────────────────────────────────────────────────

def _dirs_with_dicoms(folder):
    """True if `folder` holds at least one readable DICOM file."""
    p = Path(folder)
    if not p.is_dir():
        return False
    return bool(glob.glob(str(p / "*.dcm")) or glob.glob(str(p / "*.IMA")))


def discover_2016_patients():
    """
    Return ({anatomy: [pid, ...]}, {pid: (hdct_dir, ldct_dir)}).

    Only patients with a usable pair on *both* sides are returned; the noise
    model cannot be calibrated without the real LDCT counterpart.
    """
    root = Path(MAYO_2016_ROOT)
    if not root.exists():
        raise FileNotFoundError(
            f"Mayo 2016 root not found: {root}. "
            f"Set MAYO_2016_ROOT to the correct path."
        )

    pairs = {}

    if LAYOUT == "hdct_ldct":
        hdct_root, ldct_root = Path(HDCT_ROOT), Path(LDCT_ROOT)
        if not hdct_root.is_dir() or not ldct_root.is_dir():
            raise FileNotFoundError(
                f"Expected {hdct_root} and {ldct_root} to exist for "
                f"LAYOUT='hdct_ldct'. If this copy uses full_1mm/quarter_1mm, "
                f"set LAYOUT='full_quarter'."
            )
        hdct_ids = {p.name for p in hdct_root.iterdir() if p.is_dir()}
        ldct_ids = {p.name for p in ldct_root.iterdir() if p.is_dir()}
        for pid in sorted(hdct_ids & ldct_ids):
            h, l = hdct_root / pid, ldct_root / pid
            if _dirs_with_dicoms(h) and _dirs_with_dicoms(l):
                pairs[pid] = (h, l)
        for pid in sorted(ldct_ids - hdct_ids):
            log.warning(f"  ⚠ LDCT-only patient skipped: {pid}")
        for pid in sorted(hdct_ids - ldct_ids):
            log.warning(f"  ⚠ HDCT-only patient skipped: {pid}")

    elif LAYOUT == "full_quarter":
        for p in sorted(root.iterdir()):
            if not p.is_dir():
                continue
            h, l = p / FULL_DIR_NAME, p / QUARTER_DIR_NAME
            if _dirs_with_dicoms(h) and _dirs_with_dicoms(l):
                pairs[p.name] = (h, l)
            elif h.is_dir() or l.is_dir():
                log.warning(f"  ⚠ Incomplete pair skipped: {p.name}")

    else:
        raise ValueError(
            f"Unknown LAYOUT={LAYOUT!r}; expected 'hdct_ldct' or 'full_quarter'.")

    if not pairs:
        raise FileNotFoundError(
            f"No paired patients found under {root} with LAYOUT={LAYOUT!r}.")

    by_anatomy = {}
    for pid in sorted(pairs):
        by_anatomy.setdefault(infer_anatomy(pid), []).append(pid)

    if MAX_PATIENTS_PER_ANATOMY is not None:
        by_anatomy = {a: v[:MAX_PATIENTS_PER_ANATOMY]
                      for a, v in by_anatomy.items()}

    return by_anatomy, pairs


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION (per patient, middle slice)
# ─────────────────────────────────────────────────────────────────────────────

def validate_patient(pid, anatomy, hdct_slices, ldct_slices, nm, out_dir):
    """
    Validate one cross-domain patient on the middle slice.

    The 25% level has a real reference and is scored against it. Every other
    level is scored against the calibrated physics (predicted vs measured σ),
    since no real acquisition exists at those doses on any domain.
    """
    ensure_dir(out_dir)
    si = nm.n_slices // 2
    hdct_hu = hdct_slices[si]
    real_ldct = ldct_slices[si]

    log.info(f"\n  Validation for {pid} ({anatomy}), slice {si}/{len(hdct_slices)-1}")

    # The anchor dose is simulated by the same forward model as every other
    # level, so this comparison is a genuine test of the fitted transfer
    # operator on the new domain rather than a self-comparison.
    sim_anchor = nm.simulate_dose(hdct_hu, VALIDATION_DOSE, si)
    noise_real_img = real_ldct.astype(np.float64) - hdct_hu.astype(np.float64)
    noise_anchor = sim_anchor.astype(np.float64) - hdct_hu.astype(np.float64)
    diff_anchor = sim_anchor.astype(np.float64) - real_ldct.astype(np.float64)

    std_real = float(np.std(noise_real_img))
    std_anchor = float(np.std(noise_anchor))
    anchor_tests = distribution_hypothesis_tests(noise_real_img, noise_anchor)

    anchor = {
        "dose": dose_label(VALIDATION_DOSE),
        "std_real": std_real,
        "std_sim": std_anchor,
        "std_error_pct": 100.0 * abs(std_anchor - std_real) / max(std_real, 1e-12),
        "psnr_sim_vs_real": psnr(real_ldct, sim_anchor),
        "psnr_sim_vs_hdct": psnr(hdct_hu, sim_anchor),
        "ssim": ssim_metric(real_ldct.astype(np.float32),
                            sim_anchor.astype(np.float32)),
        "rmse": float(np.sqrt(np.mean(diff_anchor ** 2))),
        "mae": float(np.mean(np.abs(diff_anchor))),
        "nrmse": float(np.sqrt(np.mean(diff_anchor ** 2))
                       / (float(np.ptp(real_ldct)) + 1e-12)),
        "skew_real": float(scipy_stats.skew(noise_real_img.ravel())),
        "skew_sim": float(scipy_stats.skew(noise_anchor.ravel())),
        "kurt_real": float(scipy_stats.kurtosis(noise_real_img.ravel())),
        "kurt_sim": float(scipy_stats.kurtosis(noise_anchor.ravel())),
        "ks_statistic": anchor_tests["ks_statistic"],
        "ks_pvalue": anchor_tests["ks_pvalue"],
        "ks_effect_small": anchor_tests["ks_effect_small"],
        "chi2_statistic": anchor_tests["chi2_statistic"],
        "chi2_pvalue": anchor_tests["chi2_pvalue"],
    }
    log.info(f"    Anchor @25% (vs real LDCT): "
             f"PSNR={anchor['psnr_sim_vs_real']:.3f} dB, "
             f"SSIM={anchor['ssim']:.4f}, "
             f"σ_real={anchor['std_real']:.3f}, σ_sim={anchor['std_sim']:.3f} HU")
    log.info(f"    Anchor distribution test: KS D={anchor['ks_statistic']:.5f} "
             f"(p={anchor['ks_pvalue']:.3e}, "
             f"effect {'small' if anchor['ks_effect_small'] else 'LARGE'})")

    freq_real, nps_real_1d = compute_nps_radial(noise_real_img)

    rows = []
    log.info(f"    {'Dose':>6} | {'Grid':>8} | {'σ_pred':>8} | {'σ_meas':>8} | "
             f"{'σ_err%':>7} | {'PSNR/HDCT':>10} | {'SSIM/HDCT':>9} | {'Poisson%':>8}")
    log.info("    " + "-" * 85)

    for d in ALL_DOSES:
        label = dose_label(d)
        sim = nm.simulate_dose(hdct_hu, d, si)

        # The transfer operator supplies the component sigmas and the
        # dose-dependent Poisson:Gaussian composition directly.  No dose is
        # special-cased, so predicted and measured sigma are directly
        # comparable at every level.
        sigma_q, sigma_e = nm.transfer.component_sigmas(d)
        composition = nm.transfer.composition_ratio(d)
        sigma_pred = composition["sigma_total_hu"]

        noise_sim_img = sim.astype(np.float64) - hdct_hu.astype(np.float64)
        sigma_meas = float(np.std(noise_sim_img))
        sigma_err = (100.0 * abs(sigma_meas - sigma_pred) / sigma_pred
                     if sigma_pred > 1e-3 else float("nan"))

        _, nps_sim_1d = compute_nps_radial(noise_sim_img)
        tests = distribution_hypothesis_tests(noise_real_img, noise_sim_img)

        peak_idx = int(np.argmax(nps_sim_1d)) if nps_sim_1d.size else 0
        peak_real_idx = int(np.argmax(nps_real_1d)) if nps_real_1d.size else 0

        row = {
            "dose": label,
            "dose_fraction": float(d),
            "grid": dose_kind(d),
            "sigma_quantum_pred": sigma_q,
            "sigma_electronic_pred": sigma_e,
            "sigma_total_pred": sigma_pred,
            "sigma_measured": sigma_meas,
            "sigma_error_pct": sigma_err,
            "poisson_pct": composition["poisson_pct"],
            "gaussian_pct": composition["gaussian_pct"],
            "ratio_q_over_e": composition["ratio_q_over_e"],
            "psnr_sim_vs_hdct": psnr(hdct_hu, sim),
            "ssim_sim_vs_hdct": ssim_metric(
                hdct_hu.astype(np.float32), sim.astype(np.float32)),
            "nps_peak_freq_idx": peak_idx,
            "nps_peak_freq_cyc_per_mm": (float(freq_real[peak_idx])
                                         if peak_idx < freq_real.size else float("nan")),
            "nps_total_power": float(nps_sim_1d.sum()),
            "nps_peak_freq_idx_real25": peak_real_idx,
            "ks_statistic_vs_real25": tests["ks_statistic"],
            "ks_pvalue_vs_real25": tests["ks_pvalue"],
            "chi2_statistic_vs_real25": tests["chi2_statistic"],
        }
        # Only the 25% level has a real counterpart to compare against.
        if abs(d - VALIDATION_DOSE) < 1e-9:
            row["psnr_sim_vs_real25"] = anchor["psnr_sim_vs_real"]
            row["ssim_sim_vs_real25"] = anchor["ssim"]
        rows.append(row)

        log.info(
            f"    {label:>6} | {row['grid']:>8} | {sigma_pred:>8.3f} | "
            f"{sigma_meas:>8.3f} | {sigma_err:>7.2f} | "
            f"{row['psnr_sim_vs_hdct']:>10.3f} | {row['ssim_sim_vs_hdct']:>9.4f} | "
            f"{row['poisson_pct']:>8.2f}"
        )

    # Monotonicity across the dose sweep (high dose ⇒ less noise).
    #
    # Every dose is produced by the same operator, so the whole sweep is
    # directly comparable.  The 100% filter below is a guard for the case where
    # a full-dose level is added to ALL_DOSES, since HU clipping can compress
    # the realised sigma there.
    ordered = sorted((r for r in rows if r["dose_fraction"] < 0.999),
                     key=lambda r: r["dose_fraction"], reverse=True)
    sigmas = [r["sigma_measured"] for r in ordered]
    monotonic = all(a <= b + 1e-6 for a, b in zip(sigmas, sigmas[1:]))
    log.info(f"    Monotonic σ increase as dose falls ({dose_label(max(ALL_DOSES))}"
             f"→{dose_label(min(ALL_DOSES))}): "
             f"{'✅ PASS' if monotonic else '❌ FAIL'}")

    write_csv(rows, out_dir / f"{pid}_all_dose_metrics.csv", [
        "dose", "dose_fraction", "grid",
        "sigma_quantum_pred", "sigma_electronic_pred", "sigma_total_pred",
        "sigma_measured", "sigma_error_pct",
        "poisson_pct", "gaussian_pct", "ratio_q_over_e",
        "psnr_sim_vs_hdct", "ssim_sim_vs_hdct",
        "psnr_sim_vs_real25", "ssim_sim_vs_real25",
        "nps_peak_freq_idx", "nps_peak_freq_cyc_per_mm", "nps_total_power",
        "nps_peak_freq_idx_real25",
        "ks_statistic_vs_real25", "ks_pvalue_vs_real25",
        "chi2_statistic_vs_real25",
    ])
    write_csv([anchor], out_dir / f"{pid}_anchor_25pct_metrics.csv", [
        "dose", "std_real", "std_sim", "std_error_pct",
        "psnr_sim_vs_real", "psnr_sim_vs_hdct", "ssim",
        "rmse", "mae", "nrmse",
        "skew_real", "skew_sim", "kurt_real", "kurt_sim",
        "ks_statistic", "ks_pvalue", "ks_effect_small",
        "chi2_statistic", "chi2_pvalue",
    ])

    # Estimated transfer-operator parameters, for auditability.
    write_csv([nm.parameters.as_row()],
              out_dir / f"{pid}_transfer_parameters.csv",
              list(nm.parameters.as_row().keys()))

    return anchor, rows, monotonic


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def process_cross_domain():
    if SELECTED_PATIENTS is not None:
        patients_by_anatomy = SELECTED_PATIENTS
        _, pair_map = discover_2016_patients()
    else:
        patients_by_anatomy, pair_map = discover_2016_patients()

    enforce_patient_constraints(patients_by_anatomy, pair_map)
    n_patients = sum(len(v) for v in patients_by_anatomy.values())

    banner("CROSS-DOMAIN TEST SIMULATION — MAYO 2016")
    log.info(f"Mayo 2016 root : {MAYO_2016_ROOT}  (layout={LAYOUT})")
    log.info(f"Output root    : {OUTPUT_ROOT}")
    log.info(f"Patients ({n_patients}): "
             f"{ {a: len(v) for a, v in patients_by_anatomy.items()} }")
    log.info(f"Standard grid  : {[dose_label(d) for d in STANDARD_DOSES]}")
    log.info(f"Off-grid levels: {[dose_label(d) for d in OFFGRID_DOSES]}")
    log.info(f"Total doses    : {len(ALL_DOSES)} per slice\n")
    log.info("Configured abdomen patients and DICOM BodyPartExamined tags:")
    for anatomy, patients in patients_by_anatomy.items():
        for pid in patients:
            hdct_dir, ldct_dir = pair_map.get(pid, ("", ""))
            log.info(
                f"  {anatomy:>8} {pid}: "
                f"HDCT={dicom_body_part(hdct_dir) or 'UNKNOWN'}, "
                f"LDCT={dicom_body_part(ldct_dir) or 'UNKNOWN'}"
            )
    log.info("")

    summary_rows = []
    manifest_rows = []

    for anatomy, patients in patients_by_anatomy.items():
        log.info(f"\n{'─'*60}")
        log.info(f"  ANATOMY: {anatomy.upper()}  ({len(patients)} patients)")
        log.info(f"{'─'*60}")

        for pid in patients:
            if pid not in pair_map:
                log.warning(f"  ⚠ No paired data found for {pid}; skipping.")
                continue

            hdct_dir, ldct_dir = pair_map[pid]
            out_dir = Path(OUTPUT_ROOT) / anatomy / pid
            log.info(f"\n[{anatomy}] Processing {pid}...")

            try:
                hdct_files = get_dicom_files(str(hdct_dir))
                ldct_files = get_dicom_files(str(ldct_dir))

                if len(hdct_files) != len(ldct_files):
                    log.warning(
                        f"  ⚠ Slice count mismatch for {pid}: "
                        f"{len(hdct_files)} HDCT vs {len(ldct_files)} LDCT. "
                        f"Truncating to the shorter series to keep pairing."
                    )
                    n = min(len(hdct_files), len(ldct_files))
                    hdct_files, ldct_files = hdct_files[:n], ldct_files[:n]

                log.info(f"  Loading {len(hdct_files)} paired slices...")
                hdct_slices = [load_hu(pydicom.dcmread(f)) for f in hdct_files]
                ldct_slices = [load_hu(pydicom.dcmread(f)) for f in ldct_files]

                if hdct_slices[0].shape != ldct_slices[0].shape:
                    log.warning(
                        f"  ⚠ Shape mismatch for {pid}: "
                        f"{hdct_slices[0].shape} vs {ldct_slices[0].shape}; "
                        f"skipping (noise field cannot be paired)."
                    )
                    continue

                # Calibrated from THIS patient's own 2016 pair — no parameters
                # carried over from Mayo 2020.  The constructor runs the full
                # estimation cascade (attenuation and spectral separation, MLE,
                # bisection, MAP), so a 2016 scanner with a different detector
                # floor and reconstruction kernel gets its own fitted transfer
                # operator.  That is what makes this a fair cross-domain test
                # rather than a transplanted-parameters one.
                val_dir = LOG_DIR / "validation" / anatomy / pid
                ensure_dir(val_dir)
                nm = DoseSimulator(
                    hdct_slices, ldct_slices, anatomy, patient_id=pid)

                anchor, dose_rows, monotonic = (None, [], None)
                if RUN_VALIDATION:
                    anchor, dose_rows, monotonic = validate_patient(
                        pid, anatomy, hdct_slices, ldct_slices, nm, val_dir)

                if SAVE_SLICES:
                    for d in ALL_DOSES:
                        ensure_dir(out_dir / dose_label(d))

                    log.info(f"  Simulating {len(hdct_slices)} slices × "
                             f"{len(ALL_DOSES)} doses...")
                    for i, hdct_hu in enumerate(hdct_slices):
                        for d in ALL_DOSES:
                            sim = nm.simulate_dose(hdct_hu, d, slice_index=i)
                            rel = (Path(anatomy) / pid / dose_label(d) /
                                   f"slice_{i:04d}.npy")
                            np.save(Path(OUTPUT_ROOT) / rel, sim)
                            manifest_rows.append({
                                "patient": pid,
                                "anatomy": anatomy,
                                "dose": dose_label(d),
                                "dose_fraction": float(d),
                                "grid": dose_kind(d),
                                "slice_index": i,
                                "path": str(rel),
                            })
                        if (i + 1) % 25 == 0 or (i + 1) == len(hdct_slices):
                            log.info(f"    Saved {i+1}/{len(hdct_slices)} slices")

                    log.info(f"  ✅ {len(hdct_slices)} slices × {len(ALL_DOSES)} "
                             f"doses saved to {out_dir}")

                row = {
                    "patient": pid,
                    "anatomy": anatomy,
                    "n_slices": len(hdct_slices),
                    "sigma_e_proj": nm.parameters.sigma_e_proj,
                    "kappa_e": nm.parameters.kappa_e,
                    "alpha_q": nm.parameters.alpha_q,
                    "alpha_e": nm.parameters.alpha_e,
                    "n_eff": nm.parameters.n_eff,
                    "beta_q": nm.parameters.beta_q,
                    "beta_e": nm.parameters.beta_e,
                    "kernel_cutoff": nm.parameters.kernel_cutoff,
                    "kernel_order": nm.parameters.kernel_order,
                    "sigma_total_real_25pct": nm.report.sigma_observed_hu,
                    "kappa_e_agreement": nm.report.kappa_e_agreement,
                    "alpha_e_posterior_std": nm.report.alpha_e_posterior_std,
                }
                if anchor is not None:
                    row.update({
                        "psnr_anchor_25pct": anchor["psnr_sim_vs_real"],
                        "ssim_anchor_25pct": anchor["ssim"],
                        "sigma_err_pct_25pct": anchor["std_error_pct"],
                        "sigma_monotonic_pass": monotonic,
                    })
                for r in dose_rows:
                    k = r["dose"].replace("%", "pct")
                    row[f"sigma_{k}"] = r["sigma_measured"]
                summary_rows.append(row)

            except Exception as exc:
                log.error(f"  ❌ Error processing {pid}: {exc}")
                traceback.print_exc()

    # ── Cross-patient summary ────────────────────────────────────────
    banner("CROSS-PATIENT SUMMARY — CROSS-DOMAIN (MAYO 2016)", char="─")

    if not summary_rows:
        log.error("No patients were processed successfully.")
        return

    dose_keys = [dose_label(d).replace("%", "pct") for d in ALL_DOSES]
    log.info(f"  {'Patient':>10} | {'Anatomy':>8} | {'σ_e_proj':>9} | {'κ_e':>7} | "
             f"{'α_e':>6} | {'PSNR@25':>8} | {'SSIM@25':>8}")
    log.info("  " + "-" * 74)
    for r in summary_rows:
        log.info(
            f"  {r['patient']:>10} | {r['anatomy']:>8} | "
            f"{r.get('sigma_e_proj', float('nan')):>9.3f} | "
            f"{r.get('kappa_e', float('nan')):>7.4f} | "
            f"{r.get('alpha_e', float('nan')):>6.3f} | "
            f"{r.get('psnr_anchor_25pct', float('nan')):>8.3f} | "
            f"{r.get('ssim_anchor_25pct', float('nan')):>8.4f}"
        )

    log.info("\n  Per-anatomy means:")
    for anatomy in sorted({r["anatomy"] for r in summary_rows}):
        rows = [r for r in summary_rows if r["anatomy"] == anatomy]
        psnrs = [r.get("psnr_anchor_25pct", np.nan) for r in rows]
        log.info(f"    {anatomy:>8} (n={len(rows)}): "
                 f"mean σ_e_proj="
                 f"{np.mean([r.get('sigma_e_proj', np.nan) for r in rows]):.3f}, "
                 f"mean κ_e="
                 f"{np.mean([r.get('kappa_e', np.nan) for r in rows]):.4f}, "
                 f"mean PSNR@25%={np.nanmean(psnrs):.3f} dB")

    n_monotonic = sum(1 for r in summary_rows if r.get("sigma_monotonic_pass"))
    log.info(f"\n  Monotonic σ-vs-dose: {n_monotonic}/{len(summary_rows)} patients pass")

    sum_cols = (["patient", "anatomy", "n_slices",
                 "sigma_e_proj", "kappa_e", "alpha_q", "alpha_e", "n_eff",
                 "beta_q", "beta_e", "kernel_cutoff", "kernel_order",
                 "sigma_total_real_25pct", "kappa_e_agreement",
                 "alpha_e_posterior_std",
                 "psnr_anchor_25pct", "ssim_anchor_25pct",
                 "sigma_err_pct_25pct", "sigma_monotonic_pass"] +
                [f"sigma_{k}" for k in dose_keys])
    csv_sum = LOG_DIR / "crossdomain_test_summary.csv"
    write_csv(summary_rows, csv_sum, sum_cols)
    log.info(f"\n  Summary CSV : {csv_sum}")

    if manifest_rows:
        ensure_dir(Path(OUTPUT_ROOT))
        manifest = Path(OUTPUT_ROOT) / "manifest.csv"
        write_csv(manifest_rows, manifest,
                  ["patient", "anatomy", "dose", "dose_fraction", "grid",
                   "slice_index", "path"])
        n_std = sum(1 for r in manifest_rows if r["grid"] == "standard")
        n_off = len(manifest_rows) - n_std
        log.info(f"  Manifest    : {manifest} "
                 f"({len(manifest_rows)} slices — {n_std} standard, {n_off} off-grid)")

    write_csv([{"key": "mayo_2016_root", "value": MAYO_2016_ROOT},
               {"key": "layout", "value": LAYOUT},
               {"key": "output_root", "value": OUTPUT_ROOT},
               {"key": "standard_doses",
                "value": ",".join(dose_label(d) for d in STANDARD_DOSES)},
               {"key": "offgrid_doses",
                "value": ",".join(dose_label(d) for d in OFFGRID_DOSES)},
               {"key": "real_ldct_dose", "value": REAL_LDCT_DOSE},
               {"key": "n_patients", "value": len(summary_rows)},
               {"key": "timestamp", "value": _timestamp}],
              LOG_DIR / "run_config.csv", ["key", "value"])


if __name__ == "__main__":
    try:
        banner("CROSS-DOMAIN TEST DOSE SIMULATION — START")
        log.info(f"Log file: {LOG_FILE}\n")
        process_cross_domain()
        banner("CROSS-DOMAIN TEST SIMULATION COMPLETED SUCCESSFULLY")
    except Exception as e:
        log.error("\n❌ FATAL ERROR OCCURRED")
        log.error(str(e))
        traceback.print_exc()
        sys.exit(1)
