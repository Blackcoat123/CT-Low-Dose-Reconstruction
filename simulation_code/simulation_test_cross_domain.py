"""
CROSS-DOMAIN TEST SIMULATION — Mayo 2016
=========================================

Purpose
-------
Build a **cross-domain** test set: the same simulation method as the training
archive, but applied to a dataset the model has never seen (Mayo 2016 instead
of Mayo 2020). Different scanner generation, different reconstruction kernel,
different patient cohort.

Dose coverage — both grids, deliberately
----------------------------------------
Unlike the in-domain test script (off-grid doses only), this script simulates
**both**:

  * the **standard grid**   5, 10, 15, ..., 95, 100%   — matched to the training
    dose axis, so cross-domain performance is directly comparable to in-domain
    numbers at the same dose levels.
  * the **off-grid levels** 66, 33, 11, 3%             — dose levels absent from
    training, on a domain absent from training. The hardest condition: the
    model must generalise on both axes at once.

Together these answer two separate questions with one archive: "does the method
transfer to a new scanner?" and "does it transfer to a new scanner *and* a new
dose?"

Method
------
Identical to `simulation_com.py`. The noise model, calibration cascade,
per-patient tuning and forward operator are *imported* from that module rather
than reimplemented, so cross-domain and in-domain sets differ only in their
input data — never in their physics.

Calibration note (important)
----------------------------
The two-component split is calibrated **per patient, from that patient's own
HDCT/LDCT pair**. Nothing is carried over from Mayo 2020. A 2016 scanner with a
different detector floor and kernel therefore gets its own σ_electronic and
K_quantum, which is what makes this a fair cross-domain test rather than a
transplanted-parameters one.

Data source
-----------
    <MAYO_2016_ROOT>/HDCT/<PID>/*.dcm|*.IMA     full dose
    <MAYO_2016_ROOT>/LDCT/<PID>/*.dcm|*.IMA     real quarter dose

Same layout as Mayo 2020, different root. If your copy uses the
`full_1mm`/`quarter_1mm` convention instead, set LAYOUT = "full_quarter" below.

Anatomy convention follows the project default: C* → lungs, L* → abdomen. IDs
matching neither prefix fall back to DEFAULT_ANATOMY rather than being dropped,
because the 2016 cohort does not use the 2020 naming consistently.

Output
------
    <OUTPUT_ROOT>/<anatomy>/<PID>/<dose>%/slice_XXXX.npy
    <OUTPUT_ROOT>/manifest.csv
    <LOG_DIR>/validation/<anatomy>/<PID>
    <LOG_DIR>/crossdomain_test_summary.csv
"""

import os
import sys
import csv
import glob
import traceback
import logging
from pathlib import Path
from datetime import datetime

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# SHARED SIMULATION CORE (same physics as the training archive)
# ─────────────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

import simulation_com as sc
from simulation_com import (
    EnhancedCTNoiseModel,
    get_dicom_files,
    load_hu,
    ensure_dir,
    write_csv,
    psnr,
    ssim_metric,
    noise_std_metric,
    compute_comprehensive_metrics,
    validate_noise_distribution,
    compute_nps_2d,
    radial_profile,
    nps_peak_frequency,
    HU_MIN,
    HU_MAX,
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
MAYO_2016_ROOT = "/DATA/grp9/mayo_2016"
HDCT_ROOT = f"{MAYO_2016_ROOT}/HDCT"
LDCT_ROOT = f"{MAYO_2016_ROOT}/LDCT"
OUTPUT_ROOT = "/DATA/grp9/mayo_2016/LDCT_Simulated_Test_CrossDomain"

# Directory layout of the 2016 copy:
#   "hdct_ldct"    -> <root>/HDCT/<PID>/ and <root>/LDCT/<PID>/   (default)
#   "full_quarter" -> <root>/<PID>/full_1mm/ and <root>/<PID>/quarter_1mm/
LAYOUT = "hdct_ldct"
FULL_DIR_NAME = "full_1mm"
QUARTER_DIR_NAME = "quarter_1mm"

# Dose grids. STANDARD matches the training axis; OFFGRID does not.
STANDARD_DOSES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                  0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
                  0.85, 0.90, 0.95, 1.00]
OFFGRID_DOSES = [0.66, 0.33, 0.11, 0.03]

# Everything that gets written, de-duplicated and ordered low→high dose.
ALL_DOSES = sorted(set(STANDARD_DOSES) | set(OFFGRID_DOSES))

VALIDATION_DOSE = REAL_LDCT_DOSE  # 0.25 — the only level with a real reference

# None ⇒ every patient found under the 2016 root. Set an int to cap the run,
# or a dict {anatomy: [pid, ...]} to pin an exact subset.
MAX_PATIENTS_PER_ANATOMY = None
SELECTED_PATIENTS = None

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

    Project convention: C* is chest/lungs, L* is abdomen. The 2016 cohort does
    not follow this consistently, so unknown prefixes fall back to
    DEFAULT_ANATOMY instead of being skipped — dropping them would silently
    shrink the cross-domain test set.
    """
    if pid.upper().startswith("C"):
        return "lungs"
    if pid.upper().startswith("L"):
        return "abdomen"
    return DEFAULT_ANATOMY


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
    si = len(hdct_slices) // 2
    hdct_hu = hdct_slices[si]
    real_ldct = ldct_slices[si]

    log.info(f"\n  Validation for {pid} ({anatomy}), slice {si}/{len(hdct_slices)-1}")

    sim_anchor = nm.simulate_dose(hdct_hu, VALIDATION_DOSE, si)
    anchor = compute_comprehensive_metrics(
        real_ldct, sim_anchor, hdct_hu, dose_label(VALIDATION_DOSE))
    log.info(f"    Anchor @25% (vs real LDCT): "
             f"PSNR={anchor['psnr_sim_vs_real']:.3f} dB, "
             f"SSIM={anchor['ssim']:.4f}, "
             f"σ_real={anchor['std_real']:.3f}, σ_sim={anchor['std_sim']:.3f} HU")

    noise_real_img = real_ldct.astype(np.float64) - hdct_hu.astype(np.float64)
    nps_real_2d = compute_nps_2d(noise_real_img)
    _, nps_real_1d = radial_profile(nps_real_2d)

    rows = []
    log.info(f"    {'Dose':>6} | {'Grid':>8} | {'σ_pred':>8} | {'σ_meas':>8} | "
             f"{'σ_err%':>7} | {'PSNR/HDCT':>10} | {'SSIM/HDCT':>9}")
    log.info("    " + "-" * 74)

    for d in ALL_DOSES:
        label = dose_label(d)
        sim = nm.simulate_dose(hdct_hu, d, si)

        sigma_q, sigma_e, _ = nm.get_noise_components(d)
        # get_noise_std_for_dose applies the high-dose taper and returns the
        # anchor jitter σ at 100%, where the tapered σ_total is exactly 0.
        sigma_pred = nm.get_noise_std_for_dose(d)
        sigma_meas = noise_std_metric(sim, hdct_hu)
        # A relative error is meaningless once σ_pred approaches the sub-HU
        # anchor floor, so report it only where there is real noise to compare.
        sigma_err = (100.0 * abs(sigma_meas - sigma_pred) / sigma_pred
                     if sigma_pred > 1e-3 else float("nan"))

        noise_sim_img = sim.astype(np.float64) - hdct_hu.astype(np.float64)
        nps_sim_2d = compute_nps_2d(noise_sim_img)
        _, nps_sim_1d = radial_profile(nps_sim_2d)
        tests = validate_noise_distribution(noise_real_img, noise_sim_img)

        row = {
            "dose": label,
            "dose_fraction": float(d),
            "grid": dose_kind(d),
            "sigma_quantum_pred": sigma_q,
            "sigma_electronic_pred": sigma_e,
            "sigma_total_pred": sigma_pred,
            "sigma_measured": sigma_meas,
            "sigma_error_pct": sigma_err,
            "psnr_sim_vs_hdct": psnr(hdct_hu, sim),
            "ssim_sim_vs_hdct": ssim_metric(
                hdct_hu.astype(np.float32), sim.astype(np.float32)),
            "nps_peak_freq_idx": nps_peak_frequency(nps_sim_1d),
            "nps_total_power": float(nps_sim_1d.sum()),
            "nps_peak_freq_idx_real25": nps_peak_frequency(nps_real_1d),
            "ks_statistic_vs_real25": tests["ks_statistic"],
        }
        # Only the 25% level has a real counterpart to compare against.
        if abs(d - VALIDATION_DOSE) < 1e-9:
            row["psnr_sim_vs_real25"] = anchor["psnr_sim_vs_real"]
            row["ssim_sim_vs_real25"] = anchor["ssim"]
        rows.append(row)

        log.info(
            f"    {label:>6} | {row['grid']:>8} | {sigma_pred:>8.3f} | "
            f"{sigma_meas:>8.3f} | {sigma_err:>7.2f} | "
            f"{row['psnr_sim_vs_hdct']:>10.3f} | {row['ssim_sim_vs_hdct']:>9.4f}"
        )

    # Monotonicity across the dose sweep (high dose ⇒ less noise).
    #
    # The 100% level is excluded: it is not a noise-injection level at all but
    # the HDCT anchor, carrying only a sub-HU jitter by construction. Including
    # it would compare a jitter floor against a tapered noise level and fail on
    # correct behaviour.
    ordered = sorted((r for r in rows if r["dose_fraction"] < 0.999),
                     key=lambda r: r["dose_fraction"], reverse=True)
    sigmas = [r["sigma_measured"] for r in ordered]
    monotonic = all(a <= b + 1e-6 for a, b in zip(sigmas, sigmas[1:]))
    log.info(f"    Monotonic σ increase as dose falls (5→95%): "
             f"{'✅ PASS' if monotonic else '❌ FAIL'}")

    write_csv(rows, out_dir / f"{pid}_all_dose_metrics.csv", [
        "dose", "dose_fraction", "grid",
        "sigma_quantum_pred", "sigma_electronic_pred", "sigma_total_pred",
        "sigma_measured", "sigma_error_pct",
        "psnr_sim_vs_hdct", "ssim_sim_vs_hdct",
        "psnr_sim_vs_real25", "ssim_sim_vs_real25",
        "nps_peak_freq_idx", "nps_total_power",
        "nps_peak_freq_idx_real25", "ks_statistic_vs_real25",
    ])
    write_csv([anchor], out_dir / f"{pid}_anchor_25pct_metrics.csv", [
        "dose", "std_real", "std_sim", "std_error_pct",
        "psnr_sim_vs_real", "psnr_sim_vs_hdct", "ssim",
        "rmse", "mae", "nrmse",
        "skew_real", "skew_sim", "kurt_real", "kurt_sim",
    ])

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

    n_patients = sum(len(v) for v in patients_by_anatomy.values())

    banner("CROSS-DOMAIN TEST SIMULATION — MAYO 2016")
    log.info(f"Mayo 2016 root : {MAYO_2016_ROOT}  (layout={LAYOUT})")
    log.info(f"Output root    : {OUTPUT_ROOT}")
    log.info(f"Patients ({n_patients}): "
             f"{ {a: len(v) for a, v in patients_by_anatomy.items()} }")
    log.info(f"Standard grid  : {[dose_label(d) for d in STANDARD_DOSES]}")
    log.info(f"Off-grid levels: {[dose_label(d) for d in OFFGRID_DOSES]}")
    log.info(f"Total doses    : {len(ALL_DOSES)} per slice\n")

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
                # carried over from Mayo 2020.
                nm = EnhancedCTNoiseModel(
                    hdct_slices, ldct_slices, anatomy=anatomy,
                    real_ldct_dose=REAL_LDCT_DOSE)

                val_dir = LOG_DIR / "validation" / anatomy / pid
                ensure_dir(val_dir)
                si = len(hdct_slices) // 2
                nm.tune_to_reference_slice(
                    hdct_slices[si], ldct_slices[si], si, val_dir)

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
                            sim = nm.simulate_dose(hdct_hu, d, slice_idx=i)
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
                    "sigma_electronic": nm.sigma_electronic,
                    "quantum_scale": nm.quantum_scale,
                    "K_quantum": nm.K_quantum,
                    "sigma_total_real_25pct": nm.sigma_total_real,
                }
                if anchor is not None:
                    row.update({
                        "psnr_anchor_25pct": anchor["psnr_sim_vs_real"],
                        "ssim_anchor_25pct": anchor["ssim"],
                        "sigma_err_pct_25pct": anchor["std_error_pct"],
                        "sigma_monotonic_pass": monotonic,
                    })
                for r in dose_rows:
                    if r["grid"] == "offgrid":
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

    offgrid_keys = [dose_label(d).replace("%", "pct") for d in OFFGRID_DOSES]
    log.info(f"  {'Patient':>10} | {'Anatomy':>8} | {'σ_elec':>8} | "
             f"{'PSNR@25':>8} | {'SSIM@25':>8}")
    log.info("  " + "-" * 60)
    for r in summary_rows:
        log.info(
            f"  {r['patient']:>10} | {r['anatomy']:>8} | "
            f"{r['sigma_electronic']:>8.3f} | "
            f"{r.get('psnr_anchor_25pct', float('nan')):>8.3f} | "
            f"{r.get('ssim_anchor_25pct', float('nan')):>8.4f}"
        )

    log.info("\n  Per-anatomy means:")
    for anatomy in sorted({r["anatomy"] for r in summary_rows}):
        rows = [r for r in summary_rows if r["anatomy"] == anatomy]
        psnrs = [r.get("psnr_anchor_25pct", np.nan) for r in rows]
        log.info(f"    {anatomy:>8} (n={len(rows)}): "
                 f"mean σ_elec={np.mean([r['sigma_electronic'] for r in rows]):.3f} HU, "
                 f"mean PSNR@25%={np.nanmean(psnrs):.3f} dB")

    n_monotonic = sum(1 for r in summary_rows if r.get("sigma_monotonic_pass"))
    log.info(f"\n  Monotonic σ-vs-dose: {n_monotonic}/{len(summary_rows)} patients pass")

    sum_cols = (["patient", "anatomy", "n_slices", "sigma_electronic",
                 "quantum_scale", "K_quantum", "sigma_total_real_25pct",
                 "psnr_anchor_25pct", "ssim_anchor_25pct",
                 "sigma_err_pct_25pct", "sigma_monotonic_pass"] +
                [f"sigma_{k}" for k in offgrid_keys])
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
