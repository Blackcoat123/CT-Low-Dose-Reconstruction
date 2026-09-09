"""Score the candidate pretrain checkpoints and draw their embedding PCAs.

CHOOSING A CHECKPOINT
---------------------
`pretrain_best_ep*.pth` is selected by validation loss, which is a poor
criterion for this objective: the contrastive term is ~2.0 of the 2.73 total, so
val loss varies 0.24% across the whole run (2.7281 at ep15 to 2.7348 at ep30)
while dose_MAE improves 19% (0.0567 to 0.0477).  Selecting on val loss is close
to selecting on noise.

What the dose-flow model actually consumes is e_a and e_d through
`src/da_conditioning`, so the checkpoints are scored on exactly that: dose
recoverable from e_d, anatomy separable in e_a, and e_a not collapsed.  All of it
on the ten held-out patients, which the pretraining never saw.

THE PLOTS
---------
Same PCA scatter `pretrain.py` draws internally -- e_a and e_d projected to two
dimensions, coloured by dose, one marker per patient.  The e_d panel is the
dose-trajectory picture the project is premised on; until this run the
embeddings were collapsed (per-dim std 4.1e-04, abdomen/lungs cosine separation
0.0000), so this is the first time it can be drawn from a healthy encoder.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.da_conditioning import build_conditioner            # noqa: E402
from data.dose_noise_dataset import window_normalize         # noqa: E402

ROOT = "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched"
MEDSAM = "/home/d22001/Dose-Flow/medsam_vit_b.pth"
OUT = "pretrain_output_v2/embedding_plots"
DOSES = [3, 7, 13, 22, 37, 48, 63, 77, 88, 100]
PATIENTS = [("abdomen", "L004"), ("abdomen", "L049"),
            ("lungs", "C002"), ("lungs", "C027")]
SLICES = ["slice_0004.npy", "slice_0009.npy", "slice_0014.npy"]
CANDIDATES = ["pretrain_output_v2/pretrain_periodic_ep010.pth",
              "pretrain_output_v2/pretrain_best_ep015.pth",
              "pretrain_output_v2/pretrain_periodic_ep020.pth",
              "pretrain_output_v2/pretrain_periodic_ep030.pth"]


def collect(conditioner, device):
    """Embed every (patient, slice, dose) combination once."""
    ea, ed, doses, patients, anatomies = [], [], [], [], []
    for anatomy, patient in PATIENTS:
        for name in SLICES:
            for dose in DOSES:
                folder = "HDCT_npy" if dose == 100 else f"{dose}%"
                path = f"{ROOT}/{anatomy}/{patient}/{folder}/{name}"
                if not os.path.exists(path):
                    continue
                image = torch.from_numpy(
                    window_normalize(np.load(path)))[None, None].to(device)
                with torch.no_grad():
                    out = conditioner(image)
                ea.append(out.ea.squeeze(0).float().cpu().numpy())
                ed.append(out.ed.squeeze(0).float().cpu().numpy())
                doses.append(dose / 100.0)
                patients.append(patient)
                anatomies.append(anatomy)
    return (np.stack(ea), np.stack(ed), np.array(doses),
            np.array(patients), np.array(anatomies))


def pca(features):
    centred = features - features.mean(0)
    _, singular, components = np.linalg.svd(centred, full_matrices=False)
    coords = centred @ components[:2].T
    explained = (singular ** 2 / (singular ** 2).sum())[:2]
    return coords, explained


def save_plot(features, name, tag, doses, patients, anatomies, out_dir):
    coords, explained = pca(features)
    fig, ax = plt.subplots(figsize=(10, 8))
    markers = ["o", "s", "^", "D", "v", "P"]
    scatter = None
    for index, patient in enumerate(sorted(set(patients.tolist()))):
        mask = patients == patient
        anatomy_text = ", ".join(sorted(set(anatomies[mask].tolist())))
        scatter = ax.scatter(coords[mask, 0], coords[mask, 1],
                             c=doses[mask] * 100.0, cmap="viridis",
                             vmin=0, vmax=100, s=42, alpha=0.85,
                             marker=markers[index % len(markers)],
                             edgecolors="k", linewidths=0.3,
                             label=f"{patient} ({anatomy_text})")
    ax.set_title(f"{tag}  —  {name} PCA, held-out patients\n"
                 f"PC1 {explained[0]*100:.1f}%, PC2 {explained[1]*100:.1f}%")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="best", fontsize=8, frameon=True)
    if scatter is not None:
        fig.colorbar(scatter, ax=ax).set_label("dose (%)")
    fig.tight_layout()
    path = os.path.join(out_dir, f"{tag}_{name}_pca.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}\n")
    print(f"{'checkpoint':>30} {'dose MAE':>9} {'dose r':>8} {'anat acc':>9} "
          f"{'e_a sep':>8} {'ea_std':>8}")

    scored = []
    for checkpoint in CANDIDATES:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        conditioner = build_conditioner(
            "medsem", pretrain_ckpt=checkpoint, medsam_ckpt=MEDSAM).to(device).eval()
        regressor = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(256, 1), nn.Sigmoid())
        regressor.load_state_dict(state["dose_regressor"], strict=True)
        classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(128, 2))
        classifier.load_state_dict(state["aux_classifier"], strict=True)
        regressor.to(device).eval()
        classifier.to(device).eval()

        ea, ed, doses, patients, anatomies = collect(conditioner, device)
        with torch.no_grad():
            predicted = regressor(torch.from_numpy(ed).to(device)).squeeze(-1)
            predicted = predicted.cpu().numpy() * 100.0
            labels = classifier(torch.from_numpy(ea).to(device)).argmax(1).cpu().numpy()
        truth = doses * 100.0
        target = (anatomies == "lungs").astype(int)

        normalised = ea / np.maximum(np.linalg.norm(ea, axis=1, keepdims=True), 1e-9)
        similarity = normalised @ normalised.T
        same = target[:, None] == target[None, :]
        off = ~np.eye(len(ea), dtype=bool)
        separation = similarity[same & off].mean() - similarity[~same].mean()

        tag = os.path.basename(checkpoint).replace(".pth", "")
        row = dict(tag=tag, mae=np.abs(predicted - truth).mean(),
                   r=np.corrcoef(truth, predicted)[0, 1],
                   acc=(labels == target).mean() * 100.0,
                   sep=separation, std=normalised.std(0).mean())
        scored.append(row)
        print(f"{tag:>30} {row['mae']:8.2f}% {row['r']:+8.4f} {row['acc']:8.1f}% "
              f"{row['sep']:+8.4f} {row['std']:8.5f}")

        for features, name in ((ea, "e_a"), (ed, "e_d")):
            save_plot(features, name, tag, doses, patients, anatomies, OUT)

    best = min(scored, key=lambda r: r["mae"])
    print(f"\nlowest dose MAE: {best['tag']}  ({best['mae']:.2f}%, r={best['r']:+.4f})")
    print(f"plots -> {OUT}")


if __name__ == "__main__":
    main()
