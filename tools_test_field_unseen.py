"""What does the dose field do at a dose it never saw?

Fit a DoseEmbeddingField on a SUBSET of doses, then query it at the held-out
ones and outside the training range.  Compares against what the EMA bank would
do in the same situation.
"""
import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main")
from src.da_conditioning import build_conditioner
from src.dose_flow_pipeline import DoseEmbeddingField
from data.dose_noise_dataset import window_normalize

R = "/home/d22001/Dose-Flow/LDCT_Test_HeldOut_matched"
CK = "pretrain_output_v2/pretrain_periodic_ep020.pth"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cond = build_conditioner("medsem", pretrain_ckpt=CK,
                         medsam_ckpt="/home/d22001/Dose-Flow/medsam_vit_b.pth").to(dev).eval()

DOSES = [3, 7, 13, 22, 37, 48, 63, 77, 88]
rows = []
for anatomy, patient, label in [("abdomen", "L004", 0), ("lungs", "C002", 1)]:
    for name in ["slice_0004.npy", "slice_0009.npy"]:
        for dose in DOSES:
            path = f"{R}/{anatomy}/{patient}/{dose}%/{name}"
            image = torch.from_numpy(window_normalize(np.load(path)))[None, None].to(dev)
            with torch.no_grad():
                rows.append((dose / 100.0, label, cond(image).ed.squeeze(0).float()))

doses = torch.tensor([r[0] for r in rows], device=dev)
labels = torch.tensor([r[1] for r in rows], device=dev)
embeddings = torch.stack([r[2] for r in rows])

# hold out 13%, 37% and 77% entirely
held = {0.13, 0.37, 0.77}
train_mask = torch.tensor([float(d) not in held for d in doses.tolist()], device=dev)

field = DoseEmbeddingField(ed_dim=embeddings.shape[1]).to(dev)
optimiser = torch.optim.Adam(field.parameters(), lr=1e-3)
for step in range(3000):
    optimiser.zero_grad()
    predicted = field(doses[train_mask], labels[train_mask])
    loss = nn.functional.mse_loss(predicted, embeddings[train_mask])
    loss.backward(); optimiser.step()

def report(tag, mask):
    with torch.no_grad():
        predicted = field(doses[mask], labels[mask])
        target = embeddings[mask]
        rel = ((predicted - target).norm(dim=1) / target.norm(dim=1)).mean()
        cos = nn.functional.cosine_similarity(predicted, target, dim=1).mean()
    print(f"  {tag:34} relative error {float(rel)*100:5.2f}%   cosine {float(cos):.4f}")

print(f"trained on {int(train_mask.sum())} samples, held out doses {sorted(held)}\n")
report("doses it trained on", train_mask)
report("HELD-OUT doses (13/37/77%)", ~train_mask)

print("\nbehaviour outside the training range (5-100%):")
with torch.no_grad():
    for probe in [0.01, 0.03, 0.50, 1.00, 1.50, 3.00]:
        out = field(torch.tensor([probe], device=dev), torch.tensor([0], device=dev))
        inside = "inside" if 0.03 <= probe <= 1.0 else "OUTSIDE"
        print(f"  dose {probe*100:6.1f}%  {inside:8} ->  norm {float(out.norm()):8.3f}  "
              f"finite {bool(torch.isfinite(out).all())}")
ref = embeddings.norm(dim=1).mean()
print(f"\n  real embedding norm for scale: {float(ref):.3f}")
