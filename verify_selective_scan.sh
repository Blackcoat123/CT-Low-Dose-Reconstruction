#!/bin/bash
#SBATCH --job-name=verify_ss
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=verify_ss_%j.log
#SBATCH --error=verify_ss_%j.err
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
# `conda activate` is not reliable here -- a shell rc or SLURM prolog re-activates
# Dflow, so `which python` came back as the OLD env even after activating Dflow2,
# and the freshly built kernel looked "not installed".  Address the interpreter
# absolutely instead of trusting PATH.
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
PY_BIN="$CONDA_PREFIX/bin/python"
PIP_BIN="$CONDA_PREFIX/bin/pip"
export PATH="$CONDA_PREFIX/bin:$PATH"
cd /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
echo "python: $PY_BIN"
"$PY_BIN" - <<'PYEOF'
import sys
print("executable:", sys.executable)
import torch   # must precede the extension: it loads libc10.so
import selective_scan_cuda_core as K
print("kernel imported:", K.__file__)
print("fwd/bwd present:", hasattr(K, "fwd"), hasattr(K, "bwd"))

import sys; sys.path.insert(0, ".")
import src.emamba2 as E
print(f"\nSSMODE now = {E.SSMODE!r}   (was 'ref', 'sscore' means the kernel is live)")

# Does the CUDA kernel agree with the reference implementation?
from src.selective_scan_ref import selective_scan_easy
torch.manual_seed(0)
B, G, D, N, L = 2, 4, 16, 4, 256
dev = "cuda"
u  = torch.randn(B, G*D, L, device=dev)
dt = (torch.randn(B, G*D, L, device=dev) * 0.05)
A  = -torch.rand(G*D, N, device=dev) * 4
Bs = torch.randn(B, G, N, L, device=dev)
Cs = torch.randn(B, G, N, L, device=dev)
Ds = torch.randn(G*D, device=dev)
db = torch.randn(G*D, device=dev) * 0.05

ref = selective_scan_easy(u, dt, A, Bs, Cs, Ds, db, delta_softplus=True, chunksize=16)
cuda_out = E.selective_scan_fn(u, dt, A, Bs, Cs, Ds, db, True, 1)
diff = (ref - cuda_out).abs()
print(f"\nCUDA kernel vs reference: max|diff|={float(diff.max()):.3e}  "
      f"mean|diff|={float(diff.mean()):.3e}")
print(f"  relative to signal scale ({float(ref.abs().mean()):.3f}): "
      f"{float(diff.max()/ref.abs().mean()):.2e}")

# gradients through the kernel
for t in (u, dt, A, Bs, Cs, Ds, db):
    t.requires_grad_(True)
out = E.selective_scan_fn(u, dt, A, Bs, Cs, Ds, db, True, 1)
out.sum().backward()
names = ["u","delta","A","B","C","D","delta_bias"]
bad = [n for n, t in zip(names, (u, dt, A, Bs, Cs, Ds, db))
       if t.grad is None or not bool(torch.isfinite(t.grad).all())]
print(f"\ngradients through the CUDA kernel: {'ALL FINITE' if not bad else 'BAD: '+str(bad)}")

# speed
import time
torch.cuda.synchronize(); t0 = time.time()
for _ in range(20): E.selective_scan_fn(u, dt, A, Bs, Cs, Ds, db, True, 1)
torch.cuda.synchronize(); cuda_t = (time.time()-t0)/20
torch.cuda.synchronize(); t0 = time.time()
for _ in range(20): selective_scan_easy(u, dt, A, Bs, Cs, Ds, db, delta_softplus=True, chunksize=16)
torch.cuda.synchronize(); ref_t = (time.time()-t0)/20
print(f"\nspeed: CUDA {cuda_t*1e3:.2f} ms   reference {ref_t*1e3:.2f} ms   "
      f"speedup {ref_t/cuda_t:.1f}x")
PYEOF
