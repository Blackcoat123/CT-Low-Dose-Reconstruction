#!/bin/bash
#SBATCH --job-name=bench_ss
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=bench_ss_%j.log
#SBATCH --error=bench_ss_%j.err
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Dflow2
export CONDA_PREFIX="$HOME/miniconda3/envs/Dflow2"
PY_BIN="$CONDA_PREFIX/bin/python"
cd /home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main
"$PY_BIN" - <<'PYEOF'
import sys, time, torch; sys.path.insert(0,".")
import src.emamba2 as E
from src.selective_scan_ref import selective_scan_easy
print(f"SSMODE = {E.SSMODE!r}\n")

def bench(fn, *a, n=20, **k):
    for _ in range(3): fn(*a, **k)
    torch.cuda.synchronize(); t0=time.time()
    for _ in range(n): fn(*a, **k)
    torch.cuda.synchronize(); return (time.time()-t0)/n*1e3

# shapes the U-Net actually produces: K=4 directions, d_state doubles per level
print(f"{'level':>6} {'L':>7} {'C':>5} {'N':>4} {'CUDA ms':>9} {'ref ms':>9} {'winner':>9}")
for lvl,(L,C,N) in enumerate([(65536,32,4),(16384,64,8),(4096,128,16),(1024,256,32)]):
    B,G = 1,4
    u  = torch.randn(B,G*C,L,device="cuda")
    dt = torch.randn(B,G*C,L,device="cuda")*0.05
    A  = -torch.rand(G*C,N,device="cuda")*N
    Bs = torch.randn(B,G,N,L,device="cuda")
    Cs = torch.randn(B,G,N,L,device="cuda")
    Ds = torch.randn(G*C,device="cuda")
    db = torch.randn(G*C,device="cuda")*0.05
    try:
        tc = bench(E.SelectiveScan.apply, u,dt,A,Bs,Cs,Ds,db,True,1, n=5) if E.SSMODE!="ref" else float("nan")
    except Exception as ex:
        tc = float("nan"); print(f"   CUDA failed at level {lvl}: {type(ex).__name__}: {str(ex)[:80]}")
    ch = E._safe_chunksize(dt,A,db,True)
    tr = bench(selective_scan_easy, u,dt,A,Bs,Cs,Ds,db, delta_softplus=True, chunksize=ch, n=5)
    win = "ref" if (tc!=tc or tr<tc) else "CUDA"
    print(f"{lvl:6} {L:7} {C:5} {N:4} {tc:9.2f} {tr:9.2f} {win:>9}   (chunk={ch})")
PYEOF
