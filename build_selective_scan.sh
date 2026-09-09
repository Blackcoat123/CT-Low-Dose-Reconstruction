#!/bin/bash
#SBATCH --job-name=build_ss
#SBATCH --partition=full-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_b200:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=build_ss_%j.log
#SBATCH --error=build_ss_%j.err
#
# Build VMamba's selective_scan CUDA kernel as `selective_scan_cuda_core`,
# the name src/emamba2.py imports.
#
# The kernel shipped with this project was `selective_scan_vmamba_pt202` --
# compiled against PyTorch 2.0.2.  A CUDA extension is ABI-bound to its torch
# version, so under torch 2.10 it could never import, and the resulting
# "fallback" was a pass-through that returned its input and gave the SSM
# parameters no gradient at all.
#
# The pure-PyTorch reference path is already correct and is what runs if this
# build fails, so this is a speed optimisation rather than a dependency.
# conda's cuda-nvcc activation hook reads NVCC_PREPEND_FLAGS without a default,
# so `set -u` kills the job before anything compiles.  Predefine it, and defer
# the strict flags until after activation.
set -eo pipefail
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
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
set -u

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# The CUDA headers are split across two trees in this env: conda puts some under
# targets/x86_64-linux/include, while the pip `nvidia-*` wheels put cuBLAS,
# cuRAND and friends under site-packages/nvidia/<lib>/include.  nvcc only looks
# in the first, so the build failed on `cublas_v2.h: No such file or directory`.
# Collect every nvidia include dir onto CPATH.
# This env carries BOTH CUDA 12 and CUDA 13 headers: nvidia/cublas is v12 while
# nvidia/cu13 is v13.  Mixing them against the 12.8 toolkit fails on CUDA-13-only
# symbols such as `cudaEmulationStrategy`, so the cu13 tree is excluded and the
# major version of every candidate is checked rather than assumed.
NVIDIA_INC=$("$PY_BIN" - <<'PYEOF'
import glob, os, re, site
roots = []
for base in site.getsitepackages():
    for pattern in ("nvidia/*/include", "nvidia/*/*/include"):
        roots += glob.glob(os.path.join(base, pattern))

def cuda_major(directory):
    """Major version of a CUDA include dir, or None if it declares none."""
    for name, pattern in (("cublas_api.h", r"CUBLAS_VER_MAJOR\s+(\d+)"),
                          ("cuda.h", r"CUDA_VERSION\s+(\d+)")):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            match = re.search(pattern, open(path, errors="ignore").read())
            if match:
                value = int(match.group(1))
                return value // 1000 if name == "cuda.h" else value
    return None

kept = [d for d in sorted(set(roots))
        if "cu13" not in d and cuda_major(d) in (None, 12)]
print(":".join(kept))
PYEOF
)
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$NVIDIA_INC:${CPATH:-}"
echo "CPATH entries:"; echo "$CPATH" | tr ':' '\n' | grep -v '^$' | head -12
for h in cublas_v2.h cusparse.h curand.h; do
    found=""
    IFS=':' read -ra DIRS <<< "$CPATH"
    for d in "${DIRS[@]}"; do [ -f "$d/$h" ] && found="$d/$h" && break; done
    echo "  $h -> ${found:-NOT FOUND}"
done

echo "=== toolchain ==="
nvcc --version | tail -2
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"
python -c "import torch;print('device',torch.cuda.get_device_name(0),'cc',torch.cuda.get_device_capability(0))"

# Must live on shared storage: /tmp is node-local, so a source tree staged on
# the login node is invisible to the compute node the build runs on.
SRC=/home/d22001/Dose-Flow/CT-Low-Dose-Reconstruction-main/third_party/selective_scan
cd "$SRC"
# MODE "core" is the one that produces selective_scan_cuda_core
sed -i 's/^MODES = \["oflex"\]/MODES = ["core"]/' setup.py
grep -n '^MODES' setup.py

echo "=== building ==="
"$PIP_BIN" install --no-build-isolation --no-deps -v . 2>&1 | tail -30

echo "=== import check ==="
cd /tmp
python -c "
import selective_scan_cuda_core as m
print('imported OK:', m.__file__)
print('has fwd/bwd:', hasattr(m,'fwd'), hasattr(m,'bwd'))
"
