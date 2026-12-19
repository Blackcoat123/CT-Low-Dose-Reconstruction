# Environment

## Why `flow.yml` was not enough

The committed `flow.yml` lists ~150 pip packages but **not `torch`**, `torchvision`
or any CUDA runtime, so recreating an environment from it produces one that
cannot run this project at all. It also predates the Mamba fix below.

Use `environment.yml`, exported from the working `Dflow2` environment.

## Creating the environment

```bash
conda env create -f environment.yml -n Dflow2
conda activate Dflow2
```

Key versions (must stay consistent with each other):

| | |
|---|---|
| python | 3.10 |
| torch | 2.10.0+cu128 |
| cuda-nvcc | 12.8.93 (matches the torch cu128 build) |
| numpy | 2.2.6 |

## The Mamba selective scan

`src/emamba2.py` wants a compiled CUDA kernel called `selective_scan_cuda_core`.
The kernel that shipped with this project was named
`selective_scan_vmamba_pt202` -- built against **PyTorch 2.0.2**. A CUDA
extension is ABI-bound to the torch it was compiled against, so under torch 2.10
that import always failed. The failure was caught by a bare `except` that set
`SSMODE = "fallback"` and warned about "the slower Python selective scan path".

That fallback was not a slower scan. It was:

```python
out = u                                    # forward: returns its input
du = dout; ddelta = dA = dB = dC = dD = None   # backward: no SSM gradient
```

So the state-space core did nothing and 780,800 U-Net parameters (10.5%) never
received a gradient. Every checkpoint produced before this fix trained with an
inert SSM.

### What runs now

`SSMODE = "ref"` uses `src/selective_scan_ref.py`, VMamba's own chunked PyTorch
implementation, vendored from `kernels/selective_scan/test_selective_scan_easy.py`.
Two changes were needed to make it usable:

1. **Numerical stabiliser re-enabled.** Upstream ships `scale = Ats[-1].detach()`
   commented out with `scale = 1` in its place. With `scale = 1` the forward
   stays finite while the *backward* returns NaN for `delta`, `A` and
   `delta_bias` -- silent corruption. Verified the scaled form agrees with the
   unscaled one to 1.9e-06 wherever the latter is numerically valid.

2. **Adaptive chunk size** (`_safe_chunksize` in `src/emamba2.py`). The usable
   chunk length depends on `|A| * sum(delta)` over the chunk, and `d_state`
   doubles per U-Net level so `max|A|` runs 4, 8, 16, 32. Measured on a real
   forward pass, a fixed chunk of 64 costs 6.4 nats at the top level and 43 at
   the bottom, where fp32 overflows and the forward goes non-finite. The chunk
   is now sized from the tensors against a 15-nat budget.

Verified on the full U-Net: forward finite, 0 non-finite gradients, 0 missing
gradients, and all 45 SSM parameter tensors receiving gradients (previously 0).

### Optional: the CUDA kernel

The reference path is correct but slower. To build the real kernel:

```bash
sbatch build_selective_scan.sh
```

It clones VMamba's `kernels/selective_scan`, sets `MODES = ["core"]` (the mode
that produces `selective_scan_cuda_core`) and installs it into `Dflow2`. If it
succeeds, `emamba2.py` picks it up automatically and `SSMODE` becomes `"sscore"`;
if it fails, the reference path still runs. **Never let a failed kernel build
silently reinstate a pass-through** -- that is the bug this section exists for.
