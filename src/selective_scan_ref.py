"""Reference selective scan, vendored from VMamba.

`src/emamba2.py` imports a compiled kernel named `selective_scan_vmamba_pt202`
-- built for PyTorch 2.0.2, while this project runs torch 2.10.  A compiled CUDA
extension is ABI-bound to its torch version, so that import has always failed and
been swallowed by a bare `except`, leaving SSMODE="fallback".

That fallback is not a slow-but-correct scan.  It is `out = u` in forward and
`du = dout` with None for every SSM gradient in backward, so the state-space core
returns its input unchanged and 780,800 of the U-Net's parameters (10.5%) never
receive a gradient at all.

This is the authors' own chunked PyTorch implementation, taken verbatim from
`kernels/selective_scan/test_selective_scan_easy.py` in the VMamba repository.
Chunking matters: the closed form divides by a cumulative product of exp(A*dt)
terms that decays without bound, so a single pass over a long sequence overflows.
Processing `chunksize` steps at a time and carrying the state forward keeps the
exponent range bounded.

Written in plain torch ops, so autograd differentiates it and the SSM parameters
train -- unlike the pass-through it replaces.
"""

import torch


def selective_scan_easy(us, dts, As, Bs, Cs, Ds, delta_bias=None, delta_softplus=False, return_last_state=False, chunksize=64):
    """
    # B: batch_size, G: groups, D: dim, N: state dim, L: seqlen
    us: B, G * D, L 
    dts: B, G * D, L
    As: G * D, N
    Bs: B, G, N, L
    Cs: B, G, N, L
    Ds: G * D
    delta_bias: G * D
    # chunksize can be any as you like. But as the chunksize raises, hs may get None, as exp(sum(delta) A) is really small
    """
    def selective_scan_chunk(us, dts, As, Bs, Cs, hprefix):
        """
        partial(h) / partial(t) = Ah + Bu; y = Ch + Du;
        => partial(h*exp(-At)) / partial(t) = Bu*exp(-At);
        => h_t = h_0 + sum_{0}_{t}_{Bu*exp(A(t-v)) dv};
        => h_b = exp(A(dt_a + ... + dt_{b-1})) * (h_a + sum_{a}_{b-1}_{Bu*exp(-A(dt_a + ... + dt_i)) dt_i});
           y_i = C_i*h_i + D*u_i
        """
        """
        us, dts: (L, B, G, D) # L is chunk_size
        As: (G, D, N)
        Bs, Cs: (L, B, G, N)
        Ds: (G, D)
        hprefix: (B, G, D, N)
        """
        ts = dts.cumsum(dim=0)
        Ats = torch.einsum("gdn,lbgd->lbgdn", As, ts).exp()
        # Re-enabled (the upstream file ships this line commented out with
        # `scale = 1` in its place).  With scale = 1, rAts is exp(A*ts) itself,
        # which decays without bound along the chunk, so `dtBus / rAts` divides
        # by a vanishing number and overflows.  The forward still returns finite
        # values, but the BACKWARD produces NaN for delta, A and delta_bias --
        # silent corruption exactly where the pass-through it replaces gave no
        # gradient at all.  Normalising by the chunk's final value makes
        # rAts >= 1 throughout, so the division can no longer blow up; the
        # scale cancels analytically and the result is unchanged where the
        # unscaled form is stable.
        scale = Ats[-1].detach()
        rAts = Ats / scale
        duts = dts * us
        dtBus = torch.einsum("lbgd,lbgn->lbgdn", duts, Bs)
        hs_tmp = rAts * (dtBus / rAts).cumsum(dim=0) 
        hs = hs_tmp + Ats * hprefix.unsqueeze(0)
        ys = torch.einsum("lbgn,lbgdn->lbgd", Cs, hs) 
        return ys, hs
    

    dtype = torch.float32
    # dtype = torch.float16
    inp_dtype = us.dtype
    has_D = Ds is not None
    if chunksize < 1:
        chunksize = Bs.shape[-1]

    dts = dts.to(dtype)
    if delta_bias is not None:
        dts = dts + delta_bias.view(1, -1, 1).to(dtype)
    if delta_softplus:
        dts = torch.nn.functional.softplus(dts)
    
    if len(Bs.shape) == 3:
        Bs = Bs.unsqueeze(1)
    if len(Cs.shape) == 3:
        Cs = Cs.unsqueeze(1)
    B, G, N, L = Bs.shape
    us = us.view(B, G, -1, L).permute(3, 0, 1, 2).to(dtype)
    dts = dts.view(B, G, -1, L).permute(3, 0, 1, 2).to(dtype)
    As = As.view(G, -1, N).to(dtype)
    Bs = Bs.permute(3, 0, 1, 2).to(dtype)
    Cs = Cs.permute(3, 0, 1, 2).to(dtype)
    Ds = Ds.view(G, -1).to(dtype) if has_D else None
    D = As.shape[1]
    
    oys = []
    hprefix = us.new_zeros((B, G, D, N), dtype=dtype)
    for i in range(0, L, chunksize):
        ys, hs = selective_scan_chunk(
            us[i:i + chunksize], dts[i:i + chunksize], 
            As, Bs[i:i + chunksize], Cs[i:i + chunksize], hprefix, 
        )
        oys.append(ys)
        hprefix = hs[-1]

    oys = torch.cat(oys, dim=0)
    if has_D:
        oys = oys + Ds * us
    oys = oys.permute(1, 2, 3, 0).view(B, -1, L)

    # return oys, hprefix.view(B, G * D, N)
    return oys.to(inp_dtype) if not return_last_state else (oys.to(inp_dtype), hprefix.view(B, G * D, N).float())
