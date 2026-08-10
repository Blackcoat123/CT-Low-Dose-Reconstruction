from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from torch import nn

from .da_conditioning import BaseConditioner, ConditioningOutput
from .emamba2 import SS2D


def exists(value) -> bool:
    return value is not None


def default(value, default_value):
    if exists(value):
        return value
    return default_value() if callable(default_value) else default_value


class WeightStandardizedConv2d(nn.Conv2d):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        weight = self.weight
        mean = reduce(weight, "o ... -> o 1 1 1", "mean")
        var = reduce(weight, "o ... -> o 1 1 1", partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()
        return F.conv2d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class Block(nn.Module):
    def __init__(self, dim: int, dim_out: int, groups: int = 8) -> None:
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, scale_shift=None) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, groups: int = 8) -> None:
        super().__init__()
        self.block1 = Block(dim, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block1(x) + self.res_conv(x)


class TransposedAttention(nn.Module):
    def __init__(self, dim: int, heads: int, bias: bool = False) -> None:
        super().__init__()
        self.num_heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            dim * 3,
            dim * 3,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=dim * 3,
            bias=bias,
        )
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor, c=None) -> torch.Tensor:
        del c
        batch_size, channels, height, width = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = rearrange(
            out,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=height,
            w=width,
        )
        return self.project_out(out)


class CrossAttention(nn.Module):
    def __init__(self, query_dim: int, context_dim: int = 256, heads: int = 4, dim_head: int = 32) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim), nn.Dropout(0.0))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        x = rearrange(x, "b c h w -> b (h w) c")
        heads = self.heads

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q = rearrange(q, "b n (h d) -> (b h) n d", h=heads)
        k = rearrange(k, "b n (h d) -> (b h) n d", h=heads)
        v = rearrange(v, "b n (h d) -> (b h) n d", h=heads)

        sim = torch.einsum("b i d, b j d -> b i j", q, k) * self.scale
        attn = sim.softmax(dim=-1)
        out = torch.einsum("b i j, b j d -> b i d", attn, v)
        out = rearrange(out, "(b h) n d -> b n (h d)", h=heads)
        out = self.to_out(out)
        return rearrange(out, "b (h w) c -> b c h w", h=height, w=width)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1).unsqueeze(1)) + shift.unsqueeze(1).unsqueeze(1)


class MambaBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        d_state: int,
        expand: float,
        dropout: float,
        cross: bool = False,
        time_emb_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.mamba = SS2D(d_model=hidden_size, d_state=d_state, ssm_ratio=expand, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.ada_ln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, 6 * hidden_size, bias=True),
        )
        heads = max(1, hidden_size // 32)
        self.attn_block = CrossAttention(hidden_size) if cross else TransposedAttention(hidden_size, heads)
        nn.init.constant_(self.ada_ln_modulation[-1].weight, 0)
        nn.init.constant_(self.ada_ln_modulation[-1].bias, 0)

    def forward(self, x: torch.Tensor, context: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada_ln_modulation(time_emb).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1).unsqueeze(1) * self.mamba(
            modulate(self.norm1(x), shift_msa, scale_msa),
            context,
        )
        x = x + gate_mlp.unsqueeze(1).unsqueeze(1) * self.attn_block(
            modulate(self.norm2(x), shift_mlp, scale_mlp).permute(0, 3, 1, 2).contiguous(),
            context,
        ).permute(0, 2, 3, 1).contiguous()
        return x.permute(0, 3, 1, 2)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


def NonLinearity(inplace: bool = False) -> nn.Module:
    return nn.SiLU(inplace)


def Upsample(dim: int, dim_out: int | None = None) -> nn.Module:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample(dim: int, dim_out: int | None = None) -> nn.Module:
    return nn.Conv2d(dim, default(dim_out, dim), 4, 2, 1)


class ConditionedUnet(nn.Module):
    def __init__(
        self,
        conditioner: BaseConditioner,
        dim: int,
        init_dim: int | None = None,
        out_dim: int | None = None,
        dim_mults=(1, 2, 4, 8),
        channels: int = 1,
        self_condition: bool = False,
        resnet_block_groups: int = 8,
    ) -> None:
        super().__init__()
        self.conditioner = conditioner
        self.channels = channels
        self.self_condition = self_condition
        self.random_or_learned_sinusoidal_cond = False

        input_channels = channels + channels * (1 if self_condition else 0) + channels
        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 7, padding=3)

        dims = [init_dim, *map(lambda multiplier: dim * multiplier, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        time_dim = dim * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        self.prompt = nn.Parameter(torch.rand(1, time_dim))
        self.text_mlp = nn.Sequential(
            nn.Linear(self.conditioner.expected_ed_dim, time_dim),
            NonLinearity(),
            nn.Linear(time_dim, time_dim),
        )
        self.prompt_mlp = nn.Linear(time_dim, time_dim)

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)
        base_d_state = 4

        for index, (dim_in, dim_out_value) in enumerate(in_out):
            is_last = index >= (num_resolutions - 1)
            d_state = base_d_state if index == 0 else int(base_d_state * 2 ** index)
            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(dim_in, dim_in),
                        MambaBlock(
                            hidden_size=dim_in,
                            d_state=d_state,
                            expand=2.0,
                            dropout=0.0,
                            cross=False,
                            time_emb_dim=time_dim,
                        ),
                        Downsample(dim_in, dim_out_value)
                        if not is_last
                        else nn.Conv2d(dim_in, dim_out_value, 3, padding=1),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block = block_klass(mid_dim, mid_dim)
        self.mid_attn = MambaBlock(
            hidden_size=mid_dim,
            d_state=int(base_d_state * 2 ** 3),
            expand=2.0,
            dropout=0.0,
            cross=False,
            time_emb_dim=time_dim,
        )

        for index, (dim_in, dim_out_value) in enumerate(reversed(in_out)):
            is_last = index == (len(in_out) - 1)
            d_state = base_d_state if (3 - index) == 0 else int(base_d_state * 2 ** (3 - index))
            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(dim_out_value + dim_in, dim_out_value),
                        MambaBlock(
                            hidden_size=dim_out_value,
                            d_state=d_state,
                            expand=2.0,
                            dropout=0.0,
                            cross=False,
                            time_emb_dim=time_dim,
                        ),
                        Upsample(dim_out_value, dim_in)
                        if not is_last
                        else nn.Conv2d(dim_out_value, dim_in, 3, padding=1),
                    ]
                )
            )

        default_out_dim = channels
        self.out_dim = default(out_dim, default_out_dim)
        self.final_res_block = block_klass(dim * 2, dim)
        self.final_conv = nn.Conv2d(dim, self.out_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        condition_image: torch.Tensor,
        x_self_cond: torch.Tensor | None = None,
        conditioning: ConditioningOutput | None = None,
    ) -> torch.Tensor:
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x[:, : self.channels]))
            x = torch.cat((x_self_cond, x), dim=1)

        conditioning = conditioning if conditioning is not None else self.conditioner(condition_image)
        context = conditioning.ea.unsqueeze(1)

        x = self.init_conv(x)
        residual = x.clone()

        time_emb = self.time_mlp(time)
        prompt_embedding = torch.softmax(self.text_mlp(conditioning.ed), dim=1) * self.prompt
        time_emb = time_emb + self.prompt_mlp(prompt_embedding)

        hidden_states = []
        for res_block, attn, downsample in self.downs:
            x = attn(x, context, time_emb)
            x = res_block(x)
            hidden_states.append(x)
            x = downsample(x)

        x = self.mid_block(x)
        x = self.mid_attn(x, context, time_emb)

        for res_block, attn, upsample in self.ups:
            x = torch.cat((x, hidden_states.pop()), dim=1)
            x = res_block(x)
            x = attn(x, context, time_emb)
            x = upsample(x)

        x = torch.cat((x, residual), dim=1)
        x = self.final_res_block(x)
        return self.final_conv(x)


class ConditionedUnetRes(nn.Module):
    def __init__(
        self,
        conditioner: BaseConditioner,
        dim: int,
        init_dim: int | None = None,
        out_dim: int | None = None,
        dim_mults=(1, 2, 4, 8),
        channels: int = 1,
        self_condition: bool = False,
        resnet_block_groups: int = 8,
        num_unet: int = 1,
    ) -> None:
        super().__init__()
        self.conditioner = conditioner
        self.channels = channels
        self.out_dim = default(out_dim, channels)
        self.random_or_learned_sinusoidal_cond = False
        self.self_condition = self_condition
        self.num_unet = num_unet

        self.unet0 = ConditionedUnet(
            conditioner=conditioner,
            dim=dim,
            init_dim=init_dim,
            out_dim=out_dim,
            dim_mults=dim_mults,
            channels=channels,
            self_condition=self_condition,
            resnet_block_groups=resnet_block_groups,
        )

        if self.num_unet == 2:
            self.unet1 = ConditionedUnet(
                conditioner=conditioner,
                dim=dim,
                init_dim=init_dim,
                out_dim=out_dim,
                dim_mults=dim_mults,
                channels=channels,
                self_condition=self_condition,
                resnet_block_groups=resnet_block_groups,
            )

    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        condition_image: torch.Tensor,
        x_self_cond: torch.Tensor | None = None,
        conditioning: ConditioningOutput | None = None,
    ):
        if self.num_unet == 1:
            return [self.unet0(x, time, condition_image, x_self_cond=x_self_cond, conditioning=conditioning)]
        return [
            self.unet0(x, time[0], condition_image, x_self_cond=x_self_cond, conditioning=conditioning),
            self.unet1(x, time[1], condition_image, x_self_cond=x_self_cond, conditioning=conditioning),
        ]

    def encode_conditioning(self, condition_image: torch.Tensor) -> ConditioningOutput:
        return self.conditioner(condition_image)
