from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .da_backbone import Downsample, MambaBlock, Upsample, WeightStandardizedConv2d


def _safe_groups(channels: int, requested: int) -> int:
    for groups in range(min(channels, requested), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class FiLMResnetBlock(nn.Module):
    def __init__(self, dim: int, dim_out: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        groups = _safe_groups(dim_out, groups)
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()
        self.cond = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim_out * 2))
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.cond(cond).chunk(2, dim=1)
        hidden = self.proj(x)
        hidden = self.norm(hidden)
        hidden = hidden * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        return self.act(hidden) + self.res_conv(x)


class DoseConditionedUNet(nn.Module):
    """Direct dose-to-dose predictor with CNN, SS2D/Mamba, and skip connections."""

    def __init__(
        self,
        *,
        dim: int = 32,
        dim_mults=(1, 2, 4, 8),
        channels: int = 1,
        ea_dim: int = 256,
        ed_dim: int = 1024,
        predict_residual: bool = True,
        resnet_block_groups: int = 8,
        use_checkpoint: bool = True,
        base_d_state: int = 4,
        normalize_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.predict_residual = bool(predict_residual)
        self.use_checkpoint = bool(use_checkpoint)

        init_dim = dim
        self.init_conv = nn.Conv2d(channels, init_dim, 7, padding=3)
        dims = [init_dim, *[dim * multiplier for multiplier in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        cond_dim = dim * 4
        self.cond_dim = cond_dim

        self.dose_mlp = nn.Sequential(
            nn.Linear(3, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        # The frozen encoder's embeddings sit in a very narrow cone: every e_a is
        # at cosine ~0.99 of every other, because a large component is shared by
        # all inputs and swamps the part that varies.  The anatomy signal is
        # genuinely there -- nearest-centroid separates abdomen from lungs 12/12 --
        # but it is only 0.4% of the embedding, so a linear projection sees almost
        # a constant and the term acts as a bias rather than as information
        # (measured std/mean of ea_mlp's output: 1.8%, against 14.1% for the
        # explicit dose scalars).  Removing the shared component first raises the
        # anatomy separation from +0.004 to +0.527, a 129x amplification.
        #
        # This does not rescue e_d, whose dose separation stays at ~0 either way;
        # that one needs the encoder's dose objective fixed, since it never
        # converged during pretraining.
        self.normalize_conditioning = bool(normalize_conditioning)
        if self.normalize_conditioning:
            self.ea_norm: nn.Module = nn.BatchNorm1d(ea_dim)
            self.ed_norm: nn.Module = nn.BatchNorm1d(ed_dim)
        else:
            self.ea_norm = nn.Identity()
            self.ed_norm = nn.Identity()
        self.ea_mlp = nn.Linear(ea_dim, cond_dim)
        self.ed_source_mlp = nn.Linear(ed_dim, cond_dim)
        self.ed_target_mlp = nn.Linear(ed_dim, cond_dim)

        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        # Sizes every Mamba block's SSM state, so it must match the value a
        # checkpoint was trained with or load_state_dict fails on the mamba
        # A_logs / x_proj shapes.  It was previously hardcoded here and drifted
        # away from the released checkpoints; it is a constructor argument now so
        # the value travels with the caller instead.
        base_d_state = int(base_d_state)
        num_resolutions = len(in_out)

        for index, (dim_in, dim_out) in enumerate(in_out):
            is_last = index >= (num_resolutions - 1)
            d_state = base_d_state if index == 0 else int(base_d_state * 2**index)
            self.downs.append(
                nn.ModuleList(
                    [
                        FiLMResnetBlock(dim_in, dim_in, cond_dim, groups=resnet_block_groups),
                        MambaBlock(
                            hidden_size=dim_in,
                            d_state=d_state,
                            expand=2.0,
                            dropout=0.0,
                            cross=False,
                            time_emb_dim=cond_dim,
                        ),
                        Downsample(dim_in, dim_out) if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block = FiLMResnetBlock(mid_dim, mid_dim, cond_dim, groups=resnet_block_groups)
        self.mid_mamba = MambaBlock(
            hidden_size=mid_dim,
            d_state=int(base_d_state * 2**3),
            expand=2.0,
            dropout=0.0,
            cross=False,
            time_emb_dim=cond_dim,
        )

        for index, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = index == (len(in_out) - 1)
            d_state_index = max(0, len(in_out) - 1 - index)
            d_state = base_d_state if d_state_index == 0 else int(base_d_state * 2**d_state_index)
            self.ups.append(
                nn.ModuleList(
                    [
                        FiLMResnetBlock(dim_out + dim_in, dim_out, cond_dim, groups=resnet_block_groups),
                        MambaBlock(
                            hidden_size=dim_out,
                            d_state=d_state,
                            expand=2.0,
                            dropout=0.0,
                            cross=False,
                            time_emb_dim=cond_dim,
                        ),
                        Upsample(dim_out, dim_in) if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1),
                    ]
                )
            )

        self.final_res_block = FiLMResnetBlock(dim * 2, dim, cond_dim, groups=resnet_block_groups)
        self.final_conv = nn.Conv2d(dim, channels, 1)

    def _maybe_checkpoint(self, fn, *args):
        if not self.use_checkpoint or not self.training:
            return fn(*args)
        return checkpoint(fn, *args, use_reentrant=False)

    def build_condition(
        self,
        source_dose: torch.Tensor,
        target_dose: torch.Tensor,
        e_a: torch.Tensor,
        e_d_source: torch.Tensor,
        e_d_target: torch.Tensor,
    ) -> torch.Tensor:
        source_dose = source_dose.float().view(-1)
        target_dose = target_dose.float().view(-1)
        dose_features = torch.stack(
            [source_dose, target_dose, target_dose - source_dose],
            dim=1,
        )
        return (
            self.dose_mlp(dose_features)
            + self.ea_mlp(self.ea_norm(e_a.float()))
            + self.ed_source_mlp(self.ed_norm(e_d_source.float()))
            + self.ed_target_mlp(self.ed_norm(e_d_target.float()))
        )

    def forward(
        self,
        source: torch.Tensor,
        source_dose: torch.Tensor,
        target_dose: torch.Tensor,
        e_a: torch.Tensor,
        e_d_source: torch.Tensor,
        e_d_target: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.build_condition(source_dose, target_dose, e_a, e_d_source, e_d_target)
        context = e_a.float().unsqueeze(1)

        x = self.init_conv(source)
        residual = x.clone()
        hidden_states = []

        for res_block, mamba_block, downsample in self.downs:
            x = self._maybe_checkpoint(lambda x_in, cond_in, block=res_block: block(x_in, cond_in), x, cond)
            x = self._maybe_checkpoint(
                lambda x_in, context_in, cond_in, block=mamba_block: block(x_in, context_in, cond_in),
                x,
                context,
                cond,
            )
            hidden_states.append(x)
            x = downsample(x)

        x = self._maybe_checkpoint(lambda x_in, cond_in, block=self.mid_block: block(x_in, cond_in), x, cond)
        x = self._maybe_checkpoint(
            lambda x_in, context_in, cond_in, block=self.mid_mamba: block(x_in, context_in, cond_in),
            x,
            context,
            cond,
        )

        for res_block, mamba_block, upsample in self.ups:
            x = torch.cat((x, hidden_states.pop()), dim=1)
            x = self._maybe_checkpoint(lambda x_in, cond_in, block=res_block: block(x_in, cond_in), x, cond)
            x = self._maybe_checkpoint(
                lambda x_in, context_in, cond_in, block=mamba_block: block(x_in, context_in, cond_in),
                x,
                context,
                cond,
            )
            x = upsample(x)

        x = torch.cat((x, residual), dim=1)
        x = self._maybe_checkpoint(lambda x_in, cond_in, block=self.final_res_block: block(x_in, cond_in), x, cond)
        residual_prediction = self.final_conv(x)
        if self.predict_residual:
            return source + residual_prediction
        return residual_prediction
