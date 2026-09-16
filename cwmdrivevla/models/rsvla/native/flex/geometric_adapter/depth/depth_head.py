import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
import math
from transformers import AutoModel, AutoModelForCausalLM
from .dpt import DPT


class VisualFeatureAdapter(nn.Module):
    def __init__(self, in_dim, out_dims=[256, 512, 1024, 1024]):
        super().__init__()
        self.stage1_conv = nn.Conv2d(in_dim, out_dims[0], kernel_size=1)
        self.stage2_conv = nn.Sequential(nn.AvgPool2d(2, 2), nn.Conv2d(in_dim, out_dims[1], kernel_size=1))
        self.stage3_conv = nn.Sequential(nn.AvgPool2d(4, 4), nn.Conv2d(in_dim, out_dims[2], kernel_size=1))
        self.stage4_conv = nn.Sequential(nn.AvgPool2d(8, 8), nn.Conv2d(in_dim, out_dims[3], kernel_size=1))

    def forward(self, hidden_states, H, W, grid_h=None, grid_w=None):
        B, L, D = hidden_states.shape
        if grid_h is None or grid_w is None:
            patch_size = 16
            grid_h = H // patch_size
            grid_w = W // patch_size
        if grid_h * grid_w != L:
            s = int(math.sqrt(L))
            if s * s == L:
                grid_h, grid_w = s, s
        x = hidden_states.permute(0, 2, 1).reshape(B, D, grid_h, grid_w)
        return [self.stage1_conv(x), self.stage2_conv(x), self.stage3_conv(x), self.stage4_conv(x)]


class DPTDepthHead(nn.Module):
    def __init__(
        self,
        hidden_size=1536,
        features=256,
        out_channels=[256, 512, 1024, 1024],
        use_sky_head=False,
        patch_size=16,
        merge_size=2,
        output_dim: int = 1,
        activation: str = "exp",
        conf_activation: str = "sigmoid",
    ):
        super().__init__()
        self.adapter = VisualFeatureAdapter(in_dim=hidden_size, out_dims=out_channels)
        self.dpt = DPT(
            dim_in=hidden_size,
            patch_size=patch_size,
            merge_size=merge_size,
            output_dim=output_dim,
            activation=activation,
            conf_activation=conf_activation,
            features=features,
            out_channels=out_channels,
            use_sky_head=use_sky_head,
            norm_type="idt",
        )

    def forward(self, hidden_states, H, W, grid_h=None, grid_w=None, **kwargs):
        hs = hidden_states
        if isinstance(hs, (list, tuple)):
            if len(hs) != 4:
                raise ValueError(f"Expected 4 hidden_states tensors, got len={len(hs)}")
            hs_list = list(hs)
            for i, h in enumerate(hs_list):
                if not torch.is_tensor(h) or h.dim() != 3:
                    raise ValueError(
                        f"hidden_states[{i}] should be a tensor (B, N, C), got {type(h)} shape={getattr(h,'shape',None)}"
                    )
            feats_packaged = [(_h.unsqueeze(1),) for _h in hs_list]
        else:
            if hs.dim() != 3:
                raise ValueError(f"Expected hidden_states to be (B, N, C), got shape={tuple(hs.shape)}")
            hs = hs.unsqueeze(1)
            feats_packaged = [(hs,), (hs,), (hs,), (hs,)]

        outs = self.dpt(feats_packaged, H, W, patch_start_idx=0)
        ret = {"depth": outs[self.dpt.head_main]}
        if self.dpt.has_conf:
            ret["depth_conf"] = outs.get(f"{self.dpt.head_main}_conf")
        return ret

