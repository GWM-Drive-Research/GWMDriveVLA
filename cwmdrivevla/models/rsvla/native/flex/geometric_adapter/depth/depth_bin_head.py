"""
基于离散深度bin的深度预测模块，参考BEVDet中的LSS方式。

LSS (Lift-Splat-Shoot) 深度预测方式：
1. 将深度范围离散化为多个bin
2. 对每个像素预测每个深度bin的概率分布
3. 通过加权求和得到最终深度值：depth = sum(prob[i] * bin_center[i])
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .depth_head import VisualFeatureAdapter
from .head_utils import custom_interpolate


class DepthBinHead(nn.Module):
    """
    基于离散深度bin的深度预测头，参考LSS方式。
    
    Args:
        hidden_size: 输入特征维度
        num_depth_bins: 深度bin的数量
        depth_min: 最小深度值
        depth_max: 最大深度值
        bin_mode: bin分布模式，'linear'或'log'
        features: 中间特征维度
        out_channels: 多尺度特征通道数
        patch_size: patch大小
        merge_size: merge大小
    """
    
    def __init__(
        self,
        hidden_size: int = 1536,
        num_depth_bins: int = 112,
        depth_min: float = 0.1,
        depth_max: float = 60.0,
        bin_mode: str = "linear",
        features: int = 256,
        out_channels: list[int] = [256, 512, 1024, 1024],
        patch_size: int = 16,
        merge_size: int = 2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_depth_bins = num_depth_bins
        self.depth_min = depth_min
        self.depth_max = depth_max
        self.bin_mode = bin_mode
        self.patch_size = patch_size
        self.merge_size = merge_size
        
        # 特征适配器
        self.adapter = VisualFeatureAdapter(in_dim=hidden_size, out_dims=out_channels)
        
        # 构建深度bin中心值
        self.register_buffer("depth_bin_centers", self._create_depth_bins())
        
        # 多尺度特征融合
        self.scratch = self._make_scratch(out_channels, features)
        
        # 深度bin预测头
        head_features_1 = features
        head_features_2 = 32
        self.output_conv1 = nn.Conv2d(head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(head_features_1 // 2, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, num_depth_bins, kernel_size=1, stride=1, padding=0),
        )
    
    def _create_depth_bins(self) -> torch.Tensor:
        """
        创建深度bin中心值。
        
        Returns:
            depth_bin_centers: (num_depth_bins,) 每个bin的中心深度值
        """
        if self.bin_mode == "linear":
            # 线性分布
            bin_centers = torch.linspace(
                self.depth_min, 
                self.depth_max, 
                self.num_depth_bins,
                dtype=torch.float32
            )
        elif self.bin_mode == "log":
            # 对数分布（更关注近距离）
            log_min = math.log(self.depth_min)
            log_max = math.log(self.depth_max)
            log_centers = torch.linspace(log_min, log_max, self.num_depth_bins, dtype=torch.float32)
            bin_centers = torch.exp(log_centers)
        else:
            raise ValueError(f"Unknown bin_mode: {self.bin_mode}, should be 'linear' or 'log'")
        
        return bin_centers
    
    def _make_scratch(self, in_channels: list[int], out_features: int) -> nn.Module:
        """构建多尺度特征融合模块"""
        scratch = nn.Module()
        
        # 特征投影层
        scratch.layer1_rn = nn.Conv2d(in_channels[0], out_features, 3, 1, 1, bias=False)
        scratch.layer2_rn = nn.Conv2d(in_channels[1], out_features, 3, 1, 1, bias=False)
        scratch.layer3_rn = nn.Conv2d(in_channels[2], out_features, 3, 1, 1, bias=False)
        scratch.layer4_rn = nn.Conv2d(in_channels[3], out_features, 3, 1, 1, bias=False)
        
        # 特征融合层
        scratch.refinenet1 = self._make_fusion_block(out_features)
        scratch.refinenet2 = self._make_fusion_block(out_features)
        scratch.refinenet3 = self._make_fusion_block(out_features)
        scratch.refinenet4 = self._make_fusion_block(out_features, has_residual=False)
        
        return scratch
    
    def _make_fusion_block(self, features: int, has_residual: bool = True) -> nn.Module:
        """构建特征融合块"""
        return FeatureFusionBlock(features, has_residual=has_residual)
    
    def forward(
        self, 
        hidden_states: torch.Tensor, 
        H: int, 
        W: int, 
        grid_h: Optional[int] = None, 
        grid_w: Optional[int] = None,
        output_resolution: str = "full",
        **kwargs
    ) -> dict[str, torch.Tensor]:
        """
        前向传播。
        
        Args:
            hidden_states: (B, N, D) 输入特征
            H: 图像高度
            W: 图像宽度
            grid_h: 特征图高度（可选）
            grid_w: 特征图宽度（可选）
            output_resolution: 输出分辨率模式
                - "full": 上采样到全分辨率 (H, W) - 用于可视化/推理
                - "token": 保持在 token 分辨率 (ph, pw) - 用于训练损失计算（推荐）
        
        Returns:
            dict包含:
                - depth: (B, H_out, W_out) 预测的深度图
                - depth_bin_logits: (B, num_depth_bins, H_out, W_out) 深度bin的logits
                - depth_bin_probs: (B, num_depth_bins, H_out, W_out) 深度bin的概率分布
        """
        # 获取多尺度特征
        feats = self.adapter(hidden_states, H, W, grid_h, grid_w)
        
        # 特征融合
        fused = self._fuse_features(feats)
        
        # 计算输出尺寸
        ph, pw = H // (self.patch_size * self.merge_size), W // (self.patch_size * self.merge_size)
        h_out = int(ph * self.patch_size * self.merge_size)
        w_out = int(pw * self.patch_size * self.merge_size)
        
        # 深度bin预测
        x = self.output_conv1(fused)
        
        # 根据 output_resolution 决定是否上采样
        # 注意：上采样到全分辨率会引入 bilinear 插值伪影，因为预测本质上是 patch 级别的。
        # 推荐在训练时使用 "token" 分辨率，并将 GT 下采样到相同分辨率进行比较。
        # 这样可以：
        # 1. 避免上采样伪影
        # 2. 语义匹配（patch 级预测 vs patch 级 GT）
        # 3. 计算效率更高
        # 4. 训练更稳定
        if output_resolution == "token":
            # 保持在 token 分辨率，避免上采样伪影
            # 这样预测和 GT 都在同一语义级别（patch 级别）
            h_out, w_out = ph, pw
        
        x = custom_interpolate(x, (h_out, w_out), mode="bilinear", align_corners=True)
        depth_bin_logits = self.output_conv2(x)  # (B, num_depth_bins, H_out, W_out)
        
        # 计算概率分布
        depth_bin_probs = F.softmax(depth_bin_logits, dim=1)  # (B, num_depth_bins, H_out, W_out)
        
        # 加权求和得到最终深度值
        # depth_bin_centers: (num_depth_bins,)
        # depth_bin_probs: (B, num_depth_bins, H_out, W_out)
        depth_bin_centers = self.depth_bin_centers.view(1, -1, 1, 1)  # (1, num_depth_bins, 1, 1)
        depth = torch.sum(depth_bin_probs * depth_bin_centers, dim=1)  # (B, H_out, W_out)
        
        return {
            "depth": depth,
            "depth_bin_logits": depth_bin_logits,
            "depth_bin_probs": depth_bin_probs,
        }
    
    def _fuse_features(self, feats: list[torch.Tensor]) -> torch.Tensor:
        """融合多尺度特征"""
        l1, l2, l3, l4 = feats
        
        # 特征投影
        l1_rn = self.scratch.layer1_rn(l1)
        l2_rn = self.scratch.layer2_rn(l2)
        l3_rn = self.scratch.layer3_rn(l3)
        l4_rn = self.scratch.layer4_rn(l4)
        
        # 自底向上融合
        out = self.scratch.refinenet4(l4_rn, size=l3_rn.shape[2:])
        out = self.scratch.refinenet3(out, l3_rn, size=l2_rn.shape[2:])
        out = self.scratch.refinenet2(out, l2_rn, size=l1_rn.shape[2:])
        out = self.scratch.refinenet1(out, l1_rn)
        
        return out


class ResidualConvUnit(nn.Module):
    """残差卷积单元"""
    
    def __init__(self, features: int, groups: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1, bias=True, groups=groups)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True, groups=groups)
        self.activation = nn.ReLU(inplace=True)
        self.skip_add = nn.quantized.FloatFunctional()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return self.skip_add.add(out, x)


class FeatureFusionBlock(nn.Module):
    """特征融合块"""
    
    def __init__(self, features: int, has_residual: bool = True):
        super().__init__()
        self.has_residual = has_residual
        self.resConfUnit1 = ResidualConvUnit(features) if has_residual else None
        self.resConfUnit2 = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, 1, 1, 0, bias=True)
        self.skip_add = nn.quantized.FloatFunctional()
    
    def forward(self, *xs: torch.Tensor, size: Optional[tuple[int, int]] = None) -> torch.Tensor:
        y = xs[0]
        
        # 残差连接
        if self.has_residual and len(xs) > 1 and self.resConfUnit1 is not None:
            y = self.skip_add.add(y, self.resConfUnit1(xs[1]))
        
        y = self.resConfUnit2(y)
        
        # 上采样
        if size is not None:
            y = custom_interpolate(y, size=size, mode="bilinear", align_corners=True)
        else:
            y = custom_interpolate(y, scale_factor=2, mode="bilinear", align_corners=True)
        
        y = self.out_conv(y)
        return y
