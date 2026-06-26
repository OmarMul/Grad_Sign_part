"""
Spatial-Temporal 3D CNN — SlowFast Architecture
================================================
Dual-pathway 3D CNN inspired by the SlowFast network for video
understanding, adapted for keypoint motion analysis.

- **Slow pathway**: captures global body posture at reduced temporal
  resolution (1/4 stride).
- **Fast pathway**: captures fine finger/hand motions at full temporal
  resolution with narrow channels.
- **Lateral connections**: fuse information from Fast → Slow.

Also includes a :class:`KeypointToHeatmap` converter that transforms
raw ``(x, y, z)`` keypoints into Gaussian heatmap volumes suitable for
3D CNN input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class SpatialTemporalCNNConfig:
    """Configuration for :class:`SpatialTemporalCNN`.

    Attributes:
        d_cnn: Output feature dimension.
        slow_channels: Channel sizes for each Slow pathway conv block.
        fast_channels: Channel sizes for each Fast pathway conv block.
        temporal_stride_slow: Temporal stride for the Slow pathway.
        heatmap_size: Spatial resolution ``H = W`` of input heatmaps.
        input_channels: Number of input channels (default 3 for xyz).
    """
    d_cnn: int = 512
    slow_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    fast_channels: List[int] = field(default_factory=lambda: [8, 16, 32])
    temporal_stride_slow: int = 4
    heatmap_size: int = 16
    input_channels: int = 3


# ═══════════════════════════════════════════════════════════════════
# Keypoint → Heatmap Converter
# ═══════════════════════════════════════════════════════════════════

class KeypointToHeatmap(nn.Module):
    """Converts raw keypoint coordinates to 3D Gaussian heatmap volumes.

    For each joint at ``(x, y, z)``, a Gaussian blob is rendered on a
    ``[C, H, W]`` spatial grid. The *z* coordinate is encoded in a
    separate channel.

    Args:
        heatmap_size: Spatial resolution ``H = W``.
        sigma: Standard deviation of the Gaussian blob.
    """

    def __init__(self, heatmap_size: int = 16, sigma: float = 1.5) -> None:
        super().__init__()
        self.heatmap_size = heatmap_size
        self.sigma = sigma

        # Pre-compute coordinate grids (registered as buffers)
        coords = torch.arange(heatmap_size, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_x", grid_x)  # [H, W]
        self.register_buffer("grid_y", grid_y)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """Render keypoint heatmap volumes.

        Args:
            keypoints: Coordinates ``[B, T, N_joints, 3]`` in range
                ``[-1, 1]`` (normalized).

        Returns:
            Heatmap volumes ``[B, N_joints, T, H, W]`` — note the
            channel dim uses joints as channels for the 3D CNN input.
        """
        B, T, N, _ = keypoints.shape
        H = W = self.heatmap_size

        # Map coordinates from [-1,1] to [0, H-1]
        x = (keypoints[..., 0] + 1.0) * 0.5 * (H - 1)  # [B, T, N]
        y = (keypoints[..., 1] + 1.0) * 0.5 * (W - 1)

        # Reshape for broadcasting: [B, T, N, 1, 1]
        x = x.unsqueeze(-1).unsqueeze(-1)
        y = y.unsqueeze(-1).unsqueeze(-1)

        # grid_x, grid_y: [H, W] → broadcast to [1, 1, 1, H, W]
        gx = self.grid_x.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        gy = self.grid_y.unsqueeze(0).unsqueeze(0).unsqueeze(0)

        # Gaussian heatmaps: [B, T, N, H, W]
        heatmaps = torch.exp(
            -((gx - x) ** 2 + (gy - y) ** 2) / (2 * self.sigma ** 2)
        )

        # Rearrange to [B, N, T, H, W] — joints as channels
        heatmaps = rearrange(heatmaps, "b t n h w -> b n t h w")
        return heatmaps


# ═══════════════════════════════════════════════════════════════════
# Conv3D Block
# ═══════════════════════════════════════════════════════════════════

class Conv3DBlock(nn.Module):
    """Single 3D convolution block: Conv3D → BatchNorm3D → ReLU.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: 3D kernel size.
        stride: 3D stride.
        padding: 3D padding.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        stride: Tuple[int, int, int] = (1, 1, 1),
        padding: Tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``[B, C, T, H, W]``

        Returns:
            ``[B, C_out, T', H', W']``
        """
        return self.relu(self.bn(self.conv(x)))


# ═══════════════════════════════════════════════════════════════════
# Lateral Connection (Fast → Slow)
# ═══════════════════════════════════════════════════════════════════

class LateralConnection(nn.Module):
    """Fuses Fast pathway features into the Slow pathway.

    Uses a 3D convolution to match the temporal dimension of the Slow
    pathway before concatenation along the channel axis.

    Args:
        fast_channels: Number of channels in the Fast pathway.
        temporal_ratio: Temporal downsampling ratio (Slow/Fast stride).
    """

    def __init__(self, fast_channels: int, temporal_ratio: int = 4) -> None:
        super().__init__()
        self.transform = nn.Conv3d(
            fast_channels, fast_channels,
            kernel_size=(temporal_ratio + 1, 1, 1),
            stride=(temporal_ratio, 1, 1),
            padding=(temporal_ratio // 2, 0, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(fast_channels)

    def forward(
        self,
        fast_feat: torch.Tensor,
        slow_feat: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse fast features into slow features via concatenation.

        Args:
            fast_feat: ``[B, C_fast, T_fast, H, W]``
            slow_feat: ``[B, C_slow, T_slow, H, W]``

        Returns:
            Concatenated features ``[B, C_slow + C_fast, T_slow, H, W]``.
        """
        fast_transformed = self.bn(self.transform(fast_feat))

        # Match temporal dimension if slightly off due to rounding
        if fast_transformed.size(2) != slow_feat.size(2):
            fast_transformed = F.interpolate(
                fast_transformed,
                size=slow_feat.shape[2:],
                mode="trilinear",
                align_corners=False,
            )

        return torch.cat([slow_feat, fast_transformed], dim=1)


# ═══════════════════════════════════════════════════════════════════
# SlowFast 3D CNN
# ═══════════════════════════════════════════════════════════════════

class SpatialTemporalCNN(nn.Module):
    """SlowFast-inspired dual-pathway 3D CNN for motion feature extraction.

    Architecture:
        - **Slow pathway**: 3 × Conv3D blocks with temporal stride,
          capturing global body posture.
        - **Fast pathway**: 3 × Conv3D blocks at full temporal resolution
          with narrow channels, capturing fine finger motion.
        - **Lateral connections**: fuse Fast → Slow at each stage.
        - Final global average pooling → linear → output features.

    Args:
        config: CNN configuration.
        num_joints: Number of input joints (used as input channels).
    """

    def __init__(
        self,
        config: SpatialTemporalCNNConfig,
        num_joints: int = 131,
    ) -> None:
        super().__init__()
        self.config = config
        slow_ch = config.slow_channels
        fast_ch = config.fast_channels

        # ── Slow pathway ─────────────────────────────────────────
        self.slow_blocks = nn.ModuleList()
        slow_in = num_joints
        for i, out_c in enumerate(slow_ch):
            temporal_stride = config.temporal_stride_slow if i == 0 else 1
            self.slow_blocks.append(
                Conv3DBlock(
                    in_channels=slow_in + (fast_ch[i - 1] if i > 0 else 0),
                    out_channels=out_c,
                    kernel_size=(3, 3, 3),
                    stride=(temporal_stride, 1, 1) if i == 0 else (1, 1, 1),
                    padding=(1, 1, 1),
                )
            )
            slow_in = out_c

        # ── Fast pathway ─────────────────────────────────────────
        self.fast_blocks = nn.ModuleList()
        fast_in = num_joints
        for out_c in fast_ch:
            self.fast_blocks.append(
                Conv3DBlock(
                    in_channels=fast_in,
                    out_channels=out_c,
                    kernel_size=(3, 3, 3),
                    stride=(1, 1, 1),
                    padding=(1, 1, 1),
                )
            )
            fast_in = out_c

        # ── Lateral connections ──────────────────────────────────
        self.laterals = nn.ModuleList()
        for i in range(len(fast_ch) - 1):
            ratio = config.temporal_stride_slow if i == 0 else 1
            self.laterals.append(
                LateralConnection(fast_ch[i], temporal_ratio=max(ratio, 1))
            )

        # ── Final pooling & projection ───────────────────────────
        final_channels = slow_ch[-1]
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(final_channels, config.d_cnn),
            nn.GELU(),
            nn.LayerNorm(config.d_cnn),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract motion features from heatmap volumes.

        Args:
            x: Heatmap volumes ``[B, C, T, H, W]`` where ``C`` =
                number of joints.

        Returns:
            Motion feature vector ``[B, D_cnn]``.
        """
        slow = x
        fast = x

        for i in range(len(self.slow_blocks)):
            fast = self.fast_blocks[i](fast)
            if i == 0:
                slow = self.slow_blocks[i](slow)
            else:
                # Fuse fast → slow via lateral connection
                fused = self.laterals[i - 1](fast, slow)
                slow = self.slow_blocks[i](fused)

        # Global average pooling over (T, H, W)
        pooled = self.global_pool(slow)  # [B, C, 1, 1, 1]
        pooled = pooled.flatten(1)  # [B, C]
        return self.fc(pooled)  # [B, D_cnn]
