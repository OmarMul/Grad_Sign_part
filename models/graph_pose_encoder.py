"""
Graph Pose Encoder — GATv2 + Temporal Graph Convolution
========================================================
Encodes skeleton keypoints as a spatial-temporal graph using Graph
Attention Networks v2 (GATv2Conv) from PyTorch Geometric.

Modules:
    :class:`GraphPoseEncoder`
        Spatial GNN that produces per-joint latent features.
    :class:`TemporalGraphConv`
        Applies GNN reasoning across the time dimension with a
        sliding window for temporal context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange
from torch_geometric.nn import GATv2Conv


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GraphPoseEncoderConfig:
    """Configuration for :class:`GraphPoseEncoder` and :class:`TemporalGraphConv`.

    Attributes:
        input_dim: Dimensionality of joint input features (3 for xyz).
        d_graph: Hidden dimension for GNN layers.
        num_gat_layers: Number of GATv2Conv layers.
        gat_heads: Number of attention heads in GATv2Conv.
        gat_dropout: Dropout rate for attention coefficients.
        edge_feature_dim: Dimension of edge attribute embeddings.
        temporal_window: Sliding window size for temporal graph conv.
    """
    input_dim: int = 3
    d_graph: int = 256
    num_gat_layers: int = 3
    gat_heads: int = 4
    gat_dropout: float = 0.1
    edge_feature_dim: int = 16
    temporal_window: int = 5


# ═══════════════════════════════════════════════════════════════════
# Edge Feature Encoder
# ═══════════════════════════════════════════════════════════════════

class EdgeFeatureEncoder(nn.Module):
    """Encodes edge attributes (bone length + joint type) into dense features.

    Args:
        num_joint_types: Number of distinct joint groups (default 4).
        d_edge: Output edge feature dimension.
    """

    def __init__(self, num_joint_types: int = 4, d_edge: int = 16) -> None:
        super().__init__()
        self.joint_type_embedding = nn.Embedding(num_joint_types, d_edge - 1)
        # bone_length (1) + joint_type_emb (d_edge-1) → d_edge
        self.projection = nn.Linear(d_edge, d_edge)

    def forward(
        self,
        bone_lengths: torch.Tensor,
        joint_types: torch.Tensor,
    ) -> torch.Tensor:
        """Encode edge features.

        Args:
            bone_lengths: ``[E]`` scalar bone lengths.
            joint_types: ``[E]`` integer joint type IDs.

        Returns:
            Edge features ``[E, d_edge]``.
        """
        type_emb = self.joint_type_embedding(joint_types)  # [E, d_edge-1]
        bone_feat = bone_lengths.unsqueeze(-1)  # [E, 1]
        combined = torch.cat([bone_feat, type_emb], dim=-1)  # [E, d_edge]
        return self.projection(combined)


# ═══════════════════════════════════════════════════════════════════
# Graph Pose Encoder (Spatial GNN)
# ═══════════════════════════════════════════════════════════════════

class GraphPoseEncoder(nn.Module):
    """Spatial Graph Attention Network over the skeleton topology.

    Processes joint coordinates through multiple GATv2Conv layers with
    residual connections and layer normalization.

    Args:
        config: Encoder configuration.
    """

    def __init__(self, config: GraphPoseEncoderConfig) -> None:
        super().__init__()
        self.config = config

        # ── Input projection ─────────────────────────────────────
        self.input_proj = nn.Linear(config.input_dim, config.d_graph)

        # ── Edge feature encoder ─────────────────────────────────
        self.edge_encoder = EdgeFeatureEncoder(
            num_joint_types=4,
            d_edge=config.edge_feature_dim,
        )

        # ── GATv2Conv layers ─────────────────────────────────────
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i in range(config.num_gat_layers):
            in_channels = config.d_graph
            # GATv2Conv output is heads * out_channels; we project back
            out_channels = config.d_graph // config.gat_heads

            self.gat_layers.append(
                GATv2Conv(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    heads=config.gat_heads,
                    dropout=config.gat_dropout,
                    edge_dim=config.edge_feature_dim,
                    concat=True,  # output dim = heads * out_channels = d_graph
                    add_self_loops=True,
                    share_weights=False,
                )
            )
            self.layer_norms.append(nn.LayerNorm(config.d_graph))
            self.dropouts.append(nn.Dropout(config.gat_dropout))

        # ── Output projection ────────────────────────────────────
        self.output_proj = nn.Sequential(
            nn.Linear(config.d_graph, config.d_graph),
            nn.GELU(),
            nn.LayerNorm(config.d_graph),
        )

    def forward(
        self,
        joint_coords: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        bone_lengths: Optional[torch.Tensor] = None,
        joint_types: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode skeleton joints through the spatial GNN.

        Args:
            joint_coords: Joint coordinates ``[B, N_joints, 3]``.
            edge_index: COO edge index ``[2, E]`` (shared across batch).
            edge_attr: Precomputed edge features ``[E, d_edge]``.
                If *None*, computed from *bone_lengths* and *joint_types*.
            bone_lengths: ``[E]`` bone lengths for edge feature encoding.
            joint_types: ``[E]`` integer joint group IDs for edge encoding.

        Returns:
            Joint-level latent features ``[B, N_joints, D_graph]``.
        """
        B, N, _ = joint_coords.shape

        # Compute edge features if not provided
        if edge_attr is None and bone_lengths is not None and joint_types is not None:
            edge_attr = self.edge_encoder(bone_lengths, joint_types)

        # Process each sample in the batch
        # (PyG GATv2Conv expects [N_total, C] and a single edge_index)
        outputs = []
        for b in range(B):
            x = self.input_proj(joint_coords[b])  # [N, d_graph]

            for gat, norm, drop in zip(
                self.gat_layers, self.layer_norms, self.dropouts
            ):
                residual = x
                x = gat(x, edge_index, edge_attr=edge_attr)  # [N, d_graph]
                x = drop(x)
                x = norm(x + residual)  # Residual connection

            x = self.output_proj(x)  # [N, d_graph]
            outputs.append(x)

        return torch.stack(outputs, dim=0)  # [B, N, d_graph]


# ═══════════════════════════════════════════════════════════════════
# Temporal Graph Convolution
# ═══════════════════════════════════════════════════════════════════

class TemporalGraphConv(nn.Module):
    """Temporal reasoning over graph features with a sliding window.

    For each joint, applies 1-D depthwise convolution over the time
    axis to capture short-range temporal dynamics, then mixes spatial
    information through a GATv2Conv layer.

    Args:
        config: Encoder configuration (uses ``d_graph`` and
            ``temporal_window``).
    """

    def __init__(self, config: GraphPoseEncoderConfig) -> None:
        super().__init__()
        self.config = config

        # ── Temporal 1-D conv (per joint) ────────────────────────
        self.temporal_conv = nn.Conv1d(
            in_channels=config.d_graph,
            out_channels=config.d_graph,
            kernel_size=config.temporal_window,
            padding=config.temporal_window // 2,
            groups=1,
        )
        self.temporal_norm = nn.LayerNorm(config.d_graph)

        # ── Spatial mixing via GATv2Conv ─────────────────────────
        out_per_head = config.d_graph // config.gat_heads
        self.spatial_gat = GATv2Conv(
            in_channels=config.d_graph,
            out_channels=out_per_head,
            heads=config.gat_heads,
            dropout=config.gat_dropout,
            concat=True,
            add_self_loops=True,
        )
        self.spatial_norm = nn.LayerNorm(config.d_graph)
        self.dropout = nn.Dropout(config.gat_dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply temporal + spatial graph convolution.

        Args:
            x: Joint features ``[B, T, N_joints, D_graph]``.
            edge_index: Skeleton edge index ``[2, E]``.

        Returns:
            Temporally-aware features ``[B, T, N_joints, D_graph]``.
        """
        B, T, N, D = x.shape

        # ── Temporal conv: treat each (batch, joint) as a channel sequence ──
        # Reshape to [B*N, D, T] for Conv1d
        x_t = rearrange(x, "b t n d -> (b n) d t")
        x_t = self.temporal_conv(x_t)  # [B*N, D, T]
        x_t = rearrange(x_t, "(b n) d t -> b t n d", b=B, n=N)
        x_t = self.temporal_norm(x_t + x)  # Residual + norm

        # ── Spatial GAT at each time step ────────────────────────
        outputs = []
        for t in range(T):
            frame_features = []
            for b in range(B):
                node_feat = x_t[b, t]  # [N, D]
                residual = node_feat
                out = self.spatial_gat(node_feat, edge_index)
                out = self.dropout(out)
                out = self.spatial_norm(out + residual)
                frame_features.append(out)
            outputs.append(torch.stack(frame_features, dim=0))  # [B, N, D]

        return torch.stack(outputs, dim=1)  # [B, T, N, D]
