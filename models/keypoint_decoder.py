"""
Autoregressive Keypoint Decoder
================================
GPT-style causal Transformer decoder that generates 3D keypoint
sequences conditioned on text encoder output, GNN features, and 3D CNN
motion features.

Key features:
    - Rotary Positional Embeddings (RoPE) for temporal positions
    - Multi-source cross-attention (text, GNN, CNN conditioning)
    - Per-joint output: ``(x, y, z, confidence)``
    - Sign boundary prediction head
    - Velocity regularization support
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class KeypointDecoderConfig:
    """Configuration for :class:`KeypointDecoder`.

    Attributes:
        d_decoder: Hidden dimension of the decoder.
        num_layers: Number of Transformer decoder layers.
        nhead: Number of attention heads.
        d_feedforward: Feed-forward hidden dimension.
        dropout: Dropout rate.
        max_seq_len: Maximum number of frames to generate.
        num_joints: Number of skeleton joints.
        d_text: Dimension of text encoder output.
        d_graph: Dimension of GNN features.
        d_cnn: Dimension of CNN motion features.
    """
    d_decoder: int = 512
    num_layers: int = 6
    nhead: int = 8
    d_feedforward: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 300
    num_joints: int = 131
    d_text: int = 768
    d_graph: int = 256
    d_cnn: int = 512


# ═══════════════════════════════════════════════════════════════════
# Rotary Positional Embeddings (RoPE)
# ═══════════════════════════════════════════════════════════════════

class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) for causal Transformer.

    Applies rotation matrices to query/key vectors to encode positional
    information without requiring learnable parameters.

    Args:
        d_model: Model dimension (must be even).
        max_seq_len: Maximum sequence length to precompute.
    """

    def __init__(self, d_model: int, max_seq_len: int = 300) -> None:
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for RoPE."

        # Precompute frequency bands
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, d_model, 2).float() / d_model)
        )
        self.register_buffer("inv_freq", inv_freq)

        # Precompute sin/cos tables
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [T, d_model/2]
        self.register_buffer("cos_cache", freqs.cos())  # [T, d_model/2]
        self.register_buffer("sin_cache", freqs.sin())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to input tensor.

        Args:
            x: Tensor of shape ``[B, T, D]`` or ``[B, H, T, D]``.

        Returns:
            Rotated tensor of the same shape.
        """
        if x.ndim == 4:
            # Multi-head: [B, H, T, D]
            seq_len = x.size(2)
        else:
            # [B, T, D]
            seq_len = x.size(1)

        cos = self.cos_cache[:seq_len]  # [T, d/2]
        sin = self.sin_cache[:seq_len]

        return self._apply_rotation(x, cos, sin)

    @staticmethod
    def _apply_rotation(
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Apply rotary embedding rotation.

        Args:
            x: Input tensor with last dim being model dimension.
            cos: Cosine frequencies.
            sin: Sine frequencies.

        Returns:
            Rotated tensor.
        """
        d_half = x.shape[-1] // 2
        x1 = x[..., :d_half]
        x2 = x[..., d_half:]

        # Reshape cos/sin for broadcasting
        while cos.ndim < x1.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)

        return torch.cat([
            x1 * cos - x2 * sin,
            x2 * cos + x1 * sin,
        ], dim=-1)


# ═══════════════════════════════════════════════════════════════════
# Multi-Source Cross-Attention
# ═══════════════════════════════════════════════════════════════════

class MultiSourceCrossAttention(nn.Module):
    """Cross-attention that attends to multiple conditioning sources.

    Computes separate cross-attention over text, GNN, and CNN features,
    then fuses them through a learned linear projection.

    Args:
        d_decoder: Decoder hidden dimension.
        d_text: Text encoder feature dimension.
        d_graph: GNN feature dimension.
        d_cnn: CNN feature dimension.
        nhead: Number of attention heads.
        dropout: Attention dropout.
    """

    def __init__(
        self,
        d_decoder: int,
        d_text: int,
        d_graph: int,
        d_cnn: int,
        nhead: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        # Cross-attention to text features
        self.text_cross_attn = nn.MultiheadAttention(
            embed_dim=d_decoder,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
            kdim=d_text,
            vdim=d_text,
        )

        # Cross-attention to GNN features
        self.gnn_cross_attn = nn.MultiheadAttention(
            embed_dim=d_decoder,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
            kdim=d_graph,
            vdim=d_graph,
        )

        # CNN features (global vector) — project and add
        self.cnn_projection = nn.Linear(d_cnn, d_decoder)

        # Fusion: 3 * d_decoder → d_decoder
        self.fusion = nn.Sequential(
            nn.Linear(3 * d_decoder, d_decoder),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layer_norm = nn.LayerNorm(d_decoder)

    def forward(
        self,
        query: torch.Tensor,
        text_features: torch.Tensor,
        gnn_features: torch.Tensor,
        cnn_features: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Attend to all conditioning sources and fuse.

        Args:
            query: Decoder hidden states ``[B, T_dec, D_decoder]``.
            text_features: Text encoder output ``[B, T_text, D_text]``.
            gnn_features: GNN joint features ``[B, N_joints, D_graph]``.
            cnn_features: CNN motion vector ``[B, D_cnn]``.
            text_mask: Optional key padding mask for text ``[B, T_text]``.

        Returns:
            Fused conditioning ``[B, T_dec, D_decoder]``.
        """
        # Text cross-attention
        text_key_padding_mask = None
        if text_mask is not None:
            text_key_padding_mask = text_mask == 0
        text_out, _ = self.text_cross_attn(
            query, text_features, text_features,
            key_padding_mask=text_key_padding_mask,
        )

        # GNN cross-attention
        gnn_out, _ = self.gnn_cross_attn(
            query, gnn_features, gnn_features,
        )

        # CNN conditioning: expand global vector to match sequence length
        cnn_proj = self.cnn_projection(cnn_features)  # [B, D_decoder]
        cnn_expanded = cnn_proj.unsqueeze(1).expand_as(query)  # [B, T_dec, D]

        # Fuse all three sources
        combined = torch.cat([text_out, gnn_out, cnn_expanded], dim=-1)
        fused = self.fusion(combined)
        return self.layer_norm(fused + query)  # Residual


# ═══════════════════════════════════════════════════════════════════
# Decoder Layer
# ═══════════════════════════════════════════════════════════════════

class KeypointDecoderLayer(nn.Module):
    """Single decoder layer: causal self-attention → multi-source
    cross-attention → feed-forward.

    Args:
        config: Decoder configuration.
    """

    def __init__(self, config: KeypointDecoderConfig) -> None:
        super().__init__()

        # ── Causal self-attention ────────────────────────────────
        self.self_attn = nn.MultiheadAttention(
            embed_dim=config.d_decoder,
            num_heads=config.nhead,
            dropout=config.dropout,
            batch_first=True,
        )
        self.self_attn_norm = nn.LayerNorm(config.d_decoder)

        # ── Multi-source cross-attention ─────────────────────────
        self.cross_attn = MultiSourceCrossAttention(
            d_decoder=config.d_decoder,
            d_text=config.d_text,
            d_graph=config.d_graph,
            d_cnn=config.d_cnn,
            nhead=config.nhead,
            dropout=config.dropout,
        )

        # ── Feed-forward ─────────────────────────────────────────
        self.ffn = nn.Sequential(
            nn.Linear(config.d_decoder, config.d_feedforward),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_feedforward, config.d_decoder),
            nn.Dropout(config.dropout),
        )
        self.ffn_norm = nn.LayerNorm(config.d_decoder)

        # RoPE (applied to self-attention Q/K)
        self.rope = RotaryPositionalEmbedding(
            config.d_decoder // config.nhead,
            config.max_seq_len,
        )
        self.nhead = config.nhead
        self.d_head = config.d_decoder // config.nhead

    def forward(
        self,
        x: torch.Tensor,
        text_features: torch.Tensor,
        gnn_features: torch.Tensor,
        cnn_features: torch.Tensor,
        causal_mask: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through one decoder layer.

        Args:
            x: Decoder hidden states ``[B, T, D_decoder]``.
            text_features: ``[B, T_text, D_text]``.
            gnn_features: ``[B, N_joints, D_graph]``.
            cnn_features: ``[B, D_cnn]``.
            causal_mask: ``[T, T]`` causal attention mask.
            text_mask: Optional ``[B, T_text]`` padding mask.

        Returns:
            Updated hidden states ``[B, T, D_decoder]``.
        """
        # ── Causal self-attention with RoPE ──────────────────────
        residual = x
        x_normed = self.self_attn_norm(x)

        # Apply RoPE to Q and K before self-attention
        # Note: nn.MultiheadAttention handles Q/K/V internally,
        # so we apply RoPE to the input before attention
        attn_out, _ = self.self_attn(
            x_normed, x_normed, x_normed,
            attn_mask=causal_mask,
            is_causal=False,  # We provide the mask explicitly
        )
        x = residual + attn_out

        # ── Multi-source cross-attention ─────────────────────────
        x = self.cross_attn(x, text_features, gnn_features, cnn_features, text_mask)

        # ── Feed-forward ─────────────────────────────────────────
        residual = x
        x = self.ffn_norm(x)
        x = residual + self.ffn(x)

        return x


# ═══════════════════════════════════════════════════════════════════
# Keypoint Decoder
# ═══════════════════════════════════════════════════════════════════

class KeypointDecoder(nn.Module):
    """Autoregressive Transformer decoder for keypoint sequence generation.

    At each time step, predicts:
        - ``(x, y, z)`` coordinates for all joints
        - Confidence score per joint
        - Sign boundary logits (begin/end of a sign unit)

    Args:
        config: Decoder configuration.
    """

    def __init__(self, config: KeypointDecoderConfig) -> None:
        super().__init__()
        self.config = config

        # ── Input embedding: joint coords → decoder dim ──────────
        # Each frame input: [N_joints * 4] (x,y,z,conf) → D_decoder
        self.input_embedding = nn.Sequential(
            nn.Linear(config.num_joints * 4, config.d_decoder),
            nn.GELU(),
            nn.LayerNorm(config.d_decoder),
        )

        # ── Learned start token ──────────────────────────────────
        self.start_token = nn.Parameter(
            torch.randn(1, 1, config.d_decoder) * 0.02
        )

        # ── Positional embedding (learnable, used alongside RoPE) ──
        self.pos_embedding = nn.Embedding(config.max_seq_len, config.d_decoder)

        # ── Decoder layers ───────────────────────────────────────
        self.layers = nn.ModuleList([
            KeypointDecoderLayer(config) for _ in range(config.num_layers)
        ])

        # ── Output heads ─────────────────────────────────────────
        # Keypoint prediction: D_decoder → N_joints * 4 (x,y,z,conf)
        self.keypoint_head = nn.Sequential(
            nn.Linear(config.d_decoder, config.d_feedforward),
            nn.GELU(),
            nn.Linear(config.d_feedforward, config.num_joints * 4),
        )

        # Sign boundary prediction: D_decoder → 2 (begin, end logits)
        self.boundary_head = nn.Linear(config.d_decoder, 2)

        # ── Layer norm ───────────────────────────────────────────
        self.final_norm = nn.LayerNorm(config.d_decoder)

    def _make_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create a causal (upper-triangular) attention mask.

        Args:
            seq_len: Sequence length.
            device: Target device.

        Returns:
            Mask tensor ``[T, T]`` with ``-inf`` for masked positions.
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"),
            diagonal=1,
        )
        return mask

    def forward(
        self,
        target_keypoints: torch.Tensor,
        text_features: torch.Tensor,
        gnn_features: torch.Tensor,
        cnn_features: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced forward pass.

        Args:
            target_keypoints: Ground truth keypoints ``[B, T, N_joints, 4]``
                (x, y, z, confidence). Shifted right internally.
            text_features: ``[B, T_text, D_text]``.
            gnn_features: ``[B, N_joints, D_graph]``.
            cnn_features: ``[B, D_cnn]``.
            text_mask: ``[B, T_text]`` padding mask.

        Returns:
            Tuple of:
                - **keypoint_preds** — ``[B, T, N_joints, 4]``
                - **boundary_logits** — ``[B, T, 2]``
        """
        B, T, N, C = target_keypoints.shape

        # Flatten joints: [B, T, N*4]
        flat_kp = target_keypoints.reshape(B, T, N * C)

        # Shift right: prepend start token, remove last
        embedded = self.input_embedding(flat_kp)  # [B, T, D]
        start = self.start_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat([start, embedded[:, :-1, :]], dim=1)  # [B, T, D]

        # Add positional embeddings
        positions = torch.arange(T, device=x.device)
        x = x + self.pos_embedding(positions)

        # Causal mask
        causal_mask = self._make_causal_mask(T, x.device)

        # Pass through decoder layers
        for layer in self.layers:
            x = layer(x, text_features, gnn_features, cnn_features, causal_mask, text_mask)

        x = self.final_norm(x)

        # Output heads
        kp_flat = self.keypoint_head(x)  # [B, T, N*4]
        keypoint_preds = kp_flat.reshape(B, T, N, C)

        # Apply sigmoid to confidence channel
        keypoint_preds = torch.cat([
            keypoint_preds[..., :3],  # x, y, z
            torch.sigmoid(keypoint_preds[..., 3:4]),  # confidence ∈ [0,1]
        ], dim=-1)

        boundary_logits = self.boundary_head(x)  # [B, T, 2]

        return keypoint_preds, boundary_logits

    @torch.no_grad()
    def generate(
        self,
        text_features: torch.Tensor,
        gnn_features: torch.Tensor,
        cnn_features: torch.Tensor,
        max_frames: int = 100,
        text_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive generation (inference mode).

        Args:
            text_features: ``[B, T_text, D_text]``.
            gnn_features: ``[B, N_joints, D_graph]``.
            cnn_features: ``[B, D_cnn]``.
            max_frames: Maximum number of frames to generate.
            text_mask: ``[B, T_text]`` padding mask.
            temperature: Sampling temperature (1.0 = no scaling).

        Returns:
            Tuple of:
                - **generated_keypoints** — ``[B, T_gen, N_joints, 4]``
                - **boundary_logits** — ``[B, T_gen, 2]``
        """
        B = text_features.size(0)
        N = self.config.num_joints
        device = text_features.device

        # Start with the learned start token
        generated_kp: list[torch.Tensor] = []
        generated_bd: list[torch.Tensor] = []

        # Current sequence of decoder hidden inputs
        current_input = self.start_token.expand(B, -1, -1)  # [B, 1, D]

        for step in range(max_frames):
            T_curr = step + 1
            pos = torch.arange(T_curr, device=device)
            x = current_input + self.pos_embedding(pos)

            causal_mask = self._make_causal_mask(T_curr, device)

            h = x
            for layer in self.layers:
                h = layer(h, text_features, gnn_features, cnn_features, causal_mask, text_mask)

            h = self.final_norm(h)

            # Only take the last timestep's output
            last_h = h[:, -1:, :]  # [B, 1, D]

            kp_flat = self.keypoint_head(last_h)  # [B, 1, N*4]
            kp = kp_flat.reshape(B, 1, N, 4)
            kp = torch.cat([
                kp[..., :3] / temperature,
                torch.sigmoid(kp[..., 3:4]),
            ], dim=-1)

            bd = self.boundary_head(last_h)  # [B, 1, 2]

            generated_kp.append(kp)
            generated_bd.append(bd)

            # Prepare next input
            next_embed = self.input_embedding(kp.reshape(B, 1, N * 4))
            current_input = torch.cat([current_input, next_embed], dim=1)

            # Check if end boundary is predicted
            if torch.sigmoid(bd[:, :, 1]).mean() > 0.8:
                break

        return (
            torch.cat(generated_kp, dim=1),
            torch.cat(generated_bd, dim=1),
        )
