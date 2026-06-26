"""
Full Pipeline — End-to-End Model Assembly
==========================================
Composes all model components into a single :class:`SignLanguageGenerator`
module that can be used for both training and inference.

Pipeline flow::

    Text → TextEncoder → GlossAligner ─────────────────────┐
                                                            │
    Reference Pose → GraphPoseEncoder → TemporalGraphConv ──┤
                                                            ├→ KeypointDecoder → Keypoints
    Keypoints → KeypointToHeatmap → SpatialTemporalCNN ─────┘
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from models.gloss_aligner import GlossAligner, GlossAlignerConfig, GlossVocabulary
from models.graph_pose_encoder import (
    GraphPoseEncoder,
    GraphPoseEncoderConfig,
    TemporalGraphConv,
)
from models.keypoint_decoder import KeypointDecoder, KeypointDecoderConfig
from models.spatial_temporal_cnn import (
    KeypointToHeatmap,
    SpatialTemporalCNN,
    SpatialTemporalCNNConfig,
)
from models.text_encoder import TextEncoder, TextEncoderConfig
from utils.skeleton import SkeletonDefinition, get_skeleton


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class PipelineConfig:
    """Top-level configuration assembled from Hydra config sections.

    Attributes:
        skeleton_type: Skeleton variant name.
        num_joints: Total number of joints.
        text_encoder: Text encoder sub-config.
        gloss_aligner: Gloss aligner sub-config.
        graph_pose_encoder: GNN sub-config.
        spatial_temporal_cnn: 3D CNN sub-config.
        keypoint_decoder: Decoder sub-config.
        gloss_vocab_path: Path to gloss vocabulary JSON.
    """
    skeleton_type: str = "mediapipe_holistic_131"
    num_joints: int = 131
    text_encoder: TextEncoderConfig = None  # type: ignore[assignment]
    gloss_aligner: GlossAlignerConfig = None  # type: ignore[assignment]
    graph_pose_encoder: GraphPoseEncoderConfig = None  # type: ignore[assignment]
    spatial_temporal_cnn: SpatialTemporalCNNConfig = None  # type: ignore[assignment]
    keypoint_decoder: KeypointDecoderConfig = None  # type: ignore[assignment]
    gloss_vocab_path: str = "data/vocab/gloss_vocab.json"

    def __post_init__(self) -> None:
        """Set defaults for any sub-configs that were not provided."""
        if self.text_encoder is None:
            self.text_encoder = TextEncoderConfig()
        if self.gloss_aligner is None:
            self.gloss_aligner = GlossAlignerConfig()
        if self.graph_pose_encoder is None:
            self.graph_pose_encoder = GraphPoseEncoderConfig()
        if self.spatial_temporal_cnn is None:
            self.spatial_temporal_cnn = SpatialTemporalCNNConfig()
        if self.keypoint_decoder is None:
            self.keypoint_decoder = KeypointDecoderConfig()

    @classmethod
    def from_hydra(cls, cfg: DictConfig) -> "PipelineConfig":
        """Build pipeline config from a Hydra :class:`DictConfig`.

        Args:
            cfg: The full Hydra config (``configs/config.yaml``).

        Returns:
            Populated :class:`PipelineConfig`.
        """
        skeleton_type = cfg.skeleton.skeleton_type
        num_joints = cfg.skeleton.total_joints

        # Determine effective dims (support lite override)
        if cfg.get("lite", {}).get("enabled", False):
            lite = cfg.lite
            d_model = lite.d_model
            d_graph = lite.d_graph
            d_cnn = lite.d_cnn
            d_decoder = lite.d_decoder
            num_decoder_layers = lite.num_decoder_layers
            num_joints = lite.total_joints
            skeleton_type = lite.skeleton_type
        else:
            m = cfg.model
            d_model = m.text_encoder.d_model
            d_graph = m.graph_pose_encoder.d_graph
            d_cnn = m.spatial_temporal_cnn.d_cnn
            d_decoder = m.keypoint_decoder.d_decoder
            num_decoder_layers = m.keypoint_decoder.num_layers

        m = cfg.model
        return cls(
            skeleton_type=skeleton_type,
            num_joints=num_joints,
            text_encoder=TextEncoderConfig(
                backbone=m.text_encoder.backbone,
                d_model=d_model,
                freeze_base=m.text_encoder.freeze_base,
                lora_r=m.text_encoder.lora_r,
                lora_alpha=m.text_encoder.lora_alpha,
                lora_dropout=m.text_encoder.lora_dropout,
                lora_target_modules=tuple(m.text_encoder.lora_target_modules),
            ),
            gloss_aligner=GlossAlignerConfig(
                d_model=d_model,
                num_layers=m.gloss_aligner.num_layers,
                nhead=m.gloss_aligner.nhead,
                d_feedforward=m.gloss_aligner.d_feedforward,
                dropout=m.gloss_aligner.dropout,
            ),
            graph_pose_encoder=GraphPoseEncoderConfig(
                d_graph=d_graph,
                num_gat_layers=m.graph_pose_encoder.num_gat_layers,
                gat_heads=m.graph_pose_encoder.gat_heads,
                gat_dropout=m.graph_pose_encoder.gat_dropout,
                edge_feature_dim=m.graph_pose_encoder.edge_feature_dim,
                temporal_window=m.graph_pose_encoder.temporal_window,
            ),
            spatial_temporal_cnn=SpatialTemporalCNNConfig(
                d_cnn=d_cnn,
                slow_channels=list(m.spatial_temporal_cnn.slow_channels),
                fast_channels=list(m.spatial_temporal_cnn.fast_channels),
                temporal_stride_slow=m.spatial_temporal_cnn.temporal_stride_slow,
                heatmap_size=m.spatial_temporal_cnn.heatmap_size,
            ),
            keypoint_decoder=KeypointDecoderConfig(
                d_decoder=d_decoder,
                num_layers=num_decoder_layers,
                nhead=m.keypoint_decoder.nhead,
                d_feedforward=m.keypoint_decoder.d_feedforward,
                dropout=m.keypoint_decoder.dropout,
                max_seq_len=m.keypoint_decoder.max_seq_len,
                num_joints=num_joints,
                d_text=d_model,
                d_graph=d_graph,
                d_cnn=d_cnn,
            ),
            gloss_vocab_path=cfg.paths.gloss_vocab,
        )


# ═══════════════════════════════════════════════════════════════════
# End-to-End Sign Language Generator
# ═══════════════════════════════════════════════════════════════════

class SignLanguageGenerator(nn.Module):
    """End-to-end model: text → sign language keypoint sequences.

    This module composes all sub-components and orchestrates the
    forward pass for training and the generation loop for inference.

    Args:
        config: Pipeline configuration.
    """

    def __init__(self, config: PipelineConfig) -> None:
        super().__init__()
        self.config = config

        # ── Skeleton definition ──────────────────────────────────
        self.skeleton: SkeletonDefinition = get_skeleton(config.skeleton_type)
        edge_index = self.skeleton.get_edge_index()
        self.register_buffer("edge_index", edge_index)

        # ── Sub-modules ──────────────────────────────────────────
        self.text_encoder = TextEncoder(config.text_encoder)

        # Load gloss vocabulary if file exists
        vocab: Optional[GlossVocabulary] = None
        vocab_path = Path(config.gloss_vocab_path)
        if vocab_path.exists():
            vocab = GlossVocabulary.from_json(str(vocab_path))
            config.gloss_aligner.vocab_size = vocab.size

        self.gloss_aligner = GlossAligner(config.gloss_aligner, vocab=vocab)

        self.graph_pose_encoder = GraphPoseEncoder(config.graph_pose_encoder)
        self.temporal_graph_conv = TemporalGraphConv(config.graph_pose_encoder)

        self.kp_to_heatmap = KeypointToHeatmap(
            heatmap_size=config.spatial_temporal_cnn.heatmap_size,
        )
        self.spatial_temporal_cnn = SpatialTemporalCNN(
            config.spatial_temporal_cnn,
            num_joints=config.num_joints,
        )

        self.keypoint_decoder = KeypointDecoder(config.keypoint_decoder)

        # ── GNN feature pooling (joints → sequence for cross-attn) ──
        self.gnn_pool = nn.Sequential(
            nn.Linear(config.graph_pose_encoder.d_graph, config.graph_pose_encoder.d_graph),
            nn.GELU(),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_keypoints: torch.Tensor,
        reference_keypoints: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Training forward pass with teacher forcing.

        Args:
            input_ids: Text token IDs ``[B, T_text]``.
            attention_mask: Text attention mask ``[B, T_text]``.
            target_keypoints: Ground truth keypoints
                ``[B, T_frames, N_joints, 4]`` (x, y, z, conf).
            reference_keypoints: Optional reference pose for GNN
                ``[B, T_ref, N_joints, 3]``. If *None*, uses first
                frame of *target_keypoints*.

        Returns:
            Dict with keys:
                - ``keypoint_preds``: ``[B, T, N_joints, 4]``
                - ``boundary_logits``: ``[B, T, 2]``
                - ``gloss_logits``: ``[B, T_text, V_gloss]``
                - ``text_features``: ``[B, T_text, D_model]``
                - ``cls_vector``: ``[B, D_model]``
        """
        # ── 1. Text encoding ────────────────────────────────────
        text_features, cls_vector = self.text_encoder(input_ids, attention_mask)

        # ── 2. Gloss alignment ──────────────────────────────────
        gloss_logits = self.gloss_aligner(text_features, attention_mask)

        # ── 3. Graph pose encoding ──────────────────────────────
        if reference_keypoints is None:
            # Use first frame of target as reference
            reference_keypoints = target_keypoints[:, :1, :, :3]

        # Spatial GNN on reference pose
        B, T_ref, N, _ = reference_keypoints.shape
        ref_flat = reference_keypoints.reshape(B * T_ref, N, 3)

        # Expand edge_index for batched processing (handled inside GraphPoseEncoder)
        gnn_features_spatial = self.graph_pose_encoder(
            reference_keypoints[:, 0, :, :],  # Single reference frame [B, N, 3]
            self.edge_index,
        )  # [B, N, D_graph]

        # Temporal GNN (if we have a sequence of reference poses)
        if T_ref > 1:
            gnn_per_frame = []
            for t in range(T_ref):
                feat = self.graph_pose_encoder(
                    reference_keypoints[:, t, :, :],
                    self.edge_index,
                )
                gnn_per_frame.append(feat)
            gnn_temporal_input = torch.stack(gnn_per_frame, dim=1)  # [B, T_ref, N, D]
            gnn_features = self.temporal_graph_conv(
                gnn_temporal_input, self.edge_index
            )
            gnn_features = gnn_features[:, -1, :, :]  # Last frame features [B, N, D]
        else:
            gnn_features = gnn_features_spatial

        gnn_features = self.gnn_pool(gnn_features)  # [B, N, D_graph]

        # ── 4. Spatial-Temporal CNN ──────────────────────────────
        # Convert target keypoints to heatmaps for CNN
        heatmaps = self.kp_to_heatmap(target_keypoints[..., :3])  # [B, N, T, H, W]
        cnn_features = self.spatial_temporal_cnn(heatmaps)  # [B, D_cnn]

        # ── 5. Keypoint decoding (teacher-forced) ────────────────
        keypoint_preds, boundary_logits = self.keypoint_decoder(
            target_keypoints,
            text_features,
            gnn_features,
            cnn_features,
            text_mask=attention_mask,
        )

        return {
            "keypoint_preds": keypoint_preds,
            "boundary_logits": boundary_logits,
            "gloss_logits": gloss_logits,
            "text_features": text_features,
            "cls_vector": cls_vector,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        max_frames: int = 100,
        reference_keypoints: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
    ) -> Dict[str, Any]:
        """Inference: generate keypoint sequence from text.

        Args:
            input_ids: Text token IDs ``[B, T_text]``.
            attention_mask: Attention mask ``[B, T_text]``.
            max_frames: Maximum frames to generate.
            reference_keypoints: Optional reference pose ``[B, 1, N, 3]``.
            temperature: Sampling temperature.

        Returns:
            Dict with keys:
                - ``keypoint_preds``: ``[B, T_gen, N_joints, 4]``
                - ``boundary_logits``: ``[B, T_gen, 2]``
                - ``gloss_sequence``: ``List[List[str]]``
        """
        self.eval()

        # ── 1. Text encoding ────────────────────────────────────
        text_features, cls_vector = self.text_encoder(input_ids, attention_mask)

        # ── 2. Gloss prediction ─────────────────────────────────
        gloss_logits = self.gloss_aligner(text_features, attention_mask)
        gloss_sequence = self.gloss_aligner.decode_to_glosses(gloss_logits)

        # ── 3. GNN features ─────────────────────────────────────
        if reference_keypoints is None:
            # Generate a neutral reference pose (zeros)
            B = input_ids.size(0)
            N = self.config.num_joints
            reference_keypoints = torch.zeros(
                B, 1, N, 3, device=input_ids.device
            )

        gnn_features = self.graph_pose_encoder(
            reference_keypoints[:, 0, :, :],
            self.edge_index,
        )
        gnn_features = self.gnn_pool(gnn_features)

        # ── 4. CNN features (from reference) ─────────────────────
        heatmaps = self.kp_to_heatmap(reference_keypoints[..., :3])
        cnn_features = self.spatial_temporal_cnn(heatmaps)

        # ── 5. Autoregressive generation ─────────────────────────
        keypoint_preds, boundary_logits = self.keypoint_decoder.generate(
            text_features=text_features,
            gnn_features=gnn_features,
            cnn_features=cnn_features,
            max_frames=max_frames,
            text_mask=attention_mask,
            temperature=temperature,
        )

        return {
            "keypoint_preds": keypoint_preds,
            "boundary_logits": boundary_logits,
            "gloss_sequence": gloss_sequence,
        }

    def get_tokenizer(self):
        """Return the text tokenizer from the underlying text encoder.

        Returns:
            HuggingFace ``AutoTokenizer`` instance.
        """
        return self.text_encoder.get_tokenizer()
