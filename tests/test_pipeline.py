"""
Test Suite — Sign Language Keypoint Generator
===============================================
Unit tests covering the forward pass of each model component,
loss functions, post-processing, and Pydantic schema validation.

All tests use small tensor sizes for speed and require no real data.

Run::

    pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# ── Ensure project root is on sys.path ───────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ═══════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def device() -> torch.device:
    """Return CPU device for testing."""
    return torch.device("cpu")


@pytest.fixture
def batch_size() -> int:
    return 2


@pytest.fixture
def num_joints() -> int:
    return 131


@pytest.fixture
def num_frames() -> int:
    return 12


@pytest.fixture
def text_len() -> int:
    return 16


@pytest.fixture
def d_model() -> int:
    return 768


# ═══════════════════════════════════════════════════════════════════
# Test: Skeleton Definition
# ═══════════════════════════════════════════════════════════════════

class TestSkeleton:
    """Tests for the skeleton graph definitions."""

    def test_skeleton_131(self) -> None:
        """Verify 131-joint skeleton has correct joint count and edges."""
        from utils.skeleton import get_skeleton
        skeleton = get_skeleton("mediapipe_holistic_131")
        assert skeleton.num_joints == 131
        assert len(skeleton.edges) > 0
        assert skeleton.skeleton_type == "mediapipe_holistic_131"

    def test_skeleton_73(self) -> None:
        """Verify 73-joint (lite) skeleton."""
        from utils.skeleton import get_skeleton
        skeleton = get_skeleton("mediapipe_holistic_73")
        assert skeleton.num_joints == 75  # 33 body + 21*2 hands
        assert len(skeleton.edges) > 0

    def test_edge_index(self) -> None:
        """Verify edge index is valid COO format."""
        from utils.skeleton import get_skeleton
        skeleton = get_skeleton("mediapipe_holistic_131")
        edge_index = skeleton.get_edge_index()
        assert edge_index.shape[0] == 2
        assert edge_index.max() < skeleton.num_joints

    def test_adjacency_matrix(self) -> None:
        """Verify adjacency matrix is symmetric."""
        from utils.skeleton import get_skeleton
        skeleton = get_skeleton("mediapipe_holistic_131")
        adj = skeleton.get_adjacency_matrix()
        assert adj.shape == (131, 131)
        np.testing.assert_array_equal(adj, adj.T)

    def test_bone_lengths(self) -> None:
        """Verify bone length computation produces correct shape."""
        from utils.skeleton import SkeletonDefinition, get_skeleton
        skeleton = get_skeleton("mediapipe_holistic_131")
        kp = torch.randn(2, 131, 3)
        lengths = SkeletonDefinition.get_bone_lengths(kp, skeleton.edges)
        assert lengths.shape == (2, len(skeleton.edges))

    def test_invalid_skeleton_type(self) -> None:
        """Verify ValueError on unknown skeleton type."""
        from utils.skeleton import get_skeleton
        with pytest.raises(ValueError):
            get_skeleton("unknown_type")


# ═══════════════════════════════════════════════════════════════════
# Test: Text Encoder
# ═══════════════════════════════════════════════════════════════════

class TestTextEncoder:
    """Tests for the BERT + LoRA text encoder."""

    def test_forward_shape(self, batch_size: int, text_len: int) -> None:
        """Verify output shapes from text encoder forward pass."""
        from models.text_encoder import TextEncoder, TextEncoderConfig
        config = TextEncoderConfig(backbone="bert-base-uncased", d_model=768)
        encoder = TextEncoder(config)
        encoder.eval()

        input_ids = torch.randint(0, 30522, (batch_size, text_len))
        attention_mask = torch.ones(batch_size, text_len, dtype=torch.long)

        with torch.no_grad():
            token_emb, cls_vec = encoder(input_ids, attention_mask)

        assert token_emb.shape == (batch_size, text_len, 768)
        assert cls_vec.shape == (batch_size, 768)

    def test_freeze_base(self) -> None:
        """Verify freeze_base toggles parameter gradients correctly."""
        from models.text_encoder import TextEncoder, TextEncoderConfig
        config = TextEncoderConfig()
        encoder = TextEncoder(config)

        encoder.freeze_base(True)
        # LoRA parameters should still require grad
        lora_params = [
            p for n, p in encoder.named_parameters()
            if "lora_" in n and p.requires_grad
        ]
        assert len(lora_params) > 0


# ═══════════════════════════════════════════════════════════════════
# Test: Gloss Aligner
# ═══════════════════════════════════════════════════════════════════

class TestGlossAligner:
    """Tests for the CTC gloss aligner."""

    def test_forward_shape(self, batch_size: int, text_len: int) -> None:
        """Verify gloss logit output shape."""
        from models.gloss_aligner import GlossAligner, GlossAlignerConfig
        config = GlossAlignerConfig(d_model=768, vocab_size=504)
        aligner = GlossAligner(config)
        aligner.eval()

        text_emb = torch.randn(batch_size, text_len, 768)
        with torch.no_grad():
            logits = aligner(text_emb)

        assert logits.shape == (batch_size, text_len, 504)

    def test_greedy_decode(self, batch_size: int, text_len: int) -> None:
        """Verify greedy CTC decoding produces valid sequences."""
        from models.gloss_aligner import GlossAligner, GlossAlignerConfig, GlossVocabulary
        vocab = GlossVocabulary(
            token_to_id={"<blank>": 0, "HELLO": 1, "WORLD": 2},
            id_to_token={0: "<blank>", 1: "HELLO", 2: "WORLD"},
            blank_id=0,
        )
        config = GlossAlignerConfig(d_model=768, vocab_size=3)
        aligner = GlossAligner(config, vocab=vocab)
        aligner.eval()

        logits = torch.randn(batch_size, text_len, 3)
        decoded = aligner.decode_greedy(logits)
        assert len(decoded) == batch_size
        assert all(isinstance(seq, list) for seq in decoded)

    def test_ctc_log_probs(self, batch_size: int, text_len: int) -> None:
        """Verify CTC log-probs are time-first format."""
        from models.gloss_aligner import GlossAligner, GlossAlignerConfig
        config = GlossAlignerConfig(d_model=768, vocab_size=504)
        aligner = GlossAligner(config)

        logits = torch.randn(batch_size, text_len, 504)
        log_probs = aligner.ctc_log_probs(logits)
        assert log_probs.shape == (text_len, batch_size, 504)


# ═══════════════════════════════════════════════════════════════════
# Test: Graph Pose Encoder
# ═══════════════════════════════════════════════════════════════════

class TestGraphPoseEncoder:
    """Tests for the GATv2-based graph pose encoder."""

    def test_forward_shape(
        self, batch_size: int, num_joints: int, device: torch.device,
    ) -> None:
        """Verify spatial GNN output shape."""
        from models.graph_pose_encoder import GraphPoseEncoder, GraphPoseEncoderConfig
        from utils.skeleton import get_skeleton

        config = GraphPoseEncoderConfig(d_graph=64, num_gat_layers=2, gat_heads=4)
        encoder = GraphPoseEncoder(config)
        encoder.eval()

        skeleton = get_skeleton("mediapipe_holistic_131")
        edge_index = skeleton.get_edge_index()
        joints = torch.randn(batch_size, num_joints, 3)

        with torch.no_grad():
            features = encoder(joints, edge_index)

        assert features.shape == (batch_size, num_joints, 64)

    def test_temporal_graph_conv(
        self, batch_size: int, num_joints: int, num_frames: int,
    ) -> None:
        """Verify temporal graph conv output shape."""
        from models.graph_pose_encoder import GraphPoseEncoderConfig, TemporalGraphConv
        from utils.skeleton import get_skeleton

        config = GraphPoseEncoderConfig(d_graph=64, gat_heads=4)
        tgc = TemporalGraphConv(config)
        tgc.eval()

        skeleton = get_skeleton("mediapipe_holistic_131")
        edge_index = skeleton.get_edge_index()
        x = torch.randn(batch_size, num_frames, num_joints, 64)

        with torch.no_grad():
            out = tgc(x, edge_index)

        assert out.shape == (batch_size, num_frames, num_joints, 64)


# ═══════════════════════════════════════════════════════════════════
# Test: Spatial-Temporal CNN
# ═══════════════════════════════════════════════════════════════════

class TestSpatialTemporalCNN:
    """Tests for the SlowFast 3D CNN."""

    def test_keypoint_to_heatmap(
        self, batch_size: int, num_frames: int, num_joints: int,
    ) -> None:
        """Verify heatmap conversion output shape."""
        from models.spatial_temporal_cnn import KeypointToHeatmap

        converter = KeypointToHeatmap(heatmap_size=8)
        kp = torch.randn(batch_size, num_frames, num_joints, 3) * 0.5
        heatmaps = converter(kp)
        assert heatmaps.shape == (batch_size, num_joints, num_frames, 8, 8)

    def test_cnn_forward(self, batch_size: int, num_joints: int) -> None:
        """Verify CNN produces correct output dimension."""
        from models.spatial_temporal_cnn import SpatialTemporalCNN, SpatialTemporalCNNConfig

        config = SpatialTemporalCNNConfig(
            d_cnn=128,
            slow_channels=[16, 32, 64],
            fast_channels=[4, 8, 16],
            heatmap_size=8,
        )
        cnn = SpatialTemporalCNN(config, num_joints=num_joints)
        cnn.eval()

        # Input: [B, C=num_joints, T, H, W]
        x = torch.randn(batch_size, num_joints, 16, 8, 8)
        with torch.no_grad():
            out = cnn(x)

        assert out.shape == (batch_size, 128)


# ═══════════════════════════════════════════════════════════════════
# Test: Keypoint Decoder
# ═══════════════════════════════════════════════════════════════════

class TestKeypointDecoder:
    """Tests for the autoregressive keypoint decoder."""

    def test_forward_shape(
        self, batch_size: int, num_joints: int, num_frames: int,
    ) -> None:
        """Verify decoder forward pass output shapes."""
        from models.keypoint_decoder import KeypointDecoder, KeypointDecoderConfig

        config = KeypointDecoderConfig(
            d_decoder=128, num_layers=2, nhead=4, d_feedforward=256,
            num_joints=num_joints, d_text=768, d_graph=64, d_cnn=128,
            max_seq_len=50,
        )
        decoder = KeypointDecoder(config)
        decoder.eval()

        target = torch.randn(batch_size, num_frames, num_joints, 4)
        text_feat = torch.randn(batch_size, 16, 768)
        gnn_feat = torch.randn(batch_size, num_joints, 64)
        cnn_feat = torch.randn(batch_size, 128)

        with torch.no_grad():
            kp_preds, boundary = decoder(target, text_feat, gnn_feat, cnn_feat)

        assert kp_preds.shape == (batch_size, num_frames, num_joints, 4)
        assert boundary.shape == (batch_size, num_frames, 2)
        # Confidence should be in [0, 1] (sigmoid applied)
        assert kp_preds[..., 3].min() >= 0.0
        assert kp_preds[..., 3].max() <= 1.0


# ═══════════════════════════════════════════════════════════════════
# Test: Loss Functions
# ═══════════════════════════════════════════════════════════════════

class TestLosses:
    """Tests for all loss function components."""

    def test_keypoint_regression_loss(self, batch_size: int, num_joints: int) -> None:
        """Verify keypoint loss returns a scalar."""
        from training.losses import KeypointRegressionLoss

        loss_fn = KeypointRegressionLoss()
        pred = torch.randn(batch_size, 10, num_joints, 4)
        target = torch.randn(batch_size, 10, num_joints, 4)
        loss = loss_fn(pred, target)
        assert loss.ndim == 0  # scalar

    def test_bone_length_loss(self) -> None:
        """Verify bone length loss returns a scalar."""
        from training.losses import BoneLengthConsistencyLoss
        from utils.skeleton import get_skeleton

        skeleton = get_skeleton("mediapipe_holistic_131")
        loss_fn = BoneLengthConsistencyLoss(skeleton)
        pred = torch.randn(2, 10, 131, 4)
        loss = loss_fn(pred)
        assert loss.ndim == 0

    def test_velocity_smoothness_loss(self) -> None:
        """Verify velocity loss returns a scalar."""
        from training.losses import VelocitySmoothnessLoss

        loss_fn = VelocitySmoothnessLoss()
        pred = torch.randn(2, 10, 131, 4)
        loss = loss_fn(pred)
        assert loss.ndim == 0

    def test_velocity_loss_single_frame(self) -> None:
        """Velocity loss should be zero for single-frame input."""
        from training.losses import VelocitySmoothnessLoss

        loss_fn = VelocitySmoothnessLoss()
        pred = torch.randn(2, 1, 131, 4)
        loss = loss_fn(pred)
        assert loss.item() == 0.0

    def test_confidence_bce_loss(self) -> None:
        """Verify confidence BCE loss returns a scalar."""
        from training.losses import ConfidenceBCELoss

        loss_fn = ConfidenceBCELoss()
        pred = torch.randn(2, 10, 131, 4)
        pred[..., 3] = torch.sigmoid(pred[..., 3])  # ensure [0,1]
        target_conf = torch.rand(2, 10, 131)
        loss = loss_fn(pred, target_conf)
        assert loss.ndim == 0

    def test_combined_loss(self) -> None:
        """Verify combined loss returns all expected keys."""
        from training.losses import CombinedLoss, LossConfig
        from utils.skeleton import get_skeleton

        skeleton = get_skeleton("mediapipe_holistic_131")
        loss_fn = CombinedLoss(LossConfig(), skeleton)
        pred = torch.randn(2, 10, 131, 4)
        pred[..., 3] = torch.sigmoid(pred[..., 3])
        target = torch.randn(2, 10, 131, 4)
        target[..., 3] = torch.rand(2, 10, 131)

        losses = loss_fn(pred, target)
        expected_keys = {"total", "keypoint", "bone", "velocity", "ctc", "confidence"}
        assert set(losses.keys()) == expected_keys
        assert all(v.ndim == 0 for v in losses.values())


# ═══════════════════════════════════════════════════════════════════
# Test: Post-processing
# ═══════════════════════════════════════════════════════════════════

class TestPostProcessing:
    """Tests for keypoint post-processing utilities."""

    def test_savgol_smooth(self) -> None:
        """Verify smoothing preserves shape."""
        from inference.postprocess import savgol_smooth

        kp = np.random.randn(20, 131, 3).astype(np.float32)
        smoothed = savgol_smooth(kp, window=7, polyorder=3)
        assert smoothed.shape == kp.shape

    def test_savgol_short_sequence(self) -> None:
        """Short sequences should pass through without error."""
        from inference.postprocess import savgol_smooth

        kp = np.random.randn(3, 131, 3).astype(np.float32)
        smoothed = savgol_smooth(kp, window=7, polyorder=3)
        assert smoothed.shape == kp.shape

    def test_normalize_to_hip_center(self) -> None:
        """Verify normalization centers around hip and scales to [-1,1]."""
        from inference.postprocess import normalize_to_hip_center

        kp = np.random.randn(20, 131, 3).astype(np.float32) * 100
        normed = normalize_to_hip_center(kp)
        assert normed.shape == kp.shape
        assert np.abs(normed).max() <= 1.0 + 1e-6

    def test_filter_low_confidence(self) -> None:
        """Verify low-confidence filtering changes values."""
        from inference.postprocess import filter_low_confidence

        kp = np.random.randn(20, 131, 3).astype(np.float32)
        conf = np.ones((20, 131), dtype=np.float32)
        conf[5, 10] = 0.1  # Set one joint below threshold
        filtered = filter_low_confidence(kp, conf, threshold=0.3)
        assert filtered.shape == kp.shape
        # The low-confidence joint should have been interpolated
        assert not np.array_equal(filtered[5, 10, :], kp[5, 10, :])

    def test_post_processor_pipeline(self) -> None:
        """Verify the full post-processing pipeline."""
        from inference.postprocess import KeypointPostProcessor

        pp = KeypointPostProcessor()
        kp = np.random.randn(30, 131, 3).astype(np.float32) * 50
        conf = np.random.uniform(0.0, 1.0, (30, 131)).astype(np.float32)
        result = pp(kp, conf, smooth=True)
        assert result.shape == kp.shape
        assert np.abs(result).max() <= 1.0 + 1e-6


# ═══════════════════════════════════════════════════════════════════
# Test: Pydantic Schema
# ═══════════════════════════════════════════════════════════════════

class TestPydanticSchema:
    """Tests for the Pydantic output schema validation."""

    def test_keypoint_entry(self) -> None:
        """Verify KeypointEntry validation."""
        from inference.predict import KeypointEntry

        entry = KeypointEntry(
            id=0, name="nose", x=0.5, y=0.3, z=-0.02, confidence=0.97,
        )
        assert entry.confidence == 0.97

    def test_prediction_output(self) -> None:
        """Verify full PredictionOutput schema validation."""
        from inference.predict import (
            Frame, FrameKeypoints, KeypointEntry, OutputMetadata,
            PredictionOutput,
        )

        entry = KeypointEntry(id=0, name="nose", x=0.5, y=0.3, z=0.0, confidence=0.9)
        frame = Frame(
            frame_id=0,
            timestamp_ms=0.0,
            sign_unit="HELLO",
            keypoints=FrameKeypoints(
                body=[entry], left_hand=[], right_hand=[], face=[],
            ),
        )
        output = PredictionOutput(
            text_input="Hello",
            gloss_sequence=["HELLO"],
            num_frames=1,
            fps=25,
            skeleton_type="mediapipe_holistic_131",
            frames=[frame],
            metadata=OutputMetadata(),
        )
        assert output.num_frames == 1

    def test_schema_serialization(self) -> None:
        """Verify JSON serialization round-trip."""
        from inference.predict import (
            Frame, FrameKeypoints, KeypointEntry, OutputMetadata,
            PredictionOutput,
        )

        entry = KeypointEntry(id=0, name="nose", x=0.5, y=0.3, z=0.0, confidence=0.9)
        frame = Frame(
            frame_id=0, timestamp_ms=0.0, sign_unit="HELLO",
            keypoints=FrameKeypoints(body=[entry], left_hand=[], right_hand=[], face=[]),
        )
        output = PredictionOutput(
            text_input="Hello", gloss_sequence=["HELLO"], num_frames=1,
            frames=[frame], metadata=OutputMetadata(),
        )

        json_str = output.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        assert parsed["text_input"] == "Hello"
        assert len(parsed["frames"]) == 1

    def test_dry_run_predictor(self) -> None:
        """Verify dry-run predictor produces valid output."""
        from inference.predict import DryRunPredictor

        predictor = DryRunPredictor()
        output = predictor.predict("Hello, how are you?", num_frames=24)
        assert output.num_frames == 24
        assert len(output.frames) == 24
        assert len(output.gloss_sequence) > 0


# ═══════════════════════════════════════════════════════════════════
# Test: Metrics
# ═══════════════════════════════════════════════════════════════════

class TestMetrics:
    """Tests for evaluation metrics."""

    def test_mpjpe_zero(self) -> None:
        """MPJPE should be zero for identical inputs."""
        from utils.metrics import mpjpe

        kp = torch.randn(10, 131, 3)
        assert mpjpe(kp, kp) == pytest.approx(0.0, abs=1e-6)

    def test_mpjpe_positive(self) -> None:
        """MPJPE should be positive for different inputs."""
        from utils.metrics import mpjpe

        pred = torch.randn(10, 131, 3)
        gt = torch.randn(10, 131, 3)
        assert mpjpe(pred, gt) > 0.0

    def test_pck_perfect(self) -> None:
        """PCK should be 1.0 for identical inputs."""
        from utils.metrics import pck

        kp = torch.randn(10, 131, 3)
        assert pck(kp, kp, threshold=50.0) == 1.0

    def test_pck_at_thresholds(self) -> None:
        """PCK at multiple thresholds returns correct keys."""
        from utils.metrics import pck_at_thresholds

        pred = torch.randn(10, 131, 3)
        gt = pred + 0.01
        result = pck_at_thresholds(pred, gt, thresholds=(50.0, 100.0))
        assert "PCK@50.0" in result
        assert "PCK@100.0" in result

    def test_sign_boundary_f1(self) -> None:
        """Verify boundary F1 computation."""
        from utils.metrics import sign_boundary_f1

        pred = [5, 15, 25]
        gt = [5, 16, 30]
        result = sign_boundary_f1(pred, gt, tolerance=2)
        assert "precision" in result
        assert "recall" in result
        assert "f1" in result
        assert result["precision"] > 0.0

    def test_sign_boundary_f1_empty(self) -> None:
        """F1 should be zero for empty inputs."""
        from utils.metrics import sign_boundary_f1

        result = sign_boundary_f1([], [1, 2, 3])
        assert result["f1"] == 0.0


# ═══════════════════════════════════════════════════════════════════
# Test: Scheduler
# ═══════════════════════════════════════════════════════════════════

class TestScheduler:
    """Tests for the warmup + cosine decay LR scheduler."""

    def test_warmup_phase(self) -> None:
        """LR should increase during warmup."""
        from training.scheduler import WarmupCosineScheduler

        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=100, total_steps=1000,
        )

        lrs = []
        for _ in range(100):
            lrs.append(scheduler.get_last_lr()[0])
            scheduler.step()

        # LR should be increasing during warmup
        assert lrs[-1] > lrs[0]

    def test_cosine_decay_phase(self) -> None:
        """LR should decrease after warmup."""
        from training.scheduler import WarmupCosineScheduler

        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=10, total_steps=100, min_lr=1e-6,
        )

        # Skip warmup
        for _ in range(10):
            scheduler.step()

        lr_at_warmup_end = scheduler.get_last_lr()[0]

        for _ in range(50):
            scheduler.step()

        lr_mid_decay = scheduler.get_last_lr()[0]
        assert lr_mid_decay < lr_at_warmup_end
