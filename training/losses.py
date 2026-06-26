"""
Loss Functions
===============
Combined loss for sign language keypoint generation training.

Components:
    1. **KeypointRegressionLoss** — Smooth L1 (Huber) on (x, y, z)
    2. **BoneLengthConsistencyLoss** — Penalizes deviation from canonical skeleton
    3. **VelocitySmoothnessLoss** — L2 on first-order temporal differences
    4. **CTCGlossLoss** — CTC loss for text-to-gloss alignment
    5. **ConfidenceBCELoss** — BCE on per-joint visibility confidence
    6. **CombinedLoss** — Weighted sum of all losses
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.skeleton import SkeletonDefinition


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class LossConfig:
    """Weights for the combined loss function.

    Attributes:
        lambda_keypoint: Weight for keypoint regression loss.
        lambda_bone: Weight for bone length consistency loss.
        lambda_velocity: Weight for velocity smoothness loss.
        lambda_ctc: Weight for CTC gloss alignment loss.
        lambda_confidence: Weight for confidence BCE loss.
    """
    lambda_keypoint: float = 1.0
    lambda_bone: float = 0.5
    lambda_velocity: float = 0.3
    lambda_ctc: float = 1.0
    lambda_confidence: float = 0.2


# ═══════════════════════════════════════════════════════════════════
# Individual Loss Components
# ═══════════════════════════════════════════════════════════════════

class KeypointRegressionLoss(nn.Module):
    """Smooth L1 (Huber) loss on predicted keypoint coordinates.

    Operates on the ``(x, y, z)`` channels only, ignoring confidence.

    Args:
        beta: Smooth L1 transition point (default 1.0).
    """

    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = beta

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute keypoint regression loss.

        Args:
            pred: Predicted keypoints ``[B, T, N_joints, 4]``.
            target: Ground truth keypoints ``[B, T, N_joints, 4]``.
            mask: Optional binary mask ``[B, T]`` for valid frames.

        Returns:
            Scalar loss value.
        """
        # Only use xyz channels
        pred_xyz = pred[..., :3]
        target_xyz = target[..., :3]

        loss = F.smooth_l1_loss(pred_xyz, target_xyz, beta=self.beta, reduction="none")

        if mask is not None:
            # Expand mask to match: [B, T] → [B, T, 1, 1]
            mask = mask.unsqueeze(-1).unsqueeze(-1)
            loss = loss * mask
            return loss.sum() / mask.sum().clamp(min=1) / pred_xyz.shape[-2]

        return loss.mean()


class BoneLengthConsistencyLoss(nn.Module):
    """Penalizes predicted bone lengths that deviate from canonical proportions.

    Computes bone lengths from predicted keypoints using the skeleton
    edge list, and compares them to reference (canonical) bone lengths.

    Args:
        skeleton: Skeleton definition with edges.
    """

    def __init__(self, skeleton: SkeletonDefinition) -> None:
        super().__init__()
        self.edges = skeleton.edges
        self.src_indices = [e[0] for e in self.edges]
        self.dst_indices = [e[1] for e in self.edges]

    def forward(
        self,
        pred: torch.Tensor,
        canonical_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute bone length consistency loss.

        Args:
            pred: Predicted keypoints ``[B, T, N_joints, 4]``.
            canonical_lengths: Reference bone lengths ``[num_edges]``.
                If *None*, enforces temporal consistency instead (bone
                lengths should remain constant across frames).

        Returns:
            Scalar loss value.
        """
        pred_xyz = pred[..., :3]  # [B, T, N, 3]

        # Compute predicted bone lengths: [B, T, num_edges]
        src_pts = pred_xyz[:, :, self.src_indices, :]
        dst_pts = pred_xyz[:, :, self.dst_indices, :]
        pred_lengths = torch.norm(src_pts - dst_pts, dim=-1)

        if canonical_lengths is not None:
            # Compare to canonical lengths
            canonical = canonical_lengths.to(pred_lengths.device)
            loss = F.mse_loss(pred_lengths, canonical.unsqueeze(0).unsqueeze(0).expand_as(pred_lengths))
        else:
            # Temporal consistency: bone lengths should be constant across frames
            if pred_lengths.size(1) > 1:
                mean_lengths = pred_lengths.mean(dim=1, keepdim=True)
                loss = F.mse_loss(pred_lengths, mean_lengths.expand_as(pred_lengths))
            else:
                loss = torch.tensor(0.0, device=pred.device, requires_grad=True)

        return loss


class VelocitySmoothnessLoss(nn.Module):
    """L2 norm on first-order temporal differences to prevent jitter.

    Penalizes large frame-to-frame changes in joint positions,
    encouraging smooth motion trajectories.
    """

    def forward(
        self,
        pred: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute velocity smoothness loss.

        Args:
            pred: Predicted keypoints ``[B, T, N_joints, 4]``.
            mask: Optional binary mask ``[B, T]`` for valid frames.

        Returns:
            Scalar loss value.
        """
        pred_xyz = pred[..., :3]  # [B, T, N, 3]

        if pred_xyz.size(1) < 2:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        # First-order temporal differences: [B, T-1, N, 3]
        velocity = pred_xyz[:, 1:, :, :] - pred_xyz[:, :-1, :, :]
        loss = (velocity ** 2).sum(dim=-1)  # [B, T-1, N]

        if mask is not None:
            # Use the shorter mask for velocity (T-1 frames)
            vel_mask = mask[:, 1:].unsqueeze(-1)  # [B, T-1, 1]
            loss = loss * vel_mask
            return loss.sum() / vel_mask.sum().clamp(min=1) / pred_xyz.shape[-2]

        return loss.mean()


class CTCGlossLoss(nn.Module):
    """CTC loss wrapper for text-to-gloss alignment.

    Wraps :class:`torch.nn.CTCLoss` with proper input formatting.

    Args:
        blank_id: CTC blank token ID (default 0).
    """

    def __init__(self, blank_id: int = 0) -> None:
        super().__init__()
        self.ctc_loss = nn.CTCLoss(blank=blank_id, zero_infinity=True)

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.

        Args:
            log_probs: Log probabilities ``[T, B, V_gloss]`` (time-first).
            targets: Target gloss IDs ``[B, S]`` (concatenated or padded).
            input_lengths: ``[B]`` — length of each input sequence.
            target_lengths: ``[B]`` — length of each target sequence.

        Returns:
            Scalar CTC loss value.
        """
        return self.ctc_loss(log_probs, targets, input_lengths, target_lengths)


class ConfidenceBCELoss(nn.Module):
    """Binary cross-entropy on per-joint confidence predictions.

    Compares predicted confidence scores against ground-truth joint
    visibility labels.
    """

    def forward(
        self,
        pred: torch.Tensor,
        target_confidence: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute confidence BCE loss.

        Args:
            pred: Predicted keypoints ``[B, T, N_joints, 4]`` — uses
                the 4th channel (confidence, already sigmoid'd).
            target_confidence: Ground truth visibility ``[B, T, N_joints]``
                with values in ``[0, 1]``.
            mask: Optional binary mask ``[B, T]``.

        Returns:
            Scalar loss value.
        """
        pred_conf = pred[..., 3]  # [B, T, N] — already in [0,1]

        loss = F.binary_cross_entropy(
            pred_conf, target_confidence, reduction="none",
        )

        if mask is not None:
            mask = mask.unsqueeze(-1)  # [B, T, 1]
            loss = loss * mask
            return loss.sum() / mask.sum().clamp(min=1) / pred_conf.shape[-1]

        return loss.mean()


# ═══════════════════════════════════════════════════════════════════
# Combined Loss
# ═══════════════════════════════════════════════════════════════════

class CombinedLoss(nn.Module):
    """Weighted combination of all loss components.

    Total loss::

        L = λ1·L_keypoint + λ2·L_bone + λ3·L_velocity + λ4·L_ctc + λ5·L_conf

    Args:
        config: Loss weight configuration.
        skeleton: Skeleton definition for bone length loss.
    """

    def __init__(
        self,
        config: LossConfig,
        skeleton: SkeletonDefinition,
    ) -> None:
        super().__init__()
        self.config = config

        self.keypoint_loss = KeypointRegressionLoss()
        self.bone_loss = BoneLengthConsistencyLoss(skeleton)
        self.velocity_loss = VelocitySmoothnessLoss()
        self.ctc_loss = CTCGlossLoss()
        self.confidence_loss = ConfidenceBCELoss()

    def forward(
        self,
        pred_keypoints: torch.Tensor,
        target_keypoints: torch.Tensor,
        gloss_log_probs: Optional[torch.Tensor] = None,
        gloss_targets: Optional[torch.Tensor] = None,
        gloss_input_lengths: Optional[torch.Tensor] = None,
        gloss_target_lengths: Optional[torch.Tensor] = None,
        canonical_bone_lengths: Optional[torch.Tensor] = None,
        frame_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute all losses and return individual + total.

        Args:
            pred_keypoints: ``[B, T, N_joints, 4]``.
            target_keypoints: ``[B, T, N_joints, 4]``.
            gloss_log_probs: ``[T_text, B, V]`` for CTC (optional).
            gloss_targets: ``[B, S]`` target gloss IDs (optional).
            gloss_input_lengths: ``[B]`` (optional).
            gloss_target_lengths: ``[B]`` (optional).
            canonical_bone_lengths: ``[num_edges]`` (optional).
            frame_mask: ``[B, T]`` valid frame mask (optional).

        Returns:
            Dict with keys: ``total``, ``keypoint``, ``bone``,
            ``velocity``, ``ctc``, ``confidence``.
        """
        losses: Dict[str, torch.Tensor] = {}

        # Keypoint regression
        l_kp = self.keypoint_loss(pred_keypoints, target_keypoints, frame_mask)
        losses["keypoint"] = l_kp

        # Bone length consistency
        l_bone = self.bone_loss(pred_keypoints, canonical_bone_lengths)
        losses["bone"] = l_bone

        # Velocity smoothness
        l_vel = self.velocity_loss(pred_keypoints, frame_mask)
        losses["velocity"] = l_vel

        # CTC gloss loss (optional — may not have gloss labels)
        if (
            gloss_log_probs is not None
            and gloss_targets is not None
            and gloss_input_lengths is not None
            and gloss_target_lengths is not None
        ):
            l_ctc = self.ctc_loss(
                gloss_log_probs, gloss_targets,
                gloss_input_lengths, gloss_target_lengths,
            )
        else:
            l_ctc = torch.tensor(0.0, device=pred_keypoints.device)
        losses["ctc"] = l_ctc

        # Confidence BCE
        target_conf = target_keypoints[..., 3]
        l_conf = self.confidence_loss(pred_keypoints, target_conf, frame_mask)
        losses["confidence"] = l_conf

        # Weighted total
        total = (
            self.config.lambda_keypoint * l_kp
            + self.config.lambda_bone * l_bone
            + self.config.lambda_velocity * l_vel
            + self.config.lambda_ctc * l_ctc
            + self.config.lambda_confidence * l_conf
        )
        losses["total"] = total

        return losses
