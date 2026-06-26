"""
Evaluation Metrics
==================
Implements standard metrics for sign language keypoint generation:

- **MPJPE** — Mean Per Joint Position Error (mm)
- **PCK**  — Percentage of Correct Keypoints at configurable thresholds
- **DTW**  — Dynamic Time Warping distance between sequences
- **Sign Boundary F1** — Precision / Recall / F1 on sign unit boundaries
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np
import torch
from dtw import dtw as dtw_compute


# ═══════════════════════════════════════════════════════════════════
# MPJPE
# ═══════════════════════════════════════════════════════════════════

def mpjpe(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
) -> float:
    """Mean Per Joint Position Error.

    Args:
        pred: Predicted keypoints of shape ``[..., N_joints, 3]``.
        gt: Ground truth keypoints of the same shape.

    Returns:
        Scalar MPJPE value (same unit as input, typically mm).
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().numpy()

    # Per-joint Euclidean distance
    errors = np.linalg.norm(pred - gt, axis=-1)  # [..., N_joints]
    return float(errors.mean())


def mpjpe_per_joint(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
) -> np.ndarray:
    """MPJPE broken down per joint.

    Args:
        pred: ``[..., N_joints, 3]``
        gt:   ``[..., N_joints, 3]``

    Returns:
        Array of shape ``[N_joints]`` with per-joint mean errors.
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().numpy()

    errors = np.linalg.norm(pred - gt, axis=-1)  # [..., N_joints]
    # Average over all dimensions except the last (joints)
    while errors.ndim > 1:
        errors = errors.mean(axis=0)
    return errors


# ═══════════════════════════════════════════════════════════════════
# PCK
# ═══════════════════════════════════════════════════════════════════

def pck(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
    threshold: float = 50.0,
) -> float:
    """Percentage of Correct Keypoints.

    A keypoint is *correct* if its Euclidean error ≤ *threshold*.

    Args:
        pred: ``[..., N_joints, 3]``
        gt:   ``[..., N_joints, 3]``
        threshold: Distance threshold (same unit as coordinates).

    Returns:
        PCK score in ``[0.0, 1.0]``.
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().numpy()

    errors = np.linalg.norm(pred - gt, axis=-1)
    correct = (errors <= threshold).astype(np.float32)
    return float(correct.mean())


def pck_at_thresholds(
    pred: Union[torch.Tensor, np.ndarray],
    gt: Union[torch.Tensor, np.ndarray],
    thresholds: Tuple[float, ...] = (50.0, 100.0),
) -> Dict[str, float]:
    """PCK evaluated at multiple thresholds.

    Args:
        pred: ``[..., N_joints, 3]``
        gt:   ``[..., N_joints, 3]``
        thresholds: Tuple of distance thresholds.

    Returns:
        Dict mapping ``"PCK@{t}"`` → score for each threshold *t*.
    """
    return {f"PCK@{t}": pck(pred, gt, threshold=t) for t in thresholds}


# ═══════════════════════════════════════════════════════════════════
# DTW
# ═══════════════════════════════════════════════════════════════════

def dtw_distance(
    pred_seq: Union[torch.Tensor, np.ndarray],
    gt_seq: Union[torch.Tensor, np.ndarray],
) -> float:
    """Dynamic Time Warping distance between two keypoint sequences.

    Sequences may have different temporal lengths.

    Args:
        pred_seq: ``[T_pred, N_joints, 3]``
        gt_seq:   ``[T_gt,   N_joints, 3]``

    Returns:
        Normalized DTW distance (scalar).
    """
    if isinstance(pred_seq, torch.Tensor):
        pred_seq = pred_seq.detach().cpu().numpy()
    if isinstance(gt_seq, torch.Tensor):
        gt_seq = gt_seq.detach().cpu().numpy()

    # Flatten spatial dims → [T, N_joints * 3]
    pred_flat = pred_seq.reshape(pred_seq.shape[0], -1)
    gt_flat = gt_seq.reshape(gt_seq.shape[0], -1)

    alignment = dtw_compute(pred_flat, gt_flat, keep_internals=False)
    return float(alignment.normalizedDistance)


# ═══════════════════════════════════════════════════════════════════
# Sign Boundary F1
# ═══════════════════════════════════════════════════════════════════

def sign_boundary_f1(
    pred_boundaries: List[int],
    gt_boundaries: List[int],
    tolerance: int = 2,
) -> Dict[str, float]:
    """Precision, Recall, and F1 for sign unit boundary detection.

    A predicted boundary is *correct* if it is within ±*tolerance*
    frames of a ground-truth boundary.

    Args:
        pred_boundaries: Sorted list of predicted boundary frame indices.
        gt_boundaries: Sorted list of ground-truth boundary frame indices.
        tolerance: Temporal tolerance in frames.

    Returns:
        Dict with keys ``"precision"``, ``"recall"``, ``"f1"``.
    """
    if not pred_boundaries or not gt_boundaries:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    gt_matched = set()
    true_positives = 0

    for p in pred_boundaries:
        for g_idx, g in enumerate(gt_boundaries):
            if g_idx not in gt_matched and abs(p - g) <= tolerance:
                true_positives += 1
                gt_matched.add(g_idx)
                break

    precision = true_positives / len(pred_boundaries) if pred_boundaries else 0.0
    recall = true_positives / len(gt_boundaries) if gt_boundaries else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {"precision": precision, "recall": recall, "f1": f1}
