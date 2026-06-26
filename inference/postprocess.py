"""
Post-processing Utilities
==========================
Applied to generated keypoint sequences before saving to JSON.

Steps:
    1. **Savitzky-Golay smoothing** — removes high-frequency jitter
    2. **Hip-center normalization** — translates to origin, scales to [-1, 1]
    3. **Low-confidence filtering** — zeros or interpolates unreliable joints
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import savgol_filter


# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class PostProcessConfig:
    """Configuration for :class:`KeypointPostProcessor`.

    Attributes:
        smooth_window: Savitzky-Golay filter window length (must be odd).
        smooth_polyorder: Polynomial order for the filter.
        confidence_threshold: Minimum confidence to keep a joint.
        normalize: Whether to normalize to hip center.
        left_hip_idx: Joint index of the left hip.
        right_hip_idx: Joint index of the right hip.
    """
    smooth_window: int = 7
    smooth_polyorder: int = 3
    confidence_threshold: float = 0.3
    normalize: bool = True
    left_hip_idx: int = 23
    right_hip_idx: int = 24


# ═══════════════════════════════════════════════════════════════════
# Individual Functions
# ═══════════════════════════════════════════════════════════════════

def savgol_smooth(
    keypoints: np.ndarray,
    window: int = 7,
    polyorder: int = 3,
) -> np.ndarray:
    """Apply Savitzky-Golay temporal smoothing to all joint trajectories.

    The filter is applied independently to each joint's (x, y, z)
    trajectory along the time axis.

    Args:
        keypoints: Keypoint array ``[T, N_joints, 3]``.
        window: Filter window length (must be odd and > polyorder).
        polyorder: Polynomial order for the filter.

    Returns:
        Smoothed keypoints ``[T, N_joints, 3]`` of the same shape.
    """
    T, N, C = keypoints.shape

    # Window must be odd and at least polyorder + 1
    window = min(window, T)
    if window % 2 == 0:
        window -= 1
    if window < polyorder + 1:
        return keypoints  # Too few frames to smooth

    smoothed = np.copy(keypoints)
    for joint in range(N):
        for coord in range(C):
            trajectory = keypoints[:, joint, coord]
            smoothed[:, joint, coord] = savgol_filter(
                trajectory, window_length=window, polyorder=polyorder,
            )

    return smoothed


def normalize_to_hip_center(
    keypoints: np.ndarray,
    left_hip_idx: int = 23,
    right_hip_idx: int = 24,
) -> np.ndarray:
    """Normalize keypoints relative to the hip center.

    1. Translates all joints so the hip midpoint is at the origin.
    2. Scales coordinates to fit within ``[-1, 1]``.

    Args:
        keypoints: ``[T, N_joints, 3]``.
        left_hip_idx: Index of the left hip joint.
        right_hip_idx: Index of the right hip joint.

    Returns:
        Normalized keypoints ``[T, N_joints, 3]``.
    """
    # Compute hip center per frame: [T, 3]
    hip_center = (
        keypoints[:, left_hip_idx, :] + keypoints[:, right_hip_idx, :]
    ) / 2.0

    # Translate to origin
    centered = keypoints - hip_center[:, np.newaxis, :]

    # Scale to [-1, 1]
    max_abs = np.abs(centered).max()
    if max_abs > 1e-8:
        centered = centered / max_abs

    return centered


def filter_low_confidence(
    keypoints: np.ndarray,
    confidences: np.ndarray,
    threshold: float = 0.3,
) -> np.ndarray:
    """Zero out joints with confidence below threshold.

    For joints below the threshold, their coordinates are linearly
    interpolated from neighboring frames when possible; otherwise
    they are set to zero.

    Args:
        keypoints: ``[T, N_joints, 3]``.
        confidences: ``[T, N_joints]`` confidence scores in ``[0, 1]``.
        threshold: Minimum confidence to keep.

    Returns:
        Filtered keypoints ``[T, N_joints, 3]``.
    """
    T, N, C = keypoints.shape
    result = np.copy(keypoints)
    low_mask = confidences < threshold  # [T, N]

    for joint in range(N):
        for t in range(T):
            if low_mask[t, joint]:
                # Try linear interpolation from nearest valid frames
                prev_t = None
                next_t = None
                for pt in range(t - 1, -1, -1):
                    if not low_mask[pt, joint]:
                        prev_t = pt
                        break
                for nt in range(t + 1, T):
                    if not low_mask[nt, joint]:
                        next_t = nt
                        break

                if prev_t is not None and next_t is not None:
                    # Linear interpolation
                    alpha = (t - prev_t) / (next_t - prev_t)
                    result[t, joint, :] = (
                        (1 - alpha) * keypoints[prev_t, joint, :]
                        + alpha * keypoints[next_t, joint, :]
                    )
                elif prev_t is not None:
                    result[t, joint, :] = keypoints[prev_t, joint, :]
                elif next_t is not None:
                    result[t, joint, :] = keypoints[next_t, joint, :]
                else:
                    result[t, joint, :] = 0.0

    return result


# ═══════════════════════════════════════════════════════════════════
# Composed Post-Processor
# ═══════════════════════════════════════════════════════════════════

class KeypointPostProcessor:
    """Composes all post-processing steps into a single callable.

    Steps are applied in order:
        1. Savitzky-Golay smoothing
        2. Low-confidence filtering
        3. Hip-center normalization

    Args:
        config: Post-processing configuration.
    """

    def __init__(self, config: Optional[PostProcessConfig] = None) -> None:
        self.config = config or PostProcessConfig()

    def __call__(
        self,
        keypoints: np.ndarray,
        confidences: Optional[np.ndarray] = None,
        smooth: bool = True,
    ) -> np.ndarray:
        """Apply all post-processing steps.

        Args:
            keypoints: Raw keypoints ``[T, N_joints, 3]``.
            confidences: Optional confidence scores ``[T, N_joints]``.
            smooth: Whether to apply temporal smoothing.

        Returns:
            Processed keypoints ``[T, N_joints, 3]``.
        """
        result = keypoints.copy()

        # 1. Smoothing
        if smooth and result.shape[0] > self.config.smooth_polyorder + 1:
            result = savgol_smooth(
                result,
                window=self.config.smooth_window,
                polyorder=self.config.smooth_polyorder,
            )

        # 2. Low-confidence filtering
        if confidences is not None:
            result = filter_low_confidence(
                result, confidences,
                threshold=self.config.confidence_threshold,
            )

        # 3. Hip-center normalization
        if self.config.normalize:
            result = normalize_to_hip_center(
                result,
                left_hip_idx=self.config.left_hip_idx,
                right_hip_idx=self.config.right_hip_idx,
            )

        return result
