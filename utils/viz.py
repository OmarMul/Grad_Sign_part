"""
Keypoint Visualization Utilities
=================================
Provides 2D / 3D plotting and animation of skeleton keypoint sequences.

All functions are colour-coded by joint group:
- Body → blue
- Left hand → green
- Right hand → red
- Face → gold
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – needed for 3D projection

from utils.skeleton import JointGroup, SkeletonDefinition

# ═══════════════════════════════════════════════════════════════════
# Colour palette
# ═══════════════════════════════════════════════════════════════════

GROUP_COLORS: Dict[JointGroup, str] = {
    JointGroup.BODY: "#4A90D9",       # blue
    JointGroup.LEFT_HAND: "#27AE60",  # green
    JointGroup.RIGHT_HAND: "#E74C3C", # red
    JointGroup.FACE: "#F1C40F",       # gold
}

EDGE_COLOR: str = "#7F8C8D"
EDGE_ALPHA: float = 0.5


# ═══════════════════════════════════════════════════════════════════
# 2-D projection
# ═══════════════════════════════════════════════════════════════════

def plot_skeleton_2d(
    keypoints: np.ndarray,
    skeleton: SkeletonDefinition,
    ax: Optional[Axes] = None,
    title: str = "",
    point_size: float = 18.0,
    show: bool = True,
) -> Axes:
    """Draw a single-frame skeleton as a 2-D scatter + bone overlay.

    Args:
        keypoints: Array of shape ``[N_joints, 2+]`` — at least (x, y).
        skeleton: :class:`SkeletonDefinition` for joint/edge metadata.
        ax: Existing matplotlib ``Axes``; created if *None*.
        title: Optional plot title.
        point_size: Marker size for joints.
        show: If *True*, call ``plt.show()`` before returning.

    Returns:
        The matplotlib ``Axes`` used for drawing.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    # ── Draw edges (bones) ───────────────────────────────────────
    for src, dst in skeleton.edges:
        if src < len(keypoints) and dst < len(keypoints):
            xs = [keypoints[src, 0], keypoints[dst, 0]]
            ys = [keypoints[src, 1], keypoints[dst, 1]]
            ax.plot(xs, ys, color=EDGE_COLOR, alpha=EDGE_ALPHA, linewidth=1.2)

    # ── Draw joints ──────────────────────────────────────────────
    groups = skeleton.joint_groups
    for group, indices in groups.items():
        color = GROUP_COLORS.get(group, "#999999")
        valid = [i for i in indices if i < len(keypoints)]
        if valid:
            ax.scatter(
                keypoints[valid, 0],
                keypoints[valid, 1],
                c=color,
                s=point_size,
                zorder=5,
                label=group.value,
            )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, markerscale=0.7)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# ═══════════════════════════════════════════════════════════════════
# 3-D visualisation
# ═══════════════════════════════════════════════════════════════════

def plot_skeleton_3d(
    keypoints: np.ndarray,
    skeleton: SkeletonDefinition,
    ax: Optional[Axes] = None,
    title: str = "",
    point_size: float = 18.0,
    elev: float = 15.0,
    azim: float = -70.0,
    show: bool = True,
) -> Axes:
    """Draw a single-frame skeleton in 3-D.

    Args:
        keypoints: Array of shape ``[N_joints, 3]`` — (x, y, z).
        skeleton: Skeleton definition with edges.
        ax: Existing 3-D ``Axes``; created if *None*.
        title: Optional plot title.
        point_size: Marker size.
        elev: Camera elevation angle.
        azim: Camera azimuth angle.
        show: If *True*, call ``plt.show()``.

    Returns:
        The 3-D ``Axes``.
    """
    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection="3d")

    # ── Edges ────────────────────────────────────────────────────
    for src, dst in skeleton.edges:
        if src < len(keypoints) and dst < len(keypoints):
            xs = [keypoints[src, 0], keypoints[dst, 0]]
            ys = [keypoints[src, 1], keypoints[dst, 1]]
            zs = [keypoints[src, 2], keypoints[dst, 2]]
            ax.plot(xs, ys, zs, color=EDGE_COLOR, alpha=EDGE_ALPHA, linewidth=1.0)

    # ── Joints ───────────────────────────────────────────────────
    groups = skeleton.joint_groups
    for group, indices in groups.items():
        color = GROUP_COLORS.get(group, "#999999")
        valid = [i for i in indices if i < len(keypoints)]
        if valid:
            ax.scatter(
                keypoints[valid, 0],
                keypoints[valid, 1],
                keypoints[valid, 2],
                c=color,
                s=point_size,
                depthshade=True,
                label=group.value,
            )

    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=7, markerscale=0.7)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# ═══════════════════════════════════════════════════════════════════
# Sequence animation
# ═══════════════════════════════════════════════════════════════════

def animate_sequence(
    frames: np.ndarray,
    skeleton: SkeletonDefinition,
    save_path: Optional[Union[str, Path]] = None,
    fps: int = 25,
    title: str = "Sign Language Animation",
    figsize: Tuple[int, int] = (8, 8),
) -> animation.FuncAnimation:
    """Animate a sequence of 3-D skeleton frames.

    Args:
        frames: Array of shape ``[T, N_joints, 3]``.
        skeleton: Skeleton definition.
        save_path: File path to save animation (GIF or MP4).
            If *None*, the animation object is returned without saving.
        fps: Frames per second for the saved file.
        title: Plot title.
        figsize: Figure size.

    Returns:
        The :class:`matplotlib.animation.FuncAnimation` object.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    # Compute global axis limits across all frames
    all_pts = frames.reshape(-1, 3)
    margin = 0.1
    x_min, x_max = all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin
    y_min, y_max = all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin
    z_min, z_max = all_pts[:, 2].min() - margin, all_pts[:, 2].max() + margin

    def _update(frame_idx: int) -> List:
        ax.cla()
        kp = frames[frame_idx]
        plot_skeleton_3d(kp, skeleton, ax=ax, title=f"{title} — frame {frame_idx}", show=False)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        return []

    anim = animation.FuncAnimation(
        fig,
        _update,
        frames=len(frames),
        interval=1000 // fps,
        blit=False,
    )

    if save_path is not None:
        save_path = Path(save_path)
        if save_path.suffix == ".gif":
            anim.save(str(save_path), writer="pillow", fps=fps)
        else:
            anim.save(str(save_path), writer="ffmpeg", fps=fps)

    return anim
