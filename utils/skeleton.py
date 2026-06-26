"""
Skeleton Graph Definition
=========================
Defines the human body as a graph with nodes (joints) and edges (bones)
for the MediaPipe Holistic skeleton. Supports three configurations:

- ``mediapipe_holistic_131``: 33 body + 21×2 hands + 56 face (default)
- ``mediapipe_holistic_73``:  33 body + 21×2 hands (no face — lite mode)
- ``mediapipe_full_543``:     33 body + 21×2 hands + 468 face (full)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


# ═══════════════════════════════════════════════════════════════════
# Data structures
# ═══════════════════════════════════════════════════════════════════

class JointGroup(str, Enum):
    """Semantic group a joint belongs to."""
    BODY = "body"
    LEFT_HAND = "left_hand"
    RIGHT_HAND = "right_hand"
    FACE = "face"


@dataclass(frozen=True)
class JointInfo:
    """Metadata for a single skeleton joint.

    Attributes:
        id: Unique integer index in the flattened joint array.
        name: Human-readable joint name.
        group: Semantic group (body / hand / face).
        mediapipe_id: Corresponding MediaPipe landmark index (if any).
    """
    id: int
    name: str
    group: JointGroup
    mediapipe_id: Optional[int] = None


@dataclass
class SkeletonDefinition:
    """Complete skeleton graph definition.

    Attributes:
        skeleton_type: Configuration identifier string.
        joints: Ordered list of joint metadata.
        edges: List of (src, dst) index pairs defining bones.
    """
    skeleton_type: str
    joints: List[JointInfo] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)

    # ── Derived properties ───────────────────────────────────────

    @property
    def num_joints(self) -> int:
        """Total number of joints in the skeleton."""
        return len(self.joints)

    @property
    def joint_names(self) -> List[str]:
        """Ordered list of joint name strings."""
        return [j.name for j in self.joints]

    @property
    def joint_groups(self) -> Dict[JointGroup, List[int]]:
        """Map from group enum → list of joint indices."""
        groups: Dict[JointGroup, List[int]] = {}
        for j in self.joints:
            groups.setdefault(j.group, []).append(j.id)
        return groups

    # ── Adjacency helpers ────────────────────────────────────────

    def get_edge_index(self) -> torch.Tensor:
        """Return edge index in COO format for PyTorch Geometric.

        Returns:
            ``torch.LongTensor`` of shape ``[2, E]`` where *E* is the
            number of undirected edges (each bone counted twice).
        """
        src, dst = [], []
        for s, d in self.edges:
            src.extend([s, d])
            dst.extend([d, s])
        return torch.tensor([src, dst], dtype=torch.long)

    def get_adjacency_matrix(self) -> np.ndarray:
        """Return a dense binary adjacency matrix ``[N, N]``."""
        n = self.num_joints
        adj = np.zeros((n, n), dtype=np.float32)
        for s, d in self.edges:
            adj[s, d] = 1.0
            adj[d, s] = 1.0
        return adj

    @staticmethod
    def get_bone_lengths(
        keypoints: torch.Tensor,
        edges: List[Tuple[int, int]],
    ) -> torch.Tensor:
        """Compute Euclidean bone lengths from keypoint coordinates.

        Args:
            keypoints: Tensor of shape ``[..., N_joints, 3]``.
            edges: List of ``(src, dst)`` index pairs.

        Returns:
            Tensor of shape ``[..., len(edges)]`` with bone lengths.
        """
        src_idx = [e[0] for e in edges]
        dst_idx = [e[1] for e in edges]
        src_pts = keypoints[..., src_idx, :]
        dst_pts = keypoints[..., dst_idx, :]
        return torch.norm(src_pts - dst_pts, dim=-1)


# ═══════════════════════════════════════════════════════════════════
# Joint definitions — Body (33 MediaPipe Pose landmarks)
# ═══════════════════════════════════════════════════════════════════

_BODY_JOINT_NAMES: List[str] = [
    "nose",                       # 0
    "left_eye_inner",             # 1
    "left_eye",                   # 2
    "left_eye_outer",             # 3
    "right_eye_inner",            # 4
    "right_eye",                  # 5
    "right_eye_outer",            # 6
    "left_ear",                   # 7
    "right_ear",                  # 8
    "mouth_left",                 # 9
    "mouth_right",                # 10
    "left_shoulder",              # 11
    "right_shoulder",             # 12
    "left_elbow",                 # 13
    "right_elbow",                # 14
    "left_wrist",                 # 15
    "right_wrist",                # 16
    "left_pinky",                 # 17
    "right_pinky",                # 18
    "left_index",                 # 19
    "right_index",                # 20
    "left_thumb",                 # 21
    "right_thumb",                # 22
    "left_hip",                   # 23
    "right_hip",                  # 24
    "left_knee",                  # 25
    "right_knee",                 # 26
    "left_ankle",                 # 27
    "right_ankle",                # 28
    "left_heel",                  # 29
    "right_heel",                 # 30
    "left_foot_index",            # 31
    "right_foot_index",           # 32
]

BODY_EDGES: List[Tuple[int, int]] = [
    # Head
    (0, 1), (1, 2), (2, 3), (3, 7),       # left eye → left ear
    (0, 4), (4, 5), (5, 6), (6, 8),       # right eye → right ear
    (9, 10),                                # mouth
    # Torso
    (11, 12),                               # shoulder span
    (11, 23), (12, 24), (23, 24),          # torso frame
    # Left arm
    (11, 13), (13, 15),                     # shoulder → elbow → wrist
    (15, 17), (15, 19), (15, 21),          # wrist → fingertips
    # Right arm
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


# ═══════════════════════════════════════════════════════════════════
# Joint definitions — Hand (21 MediaPipe Hand landmarks, per hand)
# ═══════════════════════════════════════════════════════════════════

_HAND_JOINT_NAMES: List[str] = [
    "wrist",             # 0
    "thumb_cmc",         # 1
    "thumb_mcp",         # 2
    "thumb_ip",          # 3
    "thumb_tip",         # 4
    "index_mcp",         # 5
    "index_pip",         # 6
    "index_dip",         # 7
    "index_tip",         # 8
    "middle_mcp",        # 9
    "middle_pip",        # 10
    "middle_dip",        # 11
    "middle_tip",        # 12
    "ring_mcp",          # 13
    "ring_pip",          # 14
    "ring_dip",          # 15
    "ring_tip",          # 16
    "pinky_mcp",         # 17
    "pinky_pip",         # 18
    "pinky_dip",         # 19
    "pinky_tip",         # 20
]

_HAND_EDGES_LOCAL: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm
    (5, 9), (9, 13), (13, 17),
]


# ═══════════════════════════════════════════════════════════════════
# Joint definitions — Face (56 key landmarks from MediaPipe FaceMesh)
# ═══════════════════════════════════════════════════════════════════

# Selected subset of the 468 face mesh landmarks covering key features.
# Organized by facial region for clarity.

_FACE_KEY_LANDMARK_IDS: List[Tuple[str, int]] = [
    # Eyebrow left (5)
    ("left_eyebrow_1", 70),
    ("left_eyebrow_2", 63),
    ("left_eyebrow_3", 105),
    ("left_eyebrow_4", 66),
    ("left_eyebrow_5", 107),
    # Eyebrow right (5)
    ("right_eyebrow_1", 300),
    ("right_eyebrow_2", 293),
    ("right_eyebrow_3", 334),
    ("right_eyebrow_4", 296),
    ("right_eyebrow_5", 336),
    # Eye left (6)
    ("left_eye_outer", 33),
    ("left_eye_top", 159),
    ("left_eye_inner", 133),
    ("left_eye_bottom", 145),
    ("left_iris_center", 468),       # Iris landmark (if available)
    ("left_eye_mid", 157),
    # Eye right (6)
    ("right_eye_outer", 263),
    ("right_eye_top", 386),
    ("right_eye_inner", 362),
    ("right_eye_bottom", 374),
    ("right_iris_center", 473),
    ("right_eye_mid", 384),
    # Nose (8)
    ("nose_tip", 1),
    ("nose_bridge_top", 6),
    ("nose_bridge_mid", 197),
    ("nose_left_alar", 48),
    ("nose_right_alar", 278),
    ("nose_left_corner", 219),
    ("nose_right_corner", 439),
    ("nose_bottom", 4),
    # Outer lips (10)
    ("upper_lip_center", 13),
    ("upper_lip_left", 308),
    ("upper_lip_right", 78),
    ("lower_lip_center", 14),
    ("lower_lip_left", 324),
    ("lower_lip_right", 95),
    ("mouth_left_corner", 61),
    ("mouth_right_corner", 291),
    ("upper_lip_top", 0),
    ("lower_lip_bottom", 17),
    # Inner lips (6)
    ("inner_upper_lip_center", 12),
    ("inner_lower_lip_center", 15),
    ("inner_lip_left", 310),
    ("inner_lip_right", 80),
    ("inner_upper_left", 311),
    ("inner_upper_right", 81),
    # Jaw / chin (10)
    ("chin_center", 152),
    ("chin_left", 148),
    ("chin_right", 377),
    ("jaw_left", 172),
    ("jaw_right", 397),
    ("jaw_left_mid", 136),
    ("jaw_right_mid", 365),
    ("jaw_left_upper", 58),
    ("jaw_right_upper", 288),
    ("jaw_bottom", 199),
]

# Edges connecting key face landmarks (approximate face mesh topology)
_FACE_EDGES_LOCAL: List[Tuple[int, int]] = [
    # Left eyebrow chain
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Right eyebrow chain
    (5, 6), (6, 7), (7, 8), (8, 9),
    # Left eye loop
    (10, 11), (11, 12), (12, 13), (13, 10), (11, 15),
    # Right eye loop
    (16, 17), (17, 18), (18, 19), (19, 16), (17, 21),
    # Nose
    (22, 23), (23, 24), (24, 25), (24, 26), (25, 27), (26, 28), (22, 29),
    # Outer lips loop
    (30, 31), (31, 36), (36, 34), (34, 33), (33, 37), (37, 32), (32, 30),
    (30, 38), (33, 39),
    # Inner lips
    (40, 41), (40, 44), (40, 45), (41, 42), (41, 43),
    # Jaw chain
    (46, 47), (47, 49), (49, 53), (53, 51),
    (46, 48), (48, 50), (50, 54), (54, 52),
    (46, 55),
    # Cross connections: eyebrows → eyes, nose → lips
    (2, 11), (7, 17), (22, 30), (29, 33),
]


# ═══════════════════════════════════════════════════════════════════
# Skeleton factory
# ═══════════════════════════════════════════════════════════════════

def _build_body_joints(offset: int = 0) -> List[JointInfo]:
    """Create body joint list starting at *offset*."""
    return [
        JointInfo(id=offset + i, name=name, group=JointGroup.BODY, mediapipe_id=i)
        for i, name in enumerate(_BODY_JOINT_NAMES)
    ]


def _build_hand_joints(
    offset: int,
    side: str,
) -> List[JointInfo]:
    """Create hand joint list for *side* ('left' | 'right') starting at *offset*."""
    group = JointGroup.LEFT_HAND if side == "left" else JointGroup.RIGHT_HAND
    return [
        JointInfo(
            id=offset + i,
            name=f"{side}_{name}",
            group=group,
            mediapipe_id=i,
        )
        for i, name in enumerate(_HAND_JOINT_NAMES)
    ]


def _build_face_joints_key(offset: int) -> List[JointInfo]:
    """Create the 56 key face landmark joints starting at *offset*."""
    return [
        JointInfo(
            id=offset + i,
            name=name,
            group=JointGroup.FACE,
            mediapipe_id=mp_id,
        )
        for i, (name, mp_id) in enumerate(_FACE_KEY_LANDMARK_IDS)
    ]


def _build_face_joints_full(offset: int) -> List[JointInfo]:
    """Create all 468 face mesh joints starting at *offset*."""
    return [
        JointInfo(
            id=offset + i,
            name=f"face_{i}",
            group=JointGroup.FACE,
            mediapipe_id=i,
        )
        for i in range(468)
    ]


def _offset_edges(
    edges: List[Tuple[int, int]],
    offset: int,
) -> List[Tuple[int, int]]:
    """Shift all edge indices by *offset*."""
    return [(s + offset, d + offset) for s, d in edges]


def get_skeleton(skeleton_type: str = "mediapipe_holistic_131") -> SkeletonDefinition:
    """Factory: build a :class:`SkeletonDefinition` by name.

    Args:
        skeleton_type: One of ``mediapipe_holistic_131``,
            ``mediapipe_holistic_73``, or ``mediapipe_full_543``.

    Returns:
        Fully populated :class:`SkeletonDefinition`.

    Raises:
        ValueError: If *skeleton_type* is not recognized.
    """
    joints: List[JointInfo] = []
    edges: List[Tuple[int, int]] = []

    # ── Body (always 33 joints) ──────────────────────────────────
    body_offset = 0
    joints.extend(_build_body_joints(body_offset))
    edges.extend(_offset_edges(BODY_EDGES, body_offset))

    # ── Left hand (21 joints) ────────────────────────────────────
    lh_offset = len(joints)
    joints.extend(_build_hand_joints(lh_offset, "left"))
    edges.extend(_offset_edges(_HAND_EDGES_LOCAL, lh_offset))
    # Connect left wrist (body idx 15) → hand wrist (lh_offset)
    edges.append((15, lh_offset))

    # ── Right hand (21 joints) ───────────────────────────────────
    rh_offset = len(joints)
    joints.extend(_build_hand_joints(rh_offset, "right"))
    edges.extend(_offset_edges(_HAND_EDGES_LOCAL, rh_offset))
    # Connect right wrist (body idx 16) → hand wrist (rh_offset)
    edges.append((16, rh_offset))

    # ── Face ─────────────────────────────────────────────────────
    if skeleton_type == "mediapipe_holistic_131":
        face_offset = len(joints)
        joints.extend(_build_face_joints_key(face_offset))
        edges.extend(_offset_edges(_FACE_EDGES_LOCAL, face_offset))
        # Connect nose (body 0) → face nose_tip
        edges.append((0, face_offset + 22))  # nose_tip index in face list

    elif skeleton_type == "mediapipe_holistic_73":
        pass  # No face joints

    elif skeleton_type == "mediapipe_full_543":
        face_offset = len(joints)
        joints.extend(_build_face_joints_full(face_offset))
        # Full face mesh edges: connect sequential landmarks + mesh topology
        # (Simplified: chain adjacent landmarks for demonstration)
        for i in range(467):
            edges.append((face_offset + i, face_offset + i + 1))
        edges.append((0, face_offset + 1))  # nose → face

    else:
        raise ValueError(
            f"Unknown skeleton type: {skeleton_type!r}. "
            f"Choose from: mediapipe_holistic_131, mediapipe_holistic_73, "
            f"mediapipe_full_543"
        )

    return SkeletonDefinition(
        skeleton_type=skeleton_type,
        joints=joints,
        edges=edges,
    )


# ═══════════════════════════════════════════════════════════════════
# Convenience constants
# ═══════════════════════════════════════════════════════════════════

# Hip center joint indices (used for normalization)
LEFT_HIP_IDX: int = 23
RIGHT_HIP_IDX: int = 24


def get_hip_center_index() -> Tuple[int, int]:
    """Return ``(left_hip_idx, right_hip_idx)`` for centering."""
    return LEFT_HIP_IDX, RIGHT_HIP_IDX
