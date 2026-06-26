"""
Inference CLI — Text → Sign Language Keypoint JSON
====================================================
Command-line interface for generating sign language keypoint sequences
from natural language text.

Usage::

    python inference/predict.py \\
        --text "Hello, how are you?" \\
        --model_path checkpoints/best_model.pt \\
        --sign_language ASL \\
        --output_path outputs/keypoints/ \\
        --smooth True

Includes Pydantic models for strict JSON schema validation of the
output format.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from pydantic import BaseModel, Field

from inference.postprocess import KeypointPostProcessor, PostProcessConfig
from models.full_pipeline import PipelineConfig, SignLanguageGenerator
from utils.skeleton import SkeletonDefinition, get_skeleton


# ═══════════════════════════════════════════════════════════════════
# Pydantic Output Schema
# ═══════════════════════════════════════════════════════════════════

class KeypointEntry(BaseModel):
    """Single joint keypoint in one frame.

    Attributes:
        id: Joint index.
        name: Human-readable joint name.
        x: X coordinate.
        y: Y coordinate.
        z: Z coordinate.
        confidence: Prediction confidence in [0, 1].
    """
    id: int
    name: str
    x: float
    y: float
    z: float
    confidence: float = Field(ge=0.0, le=1.0)


class FrameKeypoints(BaseModel):
    """Grouped keypoints for one frame.

    Attributes:
        body: Body joint keypoints.
        left_hand: Left hand joint keypoints.
        right_hand: Right hand joint keypoints.
        face: Face landmark keypoints.
    """
    body: List[KeypointEntry]
    left_hand: List[KeypointEntry]
    right_hand: List[KeypointEntry]
    face: List[KeypointEntry]


class Frame(BaseModel):
    """Single frame in the output sequence.

    Attributes:
        frame_id: Sequential frame index.
        timestamp_ms: Timestamp in milliseconds.
        sign_unit: Name of the current sign unit (gloss).
        keypoints: Grouped joint keypoints.
    """
    frame_id: int
    timestamp_ms: float
    sign_unit: str
    keypoints: FrameKeypoints


class OutputMetadata(BaseModel):
    """Metadata about the generation run.

    Attributes:
        model_version: Semantic version of the model.
        language: Input text language code.
        sign_language: Target sign language code.
        generated_at: ISO 8601 generation timestamp.
    """
    model_version: str = "1.0.0"
    language: str = "en"
    sign_language: str = "ASL"
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class PredictionOutput(BaseModel):
    """Top-level output schema for one prediction.

    Attributes:
        text_input: Original input text.
        gloss_sequence: Predicted gloss token sequence.
        num_frames: Total number of generated frames.
        fps: Output frame rate.
        skeleton_type: Skeleton variant identifier.
        frames: List of per-frame data.
        metadata: Generation metadata.
    """
    text_input: str
    gloss_sequence: List[str]
    num_frames: int
    fps: int = 25
    skeleton_type: str = "mediapipe_holistic_131"
    frames: List[Frame]
    metadata: OutputMetadata


# ═══════════════════════════════════════════════════════════════════
# Keypoint → Schema Conversion
# ═══════════════════════════════════════════════════════════════════

def keypoints_to_frames(
    keypoints: np.ndarray,
    confidences: np.ndarray,
    skeleton: SkeletonDefinition,
    gloss_sequence: List[str],
    fps: int = 25,
) -> List[Frame]:
    """Convert raw keypoint arrays to Pydantic Frame objects.

    Args:
        keypoints: ``[T, N_joints, 3]`` coordinates.
        confidences: ``[T, N_joints]`` confidence scores.
        skeleton: Skeleton definition for joint metadata.
        gloss_sequence: List of gloss tokens for sign unit assignment.
        fps: Frame rate for timestamp calculation.

    Returns:
        List of :class:`Frame` objects.
    """
    T = keypoints.shape[0]
    groups = skeleton.joint_groups

    # Distribute glosses evenly across frames
    frames_per_gloss = max(1, T // max(1, len(gloss_sequence)))

    frames: List[Frame] = []
    for t in range(T):
        # Determine current sign unit
        gloss_idx = min(t // frames_per_gloss, len(gloss_sequence) - 1)
        sign_unit = gloss_sequence[gloss_idx] if gloss_sequence else "UNKNOWN"

        # Build keypoint entries by group
        grouped: Dict[str, List[KeypointEntry]] = {
            "body": [], "left_hand": [], "right_hand": [], "face": [],
        }

        for joint_info in skeleton.joints:
            jid = joint_info.id
            if jid < keypoints.shape[1]:
                entry = KeypointEntry(
                    id=jid,
                    name=joint_info.name,
                    x=round(float(keypoints[t, jid, 0]), 4),
                    y=round(float(keypoints[t, jid, 1]), 4),
                    z=round(float(keypoints[t, jid, 2]), 4),
                    confidence=round(float(np.clip(confidences[t, jid], 0, 1)), 4),
                )
                grouped[joint_info.group.value].append(entry)

        frames.append(Frame(
            frame_id=t,
            timestamp_ms=round(t * 1000.0 / fps, 2),
            sign_unit=sign_unit,
            keypoints=FrameKeypoints(**grouped),
        ))

    return frames


# ═══════════════════════════════════════════════════════════════════
# Prediction Pipeline
# ═══════════════════════════════════════════════════════════════════

class SignLanguagePredictor:
    """High-level inference interface.

    Loads a trained model and provides :meth:`predict` to go from
    text → structured JSON output.

    Args:
        model_path: Path to saved model checkpoint.
        device: Inference device.
        sign_language: Target sign language code.
        language: Input text language code.
        smooth: Whether to apply post-processing smoothing.
        config: Optional pipeline config override.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        sign_language: str = "ASL",
        language: str = "en",
        smooth: bool = True,
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.sign_language = sign_language
        self.language = language
        self.smooth = smooth

        # Build model
        self.config = config or PipelineConfig()
        self.model = SignLanguageGenerator(self.config)
        self.skeleton = get_skeleton(self.config.skeleton_type)

        # Load weights
        if model_path is not None and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            self.model.load_state_dict(state_dict, strict=False)
            print(f"  Loaded model from {model_path}")

        self.model.to(self.device)
        self.model.eval()

        # Tokenizer
        self.tokenizer = self.model.get_tokenizer()

        # Post-processor
        self.postprocessor = KeypointPostProcessor(PostProcessConfig())

    def predict(
        self,
        text: str,
        max_frames: int = 100,
        fps: int = 25,
        temperature: float = 1.0,
    ) -> PredictionOutput:
        """Generate sign language keypoints from text.

        Args:
            text: Input natural language text.
            max_frames: Maximum number of frames to generate.
            fps: Output frame rate.
            temperature: Sampling temperature.

        Returns:
            Validated :class:`PredictionOutput`.
        """
        # Tokenize input
        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64,
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_frames=max_frames,
                temperature=temperature,
            )

        # Extract results
        kp_tensor = outputs["keypoint_preds"][0]  # [T, N, 4]
        keypoints = kp_tensor[..., :3].cpu().numpy()
        confidences = kp_tensor[..., 3].cpu().numpy()
        gloss_sequence = outputs["gloss_sequence"][0]

        # Post-process
        if self.smooth:
            keypoints = self.postprocessor(keypoints, confidences, smooth=True)

        # Build output
        frames = keypoints_to_frames(
            keypoints, confidences, self.skeleton, gloss_sequence, fps,
        )

        output = PredictionOutput(
            text_input=text,
            gloss_sequence=gloss_sequence,
            num_frames=len(frames),
            fps=fps,
            skeleton_type=self.config.skeleton_type,
            frames=frames,
            metadata=OutputMetadata(
                model_version="1.0.0",
                language=self.language,
                sign_language=self.sign_language,
            ),
        )

        return output

    def predict_and_save(
        self,
        text: str,
        output_dir: str = "outputs/keypoints",
        **kwargs: Any,
    ) -> Path:
        """Predict and save the result to a JSON file.

        Args:
            text: Input text.
            output_dir: Directory to save the JSON output.
            **kwargs: Additional arguments passed to :meth:`predict`.

        Returns:
            Path to the saved JSON file.
        """
        output = self.predict(text, **kwargs)

        # Save
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:12]}.json"
        filepath = out_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output.model_dump(), f, indent=2, ensure_ascii=False)

        print(f"  ✓ Saved prediction to {filepath}")
        return filepath


# ═══════════════════════════════════════════════════════════════════
# Dry-run Predictor (no model weights needed)
# ═══════════════════════════════════════════════════════════════════

class DryRunPredictor:
    """Generates dummy predictions for testing the JSON pipeline.

    No model loading or GPU required — produces random keypoints.

    Args:
        skeleton_type: Skeleton variant.
        sign_language: Target sign language.
    """

    def __init__(
        self,
        skeleton_type: str = "mediapipe_holistic_131",
        sign_language: str = "ASL",
    ) -> None:
        self.skeleton = get_skeleton(skeleton_type)
        self.sign_language = sign_language
        self.postprocessor = KeypointPostProcessor()

    def predict(
        self,
        text: str,
        num_frames: int = 48,
        fps: int = 25,
    ) -> PredictionOutput:
        """Generate random dummy keypoints.

        Args:
            text: Input text (used in output metadata only).
            num_frames: Number of frames to generate.
            fps: Frame rate.

        Returns:
            :class:`PredictionOutput` with random data.
        """
        N = self.skeleton.num_joints
        keypoints = np.random.randn(num_frames, N, 3).astype(np.float32) * 0.1
        confidences = np.random.uniform(0.5, 1.0, (num_frames, N)).astype(np.float32)

        # Dummy glosses
        words = text.upper().split()
        gloss_sequence = [w.strip(".,!?") for w in words if w.strip(".,!?")]

        keypoints = self.postprocessor(keypoints, confidences)

        frames = keypoints_to_frames(
            keypoints, confidences, self.skeleton, gloss_sequence, fps,
        )

        return PredictionOutput(
            text_input=text,
            gloss_sequence=gloss_sequence,
            num_frames=num_frames,
            fps=fps,
            skeleton_type=self.skeleton.skeleton_type,
            frames=frames,
            metadata=OutputMetadata(sign_language=self.sign_language),
        )

    def predict_and_save(
        self,
        text: str,
        output_dir: str = "outputs/keypoints",
        **kwargs: Any,
    ) -> Path:
        """Predict and save to JSON file.

        Args:
            text: Input text.
            output_dir: Output directory.
            **kwargs: Additional args to :meth:`predict`.

        Returns:
            Path to saved file.
        """
        output = self.predict(text, **kwargs)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:12]}.json"
        filepath = out_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(output.model_dump(), f, indent=2, ensure_ascii=False)

        print(f"  ✓ Saved dry-run prediction to {filepath}")
        return filepath


# ═══════════════════════════════════════════════════════════════════
# CLI Entry Point
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    """CLI entry point for inference."""
    parser = argparse.ArgumentParser(
        description="Sign Language Keypoint Generator — Inference",
    )
    parser.add_argument(
        "--text", type=str, required=True,
        help="Input text to translate to sign language.",
    )
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to trained model checkpoint.",
    )
    parser.add_argument(
        "--sign_language", type=str, default="ASL",
        help="Target sign language (e.g., ASL, ArSL).",
    )
    parser.add_argument(
        "--output_path", type=str, default="outputs/keypoints",
        help="Directory to save output JSON.",
    )
    parser.add_argument(
        "--smooth", type=bool, default=True,
        help="Apply temporal smoothing.",
    )
    parser.add_argument(
        "--max_frames", type=int, default=100,
        help="Maximum number of frames to generate.",
    )
    parser.add_argument(
        "--fps", type=int, default=25,
        help="Output frame rate.",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Generate random dummy output (no model needed).",
    )
    args = parser.parse_args()

    if args.dry_run:
        predictor = DryRunPredictor(sign_language=args.sign_language)
        filepath = predictor.predict_and_save(
            text=args.text,
            output_dir=args.output_path,
            num_frames=args.max_frames,
            fps=args.fps,
        )
    else:
        predictor = SignLanguagePredictor(
            model_path=args.model_path,
            sign_language=args.sign_language,
            smooth=args.smooth,
        )
        filepath = predictor.predict_and_save(
            text=args.text,
            output_dir=args.output_path,
            max_frames=args.max_frames,
            fps=args.fps,
        )

    print(f"\n  Output saved to: {filepath}")


if __name__ == "__main__":
    main()
