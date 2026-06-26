"""
Training Loop
==============
Full-featured trainer with mixed precision, gradient clipping, DDP
support, checkpointing, and ``--dry_run`` mode.

Usage (standalone)::

    python -m training.trainer --dry_run

Or integrated with Hydra via ``configs/config.yaml``.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

from models.full_pipeline import PipelineConfig, SignLanguageGenerator
from training.losses import CombinedLoss, LossConfig
from training.scheduler import SchedulerConfig, WarmupCosineScheduler
from utils.metrics import mpjpe
from utils.skeleton import get_skeleton


# ═══════════════════════════════════════════════════════════════════
# Trainer Configuration
# ═══════════════════════════════════════════════════════════════════

@dataclass
class TrainerConfig:
    """Training configuration.

    Attributes:
        epochs: Total training epochs.
        batch_size: Per-GPU batch size.
        lr: Peak learning rate.
        min_lr: Minimum LR for cosine schedule.
        weight_decay: AdamW weight decay.
        warmup_steps: LR warmup steps.
        grad_clip: Maximum gradient norm.
        mixed_precision: Whether to use AMP.
        precision: ``"fp16"`` or ``"bf16"``.
        save_every_epoch: Save checkpoint every epoch.
        num_workers: DataLoader workers.
        seed: Random seed.
        checkpoint_dir: Directory for saving checkpoints.
        dry_run: Use random dummy data (no real dataset needed).
    """
    epochs: int = 100
    batch_size: int = 16
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    mixed_precision: bool = True
    precision: str = "fp16"
    save_every_epoch: bool = True
    num_workers: int = 4
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    dry_run: bool = False


# ═══════════════════════════════════════════════════════════════════
# Dummy Dataset for --dry_run
# ═══════════════════════════════════════════════════════════════════

class DummySignDataset(Dataset):
    """Random tensor dataset for testing without real data.

    Generates random text token IDs, attention masks, keypoints, and
    gloss targets for validating the training pipeline end-to-end.

    Args:
        num_samples: Number of dummy samples.
        max_text_len: Maximum text sequence length.
        num_frames: Number of keypoint frames per sample.
        num_joints: Number of joints in the skeleton.
        vocab_size: Gloss vocabulary size.
    """

    def __init__(
        self,
        num_samples: int = 64,
        max_text_len: int = 32,
        num_frames: int = 24,
        num_joints: int = 131,
        vocab_size: int = 504,
    ) -> None:
        self.num_samples = num_samples
        self.max_text_len = max_text_len
        self.num_frames = num_frames
        self.num_joints = num_joints
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate a single random training sample.

        Args:
            idx: Sample index (unused; all samples are random).

        Returns:
            Dict with keys matching the trainer's expected batch format.
        """
        text_len = random.randint(5, self.max_text_len)
        num_glosses = random.randint(1, 8)

        return {
            "input_ids": torch.randint(0, 30522, (self.max_text_len,)),
            "attention_mask": torch.cat([
                torch.ones(text_len),
                torch.zeros(self.max_text_len - text_len),
            ]).long(),
            "keypoints": torch.randn(self.num_frames, self.num_joints, 4) * 0.1,
            "gloss_targets": torch.randint(1, self.vocab_size, (num_glosses,)),
            "gloss_target_lengths": torch.tensor(num_glosses),
        }


def _collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Custom collation: pads gloss targets to the same length.

    Args:
        batch: List of sample dicts from the dataset.

    Returns:
        Batched dict with padded tensors.
    """
    input_ids = torch.stack([s["input_ids"] for s in batch])
    attention_mask = torch.stack([s["attention_mask"] for s in batch])
    keypoints = torch.stack([s["keypoints"] for s in batch])

    # Pad gloss targets
    max_gloss_len = max(s["gloss_targets"].size(0) for s in batch)
    padded_glosses = []
    for s in batch:
        gt = s["gloss_targets"]
        padded = torch.zeros(max_gloss_len, dtype=gt.dtype)
        padded[: gt.size(0)] = gt
        padded_glosses.append(padded)

    gloss_targets = torch.stack(padded_glosses)
    gloss_target_lengths = torch.stack([s["gloss_target_lengths"] for s in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "keypoints": keypoints,
        "gloss_targets": gloss_targets,
        "gloss_target_lengths": gloss_target_lengths,
    }


# ═══════════════════════════════════════════════════════════════════
# Trainer
# ═══════════════════════════════════════════════════════════════════

class Trainer:
    """Training loop with mixed precision, DDP, and checkpointing.

    Args:
        model: The :class:`SignLanguageGenerator` model.
        config: Trainer configuration.
        pipeline_config: Model pipeline configuration.
        train_loader: Training data loader.
        val_loader: Validation data loader (optional).
        device: Target device.
        rank: DDP rank (-1 for single-GPU).
    """

    def __init__(
        self,
        model: SignLanguageGenerator,
        config: TrainerConfig,
        pipeline_config: PipelineConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: torch.device = torch.device("cpu"),
        rank: int = -1,
    ) -> None:
        self.config = config
        self.pipeline_config = pipeline_config
        self.device = device
        self.rank = rank
        self.is_main = rank <= 0  # True for single-GPU or DDP rank 0

        # ── Model ────────────────────────────────────────────────
        self.model = model.to(device)
        if rank >= 0:
            self.model = DDP(self.model, device_ids=[rank])

        # ── Data loaders ─────────────────────────────────────────
        self.train_loader = train_loader
        self.val_loader = val_loader

        # ── Optimizer ────────────────────────────────────────────
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # ── Scheduler ────────────────────────────────────────────
        total_steps = config.epochs * len(train_loader)
        self.scheduler = WarmupCosineScheduler(
            optimizer=self.optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=total_steps,
            min_lr=config.min_lr,
        )

        # ── Loss ─────────────────────────────────────────────────
        skeleton = get_skeleton(pipeline_config.skeleton_type)
        loss_config = LossConfig()
        self.criterion = CombinedLoss(loss_config, skeleton)

        # ── Mixed precision ──────────────────────────────────────
        self.use_amp = config.mixed_precision
        amp_dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
        self.amp_dtype = amp_dtype
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and config.precision == "fp16"))

        # ── Tracking ─────────────────────────────────────────────
        self.global_step = 0
        self.best_mpjpe = float("inf")
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── Training epoch ───────────────────────────────────────────

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch.

        Args:
            epoch: Current epoch number.

        Returns:
            Dict of averaged loss values for the epoch.
        """
        self.model.train()
        epoch_losses: Dict[str, List[float]] = {}

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            keypoints = batch["keypoints"].to(self.device)

            # Forward pass with AMP
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target_keypoints=keypoints,
                )

                # Compute CTC inputs
                gloss_log_probs = self.model.module.gloss_aligner.ctc_log_probs(
                    outputs["gloss_logits"]
                ) if hasattr(self.model, "module") else self.model.gloss_aligner.ctc_log_probs(
                    outputs["gloss_logits"]
                )
                gloss_input_lengths = attention_mask.sum(dim=1).long()

                losses = self.criterion(
                    pred_keypoints=outputs["keypoint_preds"],
                    target_keypoints=keypoints,
                    gloss_log_probs=gloss_log_probs,
                    gloss_targets=batch["gloss_targets"].to(self.device),
                    gloss_input_lengths=gloss_input_lengths,
                    gloss_target_lengths=batch["gloss_target_lengths"].to(self.device),
                )

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(losses["total"]).backward()

            # Gradient clipping
            if self.config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.grad_clip,
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.global_step += 1

            # Track losses
            for key, val in losses.items():
                epoch_losses.setdefault(key, []).append(val.item())

            # Logging
            if self.is_main and batch_idx % 10 == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(
                    f"  Epoch {epoch} | Step {batch_idx}/{len(self.train_loader)} | "
                    f"Loss: {losses['total'].item():.4f} | LR: {lr:.2e}"
                )

        # Average losses
        return {k: sum(v) / len(v) for k, v in epoch_losses.items()}

    # ── Validation ───────────────────────────────────────────────

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation and compute metrics.

        Returns:
            Dict with validation loss and MPJPE.
        """
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_losses: Dict[str, List[float]] = {}
        all_mpjpe: List[float] = []

        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            keypoints = batch["keypoints"].to(self.device)

            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target_keypoints=keypoints,
                )

                losses = self.criterion(
                    pred_keypoints=outputs["keypoint_preds"],
                    target_keypoints=keypoints,
                )

            for key, val in losses.items():
                val_losses.setdefault(key, []).append(val.item())

            # MPJPE
            m = mpjpe(outputs["keypoint_preds"][..., :3], keypoints[..., :3])
            all_mpjpe.append(m)

        avg_losses = {f"val_{k}": sum(v) / len(v) for k, v in val_losses.items()}
        avg_losses["val_mpjpe"] = sum(all_mpjpe) / len(all_mpjpe) if all_mpjpe else 0.0
        return avg_losses

    # ── Checkpointing ────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float]) -> None:
        """Save model checkpoint.

        Args:
            epoch: Current epoch number.
            metrics: Current metrics dict (used for best model selection).
        """
        if not self.is_main:
            return

        model_state = (
            self.model.module.state_dict()
            if hasattr(self.model, "module")
            else self.model.state_dict()
        )

        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": {
                "pipeline": self.pipeline_config.__dict__,
                "trainer": self.config.__dict__,
            },
        }

        # Save epoch checkpoint
        if self.config.save_every_epoch:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(checkpoint, path)
            print(f"  ✓ Saved checkpoint: {path}")

        # Save best model by MPJPE
        val_mpjpe = metrics.get("val_mpjpe", float("inf"))
        if val_mpjpe < self.best_mpjpe:
            self.best_mpjpe = val_mpjpe
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"  ★ New best model (MPJPE={val_mpjpe:.4f}): {best_path}")

    def load_checkpoint(self, path: str) -> int:
        """Load model checkpoint and return the starting epoch.

        Args:
            path: Path to checkpoint file.

        Returns:
            Epoch number to resume from.
        """
        checkpoint = torch.load(path, map_location=self.device)

        model = self.model.module if hasattr(self.model, "module") else self.model
        model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_mpjpe = checkpoint["metrics"].get("val_mpjpe", float("inf"))

        epoch = checkpoint["epoch"]
        print(f"  Resumed from epoch {epoch}, step {self.global_step}")
        return epoch + 1

    # ── Main training loop ───────────────────────────────────────

    def fit(self, start_epoch: int = 0) -> None:
        """Run the full training loop.

        Args:
            start_epoch: Epoch to start from (for resuming).
        """
        print("=" * 60)
        print("  Sign Language Keypoint Generator — Training")
        print(f"  Device: {self.device}")
        print(f"  Epochs: {self.config.epochs}")
        print(f"  Batch size: {self.config.batch_size}")
        print(f"  Mixed precision: {self.config.mixed_precision} ({self.config.precision})")
        print(f"  Dry run: {self.config.dry_run}")
        print("=" * 60)

        for epoch in range(start_epoch, self.config.epochs):
            t0 = time.time()
            print(f"\n{'─' * 40}")
            print(f"  Epoch {epoch + 1}/{self.config.epochs}")
            print(f"{'─' * 40}")

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate()

            # Merge metrics
            all_metrics = {**train_metrics, **val_metrics}

            # Print summary
            elapsed = time.time() - t0
            if self.is_main:
                print(f"\n  Epoch {epoch + 1} complete in {elapsed:.1f}s")
                for k, v in all_metrics.items():
                    print(f"    {k}: {v:.6f}")

            # Checkpoint
            self.save_checkpoint(epoch + 1, all_metrics)

            # Early stopping for dry_run
            if self.config.dry_run and epoch >= 1:
                print("\n  ✓ Dry run complete (2 epochs). Stopping.")
                break

        print("\n  Training finished.")


# ═══════════════════════════════════════════════════════════════════
# Seed utility
# ═══════════════════════════════════════════════════════════════════

def set_seed(seed: int) -> None:
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════════════
# Standalone entry point
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    """CLI entry point for standalone training / dry-run testing."""
    parser = argparse.ArgumentParser(description="Train Sign Language Generator")
    parser.add_argument("--dry_run", action="store_true", help="Run with random dummy data")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    # ── Config ───────────────────────────────────────────────────
    trainer_config = TrainerConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        dry_run=args.dry_run or True,
        mixed_precision=torch.cuda.is_available(),
    )

    pipeline_config = PipelineConfig()
    set_seed(trainer_config.seed)

    # ── Device ───────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Model ────────────────────────────────────────────────────
    print("Building model...")
    model = SignLanguageGenerator(pipeline_config)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # ── Data ─────────────────────────────────────────────────────
    num_joints = pipeline_config.num_joints
    train_dataset = DummySignDataset(
        num_samples=32,
        num_joints=num_joints,
        num_frames=24,
    )
    val_dataset = DummySignDataset(
        num_samples=8,
        num_joints=num_joints,
        num_frames=24,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=trainer_config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=trainer_config.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_fn,
    )

    # ── Trainer ──────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        config=trainer_config,
        pipeline_config=pipeline_config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )

    # Resume if checkpoint provided
    start_epoch = 0
    if args.checkpoint:
        start_epoch = trainer.load_checkpoint(args.checkpoint)

    # ── Train ────────────────────────────────────────────────────
    trainer.fit(start_epoch=start_epoch)


if __name__ == "__main__":
    main()
