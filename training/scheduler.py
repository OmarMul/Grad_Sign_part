"""
Learning Rate Scheduler — Warmup + Cosine Decay
=================================================
Custom LR scheduler that applies:

1. **Linear warmup** for a configurable number of steps.
2. **Cosine annealing** decay to a minimum learning rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


@dataclass
class SchedulerConfig:
    """Configuration for :class:`WarmupCosineScheduler`.

    Attributes:
        warmup_steps: Number of steps for linear warmup.
        total_steps: Total training steps (warmup + decay).
        min_lr: Minimum learning rate at the end of cosine decay.
    """
    warmup_steps: int = 500
    total_steps: int = 10000
    min_lr: float = 1e-6


class WarmupCosineScheduler(_LRScheduler):
    """Linear warmup followed by cosine decay LR scheduler.

    During warmup (steps 0 → ``warmup_steps``), the learning rate
    increases linearly from 0 to the optimizer's initial LR.

    After warmup, it follows a cosine curve from the initial LR down
    to ``min_lr``.

    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of warmup steps.
        total_steps: Total number of training steps.
        min_lr: Minimum learning rate.
        last_epoch: Index of the last epoch (for resuming).
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int = 500,
        total_steps: int = 10000,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        """Compute learning rate for the current step.

        Returns:
            List of learning rates, one per parameter group.
        """
        step = self.last_epoch

        if step < self.warmup_steps:
            # Linear warmup: 0 → base_lr
            warmup_factor = step / max(1, self.warmup_steps)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Cosine decay: base_lr → min_lr
            decay_steps = self.total_steps - self.warmup_steps
            current_decay_step = step - self.warmup_steps
            progress = min(current_decay_step / max(1, decay_steps), 1.0)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))

            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_factor
                for base_lr in self.base_lrs
            ]

    @classmethod
    def from_config(
        cls,
        optimizer: Optimizer,
        config: SchedulerConfig,
    ) -> "WarmupCosineScheduler":
        """Create scheduler from a :class:`SchedulerConfig`.

        Args:
            optimizer: Wrapped optimizer.
            config: Scheduler configuration.

        Returns:
            Configured :class:`WarmupCosineScheduler` instance.
        """
        return cls(
            optimizer=optimizer,
            warmup_steps=config.warmup_steps,
            total_steps=config.total_steps,
            min_lr=config.min_lr,
        )
