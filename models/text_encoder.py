"""
Transformer-based Text Encoder
===============================
Wraps a pretrained BERT model with LoRA adapters (via ``peft``) to
produce contextual token embeddings for sign language generation.

Outputs:
    - Token embeddings: ``[B, T_text, D_model]``
    - CLS sentence vector: ``[B, D_model]`` (global conditioning signal)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModel, AutoTokenizer


@dataclass
class TextEncoderConfig:
    """Configuration for :class:`TextEncoder`.

    Attributes:
        backbone: HuggingFace model identifier.
        d_model: Hidden size of the backbone (must match the pretrained model).
        freeze_base: Whether to freeze non-LoRA parameters.
        lora_r: LoRA rank.
        lora_alpha: LoRA scaling factor.
        lora_dropout: Dropout in LoRA layers.
        lora_target_modules: Which attention modules to apply LoRA to.
    """
    backbone: str = "bert-base-uncased"
    d_model: int = 768
    freeze_base: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = ("query", "value")


class TextEncoder(nn.Module):
    """BERT backbone with LoRA fine-tuning adapters.

    The forward pass returns both per-token contextual embeddings and a
    projected ``[CLS]`` sentence vector that serves as a global
    conditioning signal for downstream modules.

    Args:
        config: Encoder configuration dataclass.
    """

    def __init__(self, config: TextEncoderConfig) -> None:
        super().__init__()
        self.config = config

        # ── Load pretrained BERT ─────────────────────────────────
        self.backbone = AutoModel.from_pretrained(config.backbone)

        # ── Apply LoRA adapters ──────────────────────────────────
        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules),
        )
        self.backbone = get_peft_model(self.backbone, lora_cfg)

        # Optionally freeze the base parameters (LoRA stays trainable)
        if config.freeze_base:
            self.freeze_base(True)

        # ── Learned CLS projection ───────────────────────────────
        self.cls_projection = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )

    # ── Public API ───────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode text input through BERT + LoRA.

        Args:
            input_ids: Token IDs, shape ``[B, T_text]``.
            attention_mask: Binary mask, shape ``[B, T_text]``.

        Returns:
            Tuple of:
                - **token_embeddings** — ``[B, T_text, D_model]``
                - **cls_vector** — ``[B, D_model]``
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # last_hidden_state: [B, T, D_model]
        token_embeddings: torch.Tensor = outputs.last_hidden_state
        cls_raw = token_embeddings[:, 0, :]  # [CLS] token
        cls_vector = self.cls_projection(cls_raw)
        return token_embeddings, cls_vector

    def freeze_base(self, freeze: bool = True) -> None:
        """Freeze or unfreeze all non-LoRA backbone parameters.

        Args:
            freeze: If *True*, freezes base model weights.
        """
        for name, param in self.backbone.named_parameters():
            if "lora_" not in name:
                param.requires_grad = not freeze

    def get_tokenizer(self) -> AutoTokenizer:
        """Return the tokenizer corresponding to the backbone.

        Returns:
            HuggingFace ``AutoTokenizer`` instance.
        """
        return AutoTokenizer.from_pretrained(self.config.backbone)
