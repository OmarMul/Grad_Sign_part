"""
CTC-based Gloss Aligner
========================
A lightweight Transformer encoder on top of the text embeddings with a
CTC decoder that produces a gloss token sequence aligned to sign unit
boundaries.

This module is separately pre-trainable on text–gloss parallel corpora
and provides the sign gloss sequence used by downstream pose generators.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════
# Gloss Vocabulary
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GlossVocabulary:
    """Bidirectional mapping between gloss tokens and integer IDs.

    Attributes:
        token_to_id: Mapping ``{gloss_string: int_id}``.
        id_to_token: Mapping ``{int_id: gloss_string}``.
        blank_id: CTC blank token index.
    """
    token_to_id: Dict[str, int] = field(default_factory=dict)
    id_to_token: Dict[int, str] = field(default_factory=dict)
    blank_id: int = 0

    @property
    def size(self) -> int:
        """Vocabulary size including special tokens."""
        return len(self.token_to_id)

    @classmethod
    def from_json(cls, path: str) -> "GlossVocabulary":
        """Load vocabulary from a JSON file.

        Expected JSON structure::

            {
                "token_to_id": {"<blank>": 0, "HELLO": 1, ...},
                "id_to_token": {"0": "<blank>", "1": "HELLO", ...}
            }

        Args:
            path: Path to the JSON vocabulary file.

        Returns:
            Populated :class:`GlossVocabulary`.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        t2i = data["token_to_id"]
        i2t = {int(k): v for k, v in data["id_to_token"].items()}
        blank_id = t2i.get("<blank>", 0)
        return cls(token_to_id=t2i, id_to_token=i2t, blank_id=blank_id)


# ═══════════════════════════════════════════════════════════════════
# Gloss Aligner Config
# ═══════════════════════════════════════════════════════════════════

@dataclass
class GlossAlignerConfig:
    """Configuration for :class:`GlossAligner`.

    Attributes:
        d_model: Input embedding dimension (from text encoder).
        num_layers: Number of Transformer encoder layers.
        nhead: Number of attention heads.
        d_feedforward: Feed-forward hidden dimension.
        dropout: Dropout rate.
        vocab_size: Gloss vocabulary size (set at runtime from vocab file).
    """
    d_model: int = 768
    num_layers: int = 2
    nhead: int = 8
    d_feedforward: int = 2048
    dropout: float = 0.1
    vocab_size: int = 504  # overridden when loading vocab


# ═══════════════════════════════════════════════════════════════════
# Gloss Aligner Module
# ═══════════════════════════════════════════════════════════════════

class GlossAligner(nn.Module):
    """CTC-based gloss aligner on top of text encoder embeddings.

    Architecture:
        1. 2-layer Transformer encoder refines text embeddings.
        2. Linear projection to gloss vocabulary logits.
        3. CTC decoding (greedy or beam search) produces gloss tokens.

    Args:
        config: Aligner configuration.
        vocab: Optional pre-loaded :class:`GlossVocabulary`.
    """

    def __init__(
        self,
        config: GlossAlignerConfig,
        vocab: Optional[GlossVocabulary] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab = vocab

        # If vocab is provided, override config vocab_size
        if vocab is not None:
            config.vocab_size = vocab.size

        # ── Transformer encoder ──────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_layers,
        )

        # ── Projection to gloss vocabulary ───────────────────────
        self.output_projection = nn.Linear(config.d_model, config.vocab_size)

        # ── Layer norm ───────────────────────────────────────────
        self.layer_norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        text_embeddings: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute gloss logits from text embeddings.

        Args:
            text_embeddings: ``[B, T_text, D_model]`` from the text encoder.
            attention_mask: Optional ``[B, T_text]`` binary mask.

        Returns:
            Gloss logits of shape ``[B, T_text, V_gloss]``.
        """
        # Convert attention_mask (1=attend, 0=pad) to key_padding_mask (True=pad)
        key_padding_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        x = self.transformer(
            text_embeddings,
            src_key_padding_mask=key_padding_mask,
        )
        x = self.layer_norm(x)
        logits = self.output_projection(x)  # [B, T, V_gloss]
        return logits

    def decode_greedy(
        self,
        logits: torch.Tensor,
    ) -> List[List[int]]:
        """Greedy CTC decoding: collapse repeated tokens and remove blanks.

        Args:
            logits: ``[B, T, V_gloss]`` — raw logits from :meth:`forward`.

        Returns:
            List of gloss ID sequences, one per batch element.
        """
        # Argmax over vocabulary
        preds = logits.argmax(dim=-1)  # [B, T]
        blank_id = self.vocab.blank_id if self.vocab else 0

        results: List[List[int]] = []
        for b in range(preds.size(0)):
            decoded: List[int] = []
            prev = -1
            for t in range(preds.size(1)):
                token = preds[b, t].item()
                if token != blank_id and token != prev:
                    decoded.append(token)
                prev = token
            results.append(decoded)
        return results

    def decode_to_glosses(
        self,
        logits: torch.Tensor,
    ) -> List[List[str]]:
        """Decode logits to gloss strings using the vocabulary.

        Args:
            logits: ``[B, T, V_gloss]``.

        Returns:
            List of gloss string sequences per batch element.

        Raises:
            RuntimeError: If no vocabulary is loaded.
        """
        if self.vocab is None:
            raise RuntimeError("Cannot decode without a loaded GlossVocabulary.")

        id_seqs = self.decode_greedy(logits)
        return [
            [self.vocab.id_to_token.get(i, "<unk>") for i in seq]
            for seq in id_seqs
        ]

    def ctc_log_probs(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-softmax for CTC loss input.

        Args:
            logits: ``[B, T, V_gloss]``.

        Returns:
            Log probabilities ``[T, B, V_gloss]`` (time-first for CTC loss).
        """
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.permute(1, 0, 2)  # [T, B, V]
