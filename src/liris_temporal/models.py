"""Temporal encoders.

``gru_mhap`` is the efficient track: a bidirectional GRU followed by multi-head
attention pooling (four heads by default) and the shared four-layer MLP head.
``bimamba`` is delegated to the vendored ``wavelet-au`` toolkit so that the
paper's encoder and the toolkit share one implementation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .core_path import core

BACKBONES = ("gru_mhap", "bimamba")


class MultiHeadAttentionPooling(nn.Module):
    """Pool a sequence with a learned query and ``heads`` attention heads.

    Each head can specialise on a different temporal pattern (onset, apex,
    offset); the query is shared across the batch and learned end-to-end.
    """

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if heads < 1 or dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(sequence.size(0), -1, -1)
        pooled, _ = self.attention(
            query, sequence, sequence, need_weights=False
        )
        return self.norm(pooled.squeeze(1))

    def extra_repr(self) -> str:  # pragma: no cover - cosmetic
        return f"dim={self.dim}, heads={self.heads}"


class BiGRUMHAP(nn.Module):
    """Bidirectional GRU + multi-head attention pooling + shared MLP head."""

    def __init__(self, input_dim: int, n_classes: int, config) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, config.d_model)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.gru_hidden,
            num_layers=config.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
        )
        pooled_dim = 2 * config.gru_hidden
        self.norm = nn.LayerNorm(pooled_dim)
        self.pool = MultiHeadAttentionPooling(
            pooled_dim, config.attention_heads, config.dropout
        )
        self.head = core().build_head(pooled_dim, n_classes, config)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        sequence = self.proj_in(sequence)
        sequence, _ = self.gru(sequence)
        sequence = self.norm(sequence)
        return self.head(self.pool(sequence))


def build_model(
    backbone: str,
    input_dim: int,
    n_classes: int,
    config,
) -> nn.Module:
    """Build a temporal encoder by name."""
    if backbone not in BACKBONES:
        raise ValueError(f"backbone must be one of {BACKBONES}, got {backbone!r}")
    if backbone == "gru_mhap":
        return BiGRUMHAP(input_dim, n_classes, config)
    return core().build_model(input_dim, n_classes, config)


def input_dim_of(model: nn.Module) -> Optional[int]:
    """Input feature width of a model, if it exposes a projection layer."""
    for name in ("proj_in", "lstm"):
        module = getattr(model, name, None)
        if isinstance(module, nn.Linear):
            return int(module.in_features)
        if isinstance(module, nn.LSTM):
            return int(module.input_size)
    return None


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable
