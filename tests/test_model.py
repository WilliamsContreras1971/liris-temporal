"""Model and head-adaptation tests (CPU only)."""

from __future__ import annotations

import torch

from liris_temporal.core_path import core
from liris_temporal.models import (
    BiGRUMHAP,
    MultiHeadAttentionPooling,
    build_model,
    parameter_counts,
)
from liris_temporal.transfer import adapt, replace_head, set_regime


def _config(**overrides):
    base = dict(gru_hidden=48, gru_layers=2, attention_heads=4, dropout=0.3)
    base.update(overrides)
    return core().ModelConfig(**base)


def test_attention_pooling_shape():
    pool = MultiHeadAttentionPooling(96, 4, 0.0)
    out = pool(torch.randn(3, 32, 96))
    assert out.shape == (3, 96)


def test_gru_mhap_forward():
    model = BiGRUMHAP(353, 6, _config())
    logits = model(torch.randn(2, 32, 353))
    assert logits.shape == (2, 6)


def test_replace_head_to_five_classes():
    model = BiGRUMHAP(353, 6, _config())
    replace_head(model, 5)
    assert model.head[-1].out_features == 5
    assert model(torch.randn(1, 32, 353)).shape == (1, 5)


def test_head_only_regime_freezes_backbone():
    model = BiGRUMHAP(353, 6, _config())
    replace_head(model, 5)
    total, trainable = set_regime(model, "head_only")
    head = sum(parameter.numel() for parameter in model.head.parameters())
    assert trainable == head
    assert trainable < total


def test_build_model_registry():
    model = build_model("gru_mhap", 243, 5, _config())
    assert model(torch.randn(1, 32, 243)).shape == (1, 5)
    assert parameter_counts(model)[0] > 0


def test_gru_unfreeze_regimes():
    model = BiGRUMHAP(353, 6, _config())
    replace_head(model, 5)
    head = sum(parameter.numel() for parameter in model.head.parameters())
    total, head_only = set_regime(model, "head_only")
    total2, one_layer = set_regime(model, "unfreeze_1")
    total3, two_layers = set_regime(model, "unfreeze_2")
    assert head_only == head
    assert head_only < one_layer < two_layers <= total
    assert total == total2 == total3


def test_transfer_head_init_copies_source_rows():
    source = BiGRUMHAP(353, 6, _config())
    with torch.no_grad():
        source.head[-1].weight.copy_(torch.arange(6 * 32).reshape(6, 32).float())
        source.head[-1].bias.copy_(torch.arange(6).float())
    target = BiGRUMHAP(353, 6, _config())
    adapted = adapt(
        source.state_dict(),
        target,
        5,
        "head_only",
        source_classes=["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise"],
        target_classes=["Disgust", "Fear", "Happiness", "Sadness", "Surprise"],
        head_init="transfer",
    )
    for index in range(5):
        assert torch.equal(adapted.head[-1].weight[index], source.head[-1].weight[index + 1])
        assert adapted.head[-1].bias[index] == source.head[-1].bias[index + 1]
