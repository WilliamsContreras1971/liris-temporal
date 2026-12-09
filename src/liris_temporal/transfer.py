"""Head-only adaptation and layer-unfreezing regimes.

The source expert has six output classes (Anger included).  Adaptation replaces
the final linear layer with a five-class head and trains only the parameters
selected by the regime:

* ``head_only``      -> nothing but the new head (the default).
* ``unfreeze_1``     -> head + last block.
* ``unfreeze_2``     -> head + last two blocks.

For BiMamba the blocks live in ``model.layers``; for the recurrent backbones
there is no equivalent block list, so only ``head_only`` is supported and the
caller is told explicitly.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

REGIMES = ("head_only", "unfreeze_1", "unfreeze_2", "unfreeze_3")


def freeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def unfreeze(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = True


def replace_head(model: nn.Module, n_classes: int) -> int:
    """Replace the final classification layer; return the head width."""
    if not hasattr(model, "head"):
        raise ValueError("model has no 'head' attribute")
    head = model.head
    final = head[-1] if isinstance(head, nn.Sequential) else head
    if not isinstance(final, nn.Linear):
        raise ValueError("the last head module is not a Linear layer")
    width = int(final.in_features)
    new_layer = nn.Linear(width, n_classes)
    if isinstance(head, nn.Sequential):
        head[-1] = new_layer
    else:  # pragma: no cover - defensive
        model.head = new_layer
    return width


def last_blocks(model: nn.Module) -> nn.ModuleList:
    blocks = getattr(model, "layers", None)
    if not isinstance(blocks, nn.ModuleList):
        raise ValueError(
            "this backbone exposes no 'layers' ModuleList; only head_only is supported"
        )
    return blocks


def _unfreeze_last_gru_layers(model: nn.Module, count: int) -> None:
    """Unfreeze the top ``count`` GRU layers by parameter name (PyTorch layout)."""
    gru = getattr(model, "gru", None)
    if not isinstance(gru, nn.GRU):
        raise ValueError("model exposes neither 'layers' nor a GRU encoder")
    if count > gru.num_layers:
        raise ValueError(f"cannot unfreeze {count} GRU layers; model has {gru.num_layers}")
    suffixes = tuple(f"_l{index}" for index in range(gru.num_layers - count, gru.num_layers))
    for name, parameter in model.named_parameters():
        if any(suffix in name for suffix in suffixes):
            parameter.requires_grad = True


def set_regime(model: nn.Module, regime: str) -> Tuple[int, int]:
    """Freeze/unfreeze according to ``regime``; return (total, trainable) params."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}, got {regime!r}")
    freeze_all(model)
    unfreeze(model.head)
    if regime != "head_only":
        count = int(regime.rsplit("_", 1)[1])
        blocks = getattr(model, "layers", None)
        if isinstance(blocks, nn.ModuleList):
            if count > len(blocks):
                raise ValueError(f"cannot unfreeze {count} blocks; model has {len(blocks)}")
            for block in blocks[-count:]:
                unfreeze(block)
        elif isinstance(getattr(model, "gru", None), nn.GRU):
            _unfreeze_last_gru_layers(model, count)
        else:  # pragma: no cover - defensive
            raise ValueError("this backbone supports only the head_only regime")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable


def adapt(
    source_state: Dict[str, torch.Tensor],
    model: nn.Module,
    n_classes: int,
    regime: str,
    source_classes=None,
    target_classes=None,
    head_init: str = "random",
    class_map=None,
) -> nn.Module:
    """Load a source expert, swap the head and apply the freezing regime.

    ``head_init='transfer'`` copies the source logits for the target classes
    (dropping Anger) instead of re-initialising the final layer at random.
    ``class_map`` maps a target class to a differently named source class, for
    example ``{'Frustration': 'Anger'}``.
    """
    if head_init not in ("random", "transfer"):
        raise ValueError("head_init must be 'random' or 'transfer'")
    class_map = class_map or {}
    model.load_state_dict(source_state)
    head = model.head
    final = head[-1] if isinstance(head, nn.Sequential) else head
    old_weight = final.weight.detach().clone()
    old_bias = final.bias.detach().clone() if final.bias is not None else None
    replace_head(model, n_classes)
    if head_init == "transfer":
        if source_classes is None or target_classes is None:
            raise ValueError("transfer head init needs source_classes and target_classes")
        source_index = {name: index for index, name in enumerate(source_classes)}
        new_final = model.head[-1] if isinstance(model.head, nn.Sequential) else model.head
        with torch.no_grad():
            for target_index, name in enumerate(target_classes):
                origin_name = class_map.get(name, name)
                if origin_name not in source_index:
                    raise ValueError(
                        f"target class {name!r} (source {origin_name!r}) missing from the source classes"
                    )
                origin = source_index[origin_name]
                new_final.weight[target_index].copy_(old_weight[origin])
                if old_bias is not None:
                    new_final.bias[target_index].copy_(old_bias[origin])
    set_regime(model, regime)
    return model


def head_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {name: value for name, value in model.state_dict().items() if name.startswith("head.")}
