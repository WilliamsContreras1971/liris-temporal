"""Training loops for source experts and adapted heads.

Selection is always on UAR.  Two loops coexist:

* :func:`fit` for the source experts and the final adapted model (early stopping
  or a fixed budget).
* :func:`train_fixed_with_curve` for adaptation cross-validation: it trains a
  fixed number of epochs and keeps the validation probabilities of every epoch,
  so the epoch can be chosen on the **pooled** out-of-fold UAR instead of on a
  noisy single fold.

``head_only=True`` keeps the frozen backbone in evaluation mode (dropout off)
while the head trains; this is the stabilised adaptation regime.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .core_path import core


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    best_metrics: Optional[Dict[str, float]]
    history: List[Dict[str, float]] = field(default_factory=list)
    best_state: Optional[Dict[str, torch.Tensor]] = None


@dataclass
class CurveResult:
    probabilities: np.ndarray  # (epochs, n, n_classes)
    targets: np.ndarray
    history: List[Dict[str, float]] = field(default_factory=list)


def class_weights(targets: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights, computed on the training fold only."""
    counts = np.bincount(np.asarray(targets), minlength=n_classes).astype(np.float64)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def make_loader(
    sequences: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    augment: bool,
    seed: int,
    indices: Optional[np.ndarray] = None,
) -> DataLoader:
    dataset = core().SequenceDataset(
        sequences, labels, augment=augment, seed=seed, indices=indices
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        drop_last=False,
    )


def _train_mode(model: nn.Module, head_only: bool) -> None:
    if head_only:
        model.eval()
        model.head.train()
    else:
        model.train()


def _criterion(class_weights_tensor: Optional[torch.Tensor], device) -> nn.Module:
    weight = None
    if class_weights_tensor is not None:
        weight = class_weights_tensor.to(device)
    return nn.CrossEntropyLoss(weight=weight)


def train_one_epoch(
    model, loader, optimizer, criterion, device, head_only: bool = False
) -> tuple[float, float]:
    _train_mode(model, head_only)
    total_loss = 0.0
    correct = 0
    total = 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(targets)
        correct += int((logits.argmax(1) == targets).sum())
        total += len(targets)
    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def predict_loader(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for features, targets in loader:
        logits = model(features.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        targets_all.append(targets.numpy())
    return np.concatenate(probabilities), np.concatenate(targets_all)


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device) -> tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total = 0
    predictions: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        logits = model(features)
        total_loss += float(criterion(logits, targets).item()) * len(targets)
        predictions.append(logits.argmax(1).cpu().numpy())
        targets_all.append(targets.cpu().numpy())
        total += len(targets)
    y_pred = np.concatenate(predictions) if predictions else np.empty(0, dtype=int)
    y_true = np.concatenate(targets_all) if targets_all else np.empty(0, dtype=int)
    return total_loss / max(1, total), core().compute_metrics(y_true, y_pred)


def _optimizer(model: nn.Module, lr: float, weight_decay: float):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 30,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    patience: int = 7,
    monitor: str = "uar",
    fixed_epochs: bool = False,
    class_weights_tensor: Optional[torch.Tensor] = None,
    head_only: bool = False,
) -> FitResult:
    if monitor not in ("uar", "f1", "accuracy", "loss"):
        raise ValueError("monitor must be uar, f1, accuracy or loss")
    optimizer = _optimizer(model, lr, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = _criterion(class_weights_tensor, device)

    best_score = float("-inf")
    best_epoch = 0
    best_metrics: Optional[Dict[str, float]] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    stale = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device, head_only=head_only
        )
        val_loss, metrics = evaluate_loss(model, val_loader, criterion, device)
        scheduler.step()

        score = {
            "loss": -val_loss,
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1_weighted"],
            "uar": metrics["uar"],
        }[monitor]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": metrics["accuracy"],
                "val_uar": metrics["uar"],
                "val_f1_weighted": metrics["f1_weighted"],
            }
        )

        if fixed_epochs:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        elif score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    return FitResult(
        best_epoch=best_epoch,
        best_score=best_score,
        best_metrics=best_metrics,
        history=history,
        best_state=best_state,
    )


def train_fixed_with_curve(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    class_weights_tensor: Optional[torch.Tensor] = None,
    head_only: bool = False,
) -> CurveResult:
    """Train a fixed budget and record validation probabilities per epoch."""
    optimizer = _optimizer(model, lr, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = _criterion(class_weights_tensor, device)

    curves: List[np.ndarray] = []
    history: List[Dict[str, float]] = []
    targets = np.empty(0, dtype=int)
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device, head_only=head_only
        )
        probabilities, targets = predict_loader(model, val_loader, device)
        curves.append(probabilities)
        metrics = core().compute_metrics(targets, probabilities.argmax(axis=1))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_accuracy": metrics["accuracy"],
                "val_uar": metrics["uar"],
                "val_f1_weighted": metrics["f1_weighted"],
            }
        )
        scheduler.step()

    return CurveResult(
        probabilities=np.stack(curves, axis=0), targets=targets, history=history
    )


def restore(model: nn.Module, state: Dict[str, torch.Tensor]) -> nn.Module:
    model.load_state_dict(state)
    return model


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    sequences: np.ndarray,
    device,
    batch_size: int = 32,
    n_augments: int = 10,
    noise_std: float = 0.02,
    seed: int = 42,
) -> np.ndarray:
    """Test-time augmentation for the temporal classifier.

    One clean pass plus ``n_augments`` noisy passes; each augmented pass adds
    Gaussian noise (sd ``noise_std``) and drops 10 % of the time steps, then the
    softmax outputs are averaged. Seeds are fixed to 42 as in the original.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model.eval()
    dataset = core().SequenceDataset(sequences, np.zeros(len(sequences), dtype=int))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    outputs = []
    for features, _ in loader:
        features = features.to(device)
        probabilities = [torch.softmax(model(features), dim=1).cpu().numpy()]
        for _ in range(n_augments):
            noise = torch.randn_like(features) * noise_std
            keep = (
                torch.rand(features.shape[0], features.shape[1], 1, device=device) > 0.1
            ).float()
            probabilities.append(
                torch.softmax(model((features + noise) * keep), dim=1).cpu().numpy()
            )
        outputs.append(np.mean(probabilities, axis=0))
    return np.concatenate(outputs, axis=0)
