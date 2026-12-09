"""Class-specific late fusion and weight selection.

The manuscript fuses the two adult experts per class:

    P(c) = (w_MMI(c) * P_MMI(c) + w_CK(c) * P_CK(c)) / (w_MMI(c) + w_CK(c))

with ``w_MMI(c) + w_CK(c) = 1``.  The weights are selected on the training
children (S1-S10) by maximising **video-level** UAR, then frozen for S11-S12.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .evaluate import aggregate_videos, sequence_metrics


def fuse(
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    weights_a: Sequence[float],
    weights_b: Sequence[float],
) -> np.ndarray:
    """Per-class weighted average of two score matrices."""
    probabilities_a = np.asarray(probabilities_a, dtype=np.float64)
    probabilities_b = np.asarray(probabilities_b, dtype=np.float64)
    weights_a = np.asarray(weights_a, dtype=np.float64)
    weights_b = np.asarray(weights_b, dtype=np.float64)
    denominator = weights_a + weights_b
    if np.any(denominator <= 0):
        raise ValueError("per-class weights must sum to a positive value")
    return (probabilities_a * weights_a + probabilities_b * weights_b) / denominator


def video_uar(
    probabilities: np.ndarray,
    targets: Sequence[int],
    clip_ids: Sequence[str],
    rule: str = "soft",
) -> float:
    video = aggregate_videos(probabilities, targets, clip_ids, rule)
    return float(sequence_metrics(video.targets, video.predictions)["uar"])


def select_weights(
    probabilities_a: np.ndarray,
    probabilities_b: np.ndarray,
    targets: Sequence[int],
    clip_ids: Sequence[str],
    grid: Sequence[float] | None = None,
    passes: int = 2,
    rule: str = "soft",
) -> Tuple[np.ndarray, float]:
    """Coordinate ascent on video-level UAR for the per-class weights of A.

    Returns ``(weights_a, best_uar)``; ``weights_b = 1 - weights_a``.
    """
    if grid is None:
        grid = np.linspace(0.0, 1.0, 11)
    n_classes = np.asarray(probabilities_a).shape[1]
    weights = np.full(n_classes, 0.5, dtype=np.float64)

    def score(candidate: np.ndarray) -> float:
        return video_uar(
            fuse(probabilities_a, probabilities_b, candidate, 1.0 - candidate),
            targets,
            clip_ids,
            rule=rule,
        )

    best = score(weights)
    for _ in range(passes):
        improved = False
        for index in range(n_classes):
            for value in grid:
                candidate = weights.copy()
                candidate[index] = float(value)
                candidate_score = score(candidate)
                if candidate_score > best + 1e-9:
                    best = candidate_score
                    weights = candidate
                    improved = True
        if not improved:
            break
    return weights, best


def fuse_many(
    probabilities: Sequence[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    """Per-class weighted average of ``K`` score matrices.

    ``weights`` has shape ``(K, n_classes)`` and is normalised per class, so the
    fused scores are a convex combination for every emotion.
    """
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probabilities], axis=0)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (stacked.shape[0], stacked.shape[-1]):
        raise ValueError("weights must have shape (n_components, n_classes)")
    denominator = weights.sum(axis=0)
    if np.any(denominator <= 0):
        raise ValueError("every class needs a positive total weight")
    return np.einsum("knc,kc->nc", stacked, weights) / denominator[None, :]


def simplex_grid(n_components: int, step: float = 0.25) -> list[list[float]]:
    """All compositions of 1 into ``n_components`` parts on a fixed grid."""
    steps = int(round(1.0 / step))
    if abs(steps * step - 1.0) > 1e-9:
        raise ValueError("step must divide 1 exactly")
    results: list[list[float]] = []

    def walk(prefix: list[int], remaining: int) -> None:
        if len(prefix) == n_components - 1:
            results.append([value * step for value in prefix + [remaining]])
            return
        for value in range(remaining + 1):
            walk(prefix + [value], remaining - value)

    walk([], steps)
    return results


def select_weights_many(
    probabilities: Sequence[np.ndarray],
    targets: Sequence[int],
    clip_ids: Sequence[str],
    step: float = 0.25,
    passes: int = 2,
    rule: str = "soft",
) -> Tuple[np.ndarray, float]:
    """Coordinate ascent on video-level UAR over a per-class simplex.

    ``probabilities`` is a list of ``K`` score matrices; the returned weights have
    shape ``(K, n_classes)`` and sum to one for every class.
    """
    n_components = len(probabilities)
    n_classes = np.asarray(probabilities[0]).shape[1]
    grid = simplex_grid(n_components, step)
    weights = np.full((n_components, n_classes), 1.0 / n_components)

    def score(candidate: np.ndarray) -> float:
        return video_uar(
            fuse_many(probabilities, candidate), targets, clip_ids, rule=rule
        )

    best = score(weights)
    for _ in range(passes):
        improved = False
        for index in range(n_classes):
            for combination in grid:
                candidate = weights.copy()
                candidate[:, index] = combination
                candidate_score = score(candidate)
                if candidate_score > best + 1e-9:
                    best = candidate_score
                    weights = candidate
                    improved = True
        if not improved:
            break
    return weights, best
