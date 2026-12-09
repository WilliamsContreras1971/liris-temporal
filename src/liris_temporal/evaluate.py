"""Sequence- and video-level evaluation.

Video aggregation follows the manuscript: hard voting counts sequence winners,
soft voting averages class scores, and the 43 videos are the unit of the
clustered bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np

from sklearn.metrics import accuracy_score, f1_score, recall_score


@dataclass
class VideoResult:
    clip_ids: List[str]
    targets: np.ndarray
    predictions: np.ndarray
    probabilities: np.ndarray

    def __len__(self) -> int:
        return len(self.clip_ids)


def sequence_metrics(targets: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "uar": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(targets, predictions, average="weighted", zero_division=0)),
        "n": int(len(targets)),
    }


def aggregate_videos(
    probabilities: np.ndarray,
    targets: Sequence[int],
    clip_ids: Sequence[str],
    rule: str,
) -> VideoResult:
    """Aggregate sequence predictions into one decision per video."""
    if rule not in ("soft", "hard"):
        raise ValueError("rule must be 'soft' or 'hard'")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    targets = np.asarray(targets)
    clip_ids = np.asarray(clip_ids)

    unique = list(dict.fromkeys(clip_ids.tolist()))
    video_targets = []
    video_predictions = []
    video_probabilities = []
    for clip in unique:
        mask = clip_ids == clip
        local_targets = np.unique(targets[mask])
        if len(local_targets) != 1:
            raise ValueError(f"clip {clip} has inconsistent labels: {local_targets}")
        video_targets.append(int(local_targets[0]))
        if rule == "soft":
            mean = probabilities[mask].mean(axis=0)
            video_probabilities.append(mean)
            video_predictions.append(int(mean.argmax()))
        else:
            winners = probabilities[mask].argmax(axis=1)
            counts = np.bincount(winners, minlength=probabilities.shape[1])
            video_predictions.append(int(counts.argmax()))
            video_probabilities.append(probabilities[mask].mean(axis=0))

    return VideoResult(
        clip_ids=unique,
        targets=np.asarray(video_targets, dtype=np.int64),
        predictions=np.asarray(video_predictions, dtype=np.int64),
        probabilities=np.asarray(video_probabilities),
    )


def evaluate_system(
    name: str,
    probabilities: np.ndarray,
    targets: Sequence[int],
    clip_ids: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Return sequence, video-soft and video-hard metrics for one system."""
    probabilities = np.asarray(probabilities)
    sequence = sequence_metrics(targets, probabilities.argmax(axis=1))
    result: Dict[str, Dict[str, float]] = {"sequence": sequence}
    for rule in ("soft", "hard"):
        video = aggregate_videos(probabilities, targets, clip_ids, rule)
        result[f"video_{rule}"] = sequence_metrics(video.targets, video.predictions)
    result["sequence"]["name"] = name  # type: ignore[assignment]
    return result


def format_report(rows: Iterable[Dict[str, object]]) -> str:
    header = f"{'System':<34} {'level':<12} {'acc':>7} {'uar':>7} {'f1w':>7}"
    lines = [header, "-" * len(header)]
    for row in rows:
        for level in ("sequence", "video_soft", "video_hard"):
            metrics = row[level]  # type: ignore[index]
            lines.append(
                f"{row['name']:<34} {level:<12} {metrics['accuracy'] * 100:7.2f} "
                f"{metrics['uar']:7.4f} {metrics['f1_weighted']:7.4f}"
            )
    return "\n".join(lines)
