"""Paired clustered bootstrap over videos.

The resampling unit is the video, not the sequence: overlapping windows of the
same recording are not independent observations.  The same resampled videos are
used for the ensemble and for each baseline, so the difference is paired.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, recall_score


def _scores(targets: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)) * 100.0,
        "uar": float(
            recall_score(targets, predictions, average="macro", zero_division=0)
        )
        * 100.0,
    }


def paired_video_bootstrap(
    targets: Sequence[int],
    ensemble: Sequence[int],
    baseline: Sequence[int],
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Bootstrap the ensemble-minus-baseline difference over videos.

    Returns, per metric, the observed difference (``delta``), the 2.5/97.5
    percentiles of the resampled differences and the fraction of resamples with
    a positive difference (``p_win``).  ``delta`` is the observed value, not the
    bootstrap mean, so it matches the table it belongs to.
    """
    targets = np.asarray(targets, dtype=np.int64)
    ensemble = np.asarray(ensemble, dtype=np.int64)
    baseline = np.asarray(baseline, dtype=np.int64)
    if not (len(targets) == len(ensemble) == len(baseline)):
        raise ValueError("targets and both prediction arrays must have the same length")
    if len(targets) < 2:
        raise ValueError("need at least two videos")

    observed_ensemble = _scores(targets, ensemble)
    observed_baseline = _scores(targets, baseline)
    observed = {
        metric: observed_ensemble[metric] - observed_baseline[metric]
        for metric in ("accuracy", "uar")
    }

    rng = np.random.default_rng(seed)
    n_videos = len(targets)
    deltas = {"accuracy": [], "uar": []}
    wins = {"accuracy": 0, "uar": 0}
    for _ in range(n_resamples):
        index = rng.integers(0, n_videos, size=n_videos)
        ensemble_scores = _scores(targets[index], ensemble[index])
        baseline_scores = _scores(targets[index], baseline[index])
        for metric in ("accuracy", "uar"):
            delta = ensemble_scores[metric] - baseline_scores[metric]
            deltas[metric].append(delta)
            if delta > 0:
                wins[metric] += 1

    summary: Dict[str, Dict[str, float]] = {}
    for metric, values in deltas.items():
        array = np.asarray(values, dtype=float)
        summary[metric] = {
            "delta": float(observed[metric]),
            "ci_low": float(np.percentile(array, 2.5)),
            "ci_high": float(np.percentile(array, 97.5)),
            "p_win": wins[metric] / float(n_resamples),
        }
    return summary


def format_bootstrap(summary: Dict[str, Dict[str, float]]) -> str:
    header = f"{'metric':<10} {'delta':>8} {'95% CI':>22} {'P(win)':>7}"
    lines = [header, "-" * len(header)]
    for metric, values in summary.items():
        interval = f"[{values['ci_low']:+.2f}, {values['ci_high']:+.2f}]"
        lines.append(
            f"{metric:<10} {values['delta']:+8.2f} {interval:>22} {values['p_win']:7.2f}"
        )
    return "\n".join(lines)
