"""Video aggregation and bootstrap tests."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, recall_score

from liris_temporal.evaluate import aggregate_videos, evaluate_system
from liris_temporal.stats import paired_video_bootstrap


def _toy():
    # three clips, four sequences, three classes
    clip_ids = ["a", "a", "b", "c"]
    targets = [0, 0, 1, 2]
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    return probabilities, targets, clip_ids


def test_hard_and_soft_aggregation():
    probabilities, targets, clip_ids = _toy()
    hard = aggregate_videos(probabilities, targets, clip_ids, "hard")
    soft = aggregate_videos(probabilities, targets, clip_ids, "soft")
    assert len(hard) == 3
    assert list(hard.predictions) == [0, 1, 2]
    assert list(hard.targets) == [0, 1, 2]
    assert list(soft.predictions) == [0, 1, 2]


def test_evaluate_system_levels():
    probabilities, targets, clip_ids = _toy()
    result = evaluate_system("toy", probabilities, targets, clip_ids)
    assert set(result) == {"sequence", "video_soft", "video_hard"}
    assert result["sequence"]["accuracy"] == 1.0


def test_bootstrap_delta_is_observed_difference():
    rng = np.random.default_rng(0)
    targets = rng.integers(0, 3, size=43)
    ensemble = targets.copy()
    baseline = np.zeros_like(targets)
    summary = paired_video_bootstrap(targets, ensemble, baseline, n_resamples=200, seed=42)
    expected_acc = (
        accuracy_score(targets, ensemble) - accuracy_score(targets, baseline)
    ) * 100
    expected_uar = (
        recall_score(targets, ensemble, average="macro", zero_division=0)
        - recall_score(targets, baseline, average="macro", zero_division=0)
    ) * 100
    assert np.isclose(summary["accuracy"]["delta"], expected_acc, atol=1e-6)
    assert np.isclose(summary["uar"]["delta"], expected_uar, atol=1e-6)
    assert summary["accuracy"]["ci_low"] <= summary["accuracy"]["ci_high"]
    assert 0.0 <= summary["accuracy"]["p_win"] <= 1.0
