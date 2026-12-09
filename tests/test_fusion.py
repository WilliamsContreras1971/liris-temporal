"""Class-specific fusion tests."""

from __future__ import annotations

import numpy as np

from liris_temporal.fusion import fuse, fuse_many, select_weights, simplex_grid


def test_equal_weights_are_the_mean():
    a = np.array([[0.8, 0.2], [0.3, 0.7]])
    b = np.array([[0.4, 0.6], [0.9, 0.1]])
    fused = fuse(a, b, [0.5, 0.5], [0.5, 0.5])
    assert np.allclose(fused, (a + b) / 2)


def test_fusion_selects_complementary_experts():
    # Class 0: A is right, B is wrong. Class 1: the reverse.
    # At equal weights every video ties and argmax picks class 0, so class 1
    # is lost; per-class weights must recover both.
    n_videos, per_video, n_classes = 20, 2, 2
    targets = np.repeat([0, 1], n_videos // 2)
    clips = np.repeat(np.arange(n_videos), per_video)
    targets = np.repeat(targets, per_video)
    a = np.tile([0.9, 0.1], (len(targets), 1))
    b = np.tile([0.1, 0.9], (len(targets), 1))
    for index, label in enumerate(targets):
        if label == 1:
            a[index] = [0.1, 0.9]
            b[index] = [0.9, 0.1]
    weights, best = select_weights(a, b, targets, clips)
    assert best > 0.99
    assert weights[0] > weights[1]


def test_fuse_many_uniform_is_mean():
    a = np.array([[0.6, 0.4], [0.2, 0.8]])
    b = np.array([[0.3, 0.7], [0.9, 0.1]])
    c = np.array([[0.5, 0.5], [0.4, 0.6]])
    weights = np.full((3, 2), 1.0 / 3.0)
    fused = fuse_many([a, b, c], weights)
    assert np.allclose(fused, (a + b + c) / 3.0)


def test_simplex_grid_sums_to_one():
    for components in (2, 3, 4):
        grid = simplex_grid(components, 0.25)
        assert grid
        for combination in grid:
            assert len(combination) == components
            assert abs(sum(combination) - 1.0) < 1e-9
