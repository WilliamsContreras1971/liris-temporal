"""Packing tests: dimensions, layout and parity with the frozen reference."""

from __future__ import annotations

import numpy as np

from liris_temporal.packing import (
    build_sequences,
    coefficient_lengths,
    packed_dim,
    pack_window,
    parity_with_reference,
)


def test_coefficient_lengths():
    assert coefficient_lengths(4) == [1, 1, 2, 4, 8]
    assert sum(coefficient_lengths(4)) == 16


def test_packed_dimensions():
    assert packed_dim(22, 16, 4, "all") == 352
    assert packed_dim(22, 16, 4, "reduced") == 242
    assert packed_dim(22, 16, 4, "none") == 352


def test_parity_with_reference():
    rng = np.random.default_rng(0)
    window = rng.normal(size=(16, 22))
    assert parity_with_reference(window, level=4) < 1e-9


def test_reduced_is_a_subset_of_all():
    rng = np.random.default_rng(1)
    window = rng.normal(size=(16, 22))
    all_bands = pack_window(window, "db1", 4, "periodization", "all")
    reduced = pack_window(window, "db1", 4, "periodization", "reduced")
    assert all_bands.shape == (352,)
    assert reduced.shape == (242,)
    # cA4 is the first coefficient of the first channel in both layouts.
    assert np.isclose(all_bands[0], reduced[0])


def test_build_sequences_shape():
    rng = np.random.default_rng(2)
    matrix = rng.normal(size=(40, 22))
    timestamps = np.arange(40) / 120.0
    sequences = build_sequences(matrix, timestamps, 16, 8, 4, "db1", 4, "periodization", "all")
    assert sequences.shape == (5, 8, 353)
    assert np.all(sequences[:, :, 0] >= 0.0)
    assert np.all(sequences[:, :, 0] <= 1.0)
