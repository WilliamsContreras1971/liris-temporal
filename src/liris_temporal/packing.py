"""Temporal multiresolution packing.

One sequence step is a *window* of ``window`` frames.  For every descriptor
channel the window is decomposed with a four-level Haar DWT along time; the
selected subbands are concatenated channel by channel, and a normalised
timestamp is prepended by :func:`build_sequences`.

Band indices follow ``pywt.wavedec``: ``0 = cA4, 1 = cD4, 2 = cD3, 3 = cD2,
4 = cD1``.  The two representations used in the protocol are:

* ``all``     -> ``(0, 1, 2, 3, 4)``: 16 coefficients per channel (``f353``).
* ``reduced`` -> ``(0, 2, 4)``: ``cA4 + cD3 + cD1``, 11 per channel (``f243``).
* ``none``    -> raw window, frame-major (the compute-matched baseline).

This module is a thin, auditable layer over ``pywt``; the reference
implementation in ``wavelet-au`` is used for the channel-axis and raw cases and
as the parity oracle in the tests.
"""

from __future__ import annotations

import numpy as np
import pywt

from .core_path import core

BAND_SETS = {
    "all": (0, 1, 2, 3, 4),
    "reduced": (0, 2, 4),
    "none": None,
}
REPRESENTATIONS = tuple(BAND_SETS)


def coefficient_lengths(level: int) -> list[int]:
    """Length of ``[cA_L, cD_L, cD_{L-1}, ..., cD_1]`` for a window of ``2**L``."""
    if level < 0:
        raise ValueError("level must be >= 0")
    return [1] + [2 ** (index - 1) for index in range(1, level + 1)]


def bands_for(representation: str):
    """Return the band index tuple for a representation name."""
    try:
        return BAND_SETS[representation]
    except KeyError as error:
        raise ValueError(
            f"representation must be one of {REPRESENTATIONS}, got {representation!r}"
        ) from error


def coefficients_per_channel(level: int, representation: str) -> int:
    bands = bands_for(representation)
    if bands is None:
        raise ValueError("raw representation has no per-channel coefficient count")
    lengths = coefficient_lengths(level)
    return int(sum(lengths[index] for index in bands))


def packed_dim(n_channels: int, window: int, level: int, representation: str) -> int:
    """Features produced by one window, before the timestamp."""
    if representation == "none":
        return int(n_channels * window)
    return int(n_channels * coefficients_per_channel(level, representation))


def pack_window(
    window: np.ndarray,
    wavelet: str,
    level: int,
    mode: str,
    representation: str,
) -> np.ndarray:
    """Pack one ``(frames, channels)`` block into a flat feature vector."""
    window = np.array(window, dtype=float, copy=True)
    if window.ndim != 2:
        raise ValueError(f"window must be 2-D (frames x channels), got {window.shape}")
    bands = bands_for(representation)
    if bands is None:
        return window.reshape(-1)

    expected = coefficient_lengths(level)
    if len(bands) and max(bands) >= len(expected):
        raise ValueError(
            f"band index {max(bands)} out of range for level={level} "
            f"(available 0..{len(expected) - 1})"
        )

    packed = []
    for channel in range(window.shape[1]):
        coefficients = pywt.wavedec(window[:, channel], wavelet, level=level, mode=mode)
        packed.append(np.concatenate([coefficients[index] for index in bands]))
    return np.concatenate(packed)


def extract_features(
    window: np.ndarray,
    wavelet: str,
    level: int,
    mode: str,
    representation: str,
) -> np.ndarray:
    """Packing with non-finite values replaced by zero."""
    packed = pack_window(window, wavelet, level, mode, representation)
    return np.nan_to_num(packed, nan=0.0, posinf=0.0, neginf=0.0)


def build_sequences(
    matrix: np.ndarray,
    timestamps: np.ndarray,
    window: int,
    seq_len: int,
    stride: int,
    wavelet: str,
    level: int,
    mode: str,
    representation: str,
) -> np.ndarray:
    """Two-stage sliding window: wavelet window, then sequence of windows.

    The layout is identical to ``wavelet-au.core.build_sequences``: each step is
    one packed window, and the timestamp channel is normalised within the
    sequence.
    """
    if len(matrix) < window:
        columns = packed_dim(matrix.shape[1], window, level, representation) + 1
        return np.empty((0, seq_len, columns), dtype=float)

    packed = []
    starts = []
    for start in range(0, len(matrix) - window + 1):
        block = matrix[start : start + window]
        packed.append(extract_features(block, wavelet, level, mode, representation))
        starts.append(float(timestamps[start]))

    windows = np.asarray(packed, dtype=float)
    window_times = np.asarray(starts, dtype=float)

    sequences = []
    for index in range(0, len(windows) - seq_len + 1, stride):
        block = windows[index : index + seq_len]
        times = window_times[index : index + seq_len]
        if len(times) > 1:
            span = float(times.max() - times.min())
            times = (times - times.min()) / (span + 1e-8)
        else:
            times = np.zeros_like(times)
        sequences.append(np.concatenate([times.reshape(-1, 1), block], axis=1))

    if not sequences:
        columns = windows.shape[1] + 1
        return np.empty((0, seq_len, columns), dtype=float)
    return np.asarray(sequences, dtype=float)


def parity_with_reference(window: np.ndarray, level: int = 4) -> float:
    """Max absolute difference against ``wavelet-au`` for the ``all`` bands."""
    reference = core().wavelet_transform(
        window,
        core().PreprocessConfig(window=window.shape[0], level=level, axis="temporal"),
    )
    ours = pack_window(window, "db1", level, "periodization", "all")
    return float(np.max(np.abs(reference - ours)))
