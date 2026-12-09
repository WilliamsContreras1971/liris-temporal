"""Corpus construction, caching and label encoding.

The I/O helpers (CSV discovery, clip-key normalisation, Akima interpolation) are
taken from ``wavelet-au`` so that the temporal pipeline is byte-for-byte the
same one that produced the published temporal results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

from .core_path import core
from .packing import build_sequences, packed_dim


@dataclass
class Corpus:
    sequences: np.ndarray  # (n, seq_len, features)
    labels: List[str]
    subjects: List[str]
    files: List[str]

    def __len__(self) -> int:
        return int(self.sequences.shape[0])


def clip_sequences(
    path: Path,
    preprocess,
    representation: str,
):
    """Pack one descriptor CSV into its sequences and return the channel count."""
    reference = core()
    frame = reference.read_table(path)
    if frame.empty:
        return np.empty((0, preprocess.seq_len, 1)), 0
    columns = reference.feature_columns(frame, preprocess.include_va)
    interpolated = reference.interpolate_akima(frame[columns], preprocess)
    matrix = interpolated[columns].to_numpy(dtype=float)
    timestamps = interpolated["timestamp"].to_numpy(dtype=float)
    packed = build_sequences(
        matrix,
        timestamps,
        window=preprocess.window,
        seq_len=preprocess.seq_len,
        stride=preprocess.stride,
        wavelet=preprocess.wavelet,
        level=preprocess.level,
        mode=preprocess.mode,
        representation=representation,
    )
    return packed, len(columns)


def _load_label_file(path: Path):
    """Load labels and subjects with the same key function used for CSV paths.

    ``core.load_label_file`` canonicalises with ``canonical_key``, which applies
    ``Path.stem`` twice and drops dotted suffixes such as ``_int0.5``.  Some
    filenames contain that pattern, so both sides use ``base_clip_key`` here to
    keep ``..._int0.5.mp4`` matched to ``..._int0.5.csv``.
    """
    reference = core()
    frame = pd.read_csv(path)
    lower = {str(column).lower(): column for column in frame.columns}
    file_column = lower.get("file") or lower.get("csv_filename") or lower.get("filename")
    label_column = lower.get("label") or lower.get("emotion_name") or lower.get("emotion")
    if file_column is None or label_column is None:
        raise ValueError(f"{path} needs a file column and a label column")
    subject_column = lower.get("subject")
    labels: Dict[str, str] = {}
    groups: Dict[str, str] = {}
    for _, row in frame.iterrows():
        key = reference.base_clip_key(row[file_column])
        labels[key] = str(row[label_column]).strip()
        if subject_column:
            groups[key] = str(row[subject_column]).strip()
    return labels, groups


def build_corpus(
    data_dir: str | Path,
    labels_csv: Optional[str | Path],
    preprocess,
    representation: str,
    cache_dir: Optional[str | Path] = None,
) -> Corpus:
    """Pack every labelled descriptor file under ``data_dir``."""
    reference = core()
    root = Path(data_dir)
    labels_path = Path(labels_csv) if labels_csv else None

    cache_path = Path(cache_dir) if cache_dir is not None else None
    if cache_path is not None:
        meta_path = cache_path / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            expected = {
                "representation": representation,
                "window": preprocess.window,
                "seq_len": preprocess.seq_len,
                "stride": preprocess.stride,
                "level": preprocess.level,
                "interp": preprocess.interp,
                "include_va": preprocess.include_va,
            }
            if all(meta.get(key) == value for key, value in expected.items()):
                return Corpus(
                    sequences=np.load(cache_path / "X.npy"),
                    labels=np.load(cache_path / "labels.npy", allow_pickle=True).tolist(),
                    subjects=np.load(cache_path / "subjects.npy", allow_pickle=True).tolist(),
                    files=np.load(cache_path / "files.npy", allow_pickle=True).tolist(),
                )

    if labels_path is None:
        raise ValueError("labels_csv is required for transfer experiments")
    labels_lookup, groups_lookup = _load_label_file(labels_path)

    files = reference.select_variants(reference.discover_csv_files(root))
    sequences = []
    labels: List[str] = []
    subjects: List[str] = []
    used: List[str] = []
    n_channels = 0
    for path in tqdm(files, desc=f"Packing {root.name}", unit="file"):
        label = labels_lookup.get(reference.base_clip_key(path))
        if label is None:
            continue
        packed, channels = clip_sequences(path, preprocess, representation)
        if len(packed) == 0:
            continue
        if n_channels == 0:
            n_channels = channels
        elif channels != n_channels:
            raise ValueError(
                f"inconsistent channel count in {path.name}: {channels} vs {n_channels}"
            )
        sequences.append(packed.astype(np.float32, copy=False))
        labels.extend([label] * len(packed))
        subjects.extend([groups_lookup.get(reference.base_clip_key(path), "unknown")] * len(packed))
        used.extend([path.name] * len(packed))

    if not sequences:
        raise ValueError("no sequences produced; check the data directory and labels")

    corpus = Corpus(
        sequences=np.concatenate(sequences, axis=0),
        labels=labels,
        subjects=subjects,
        files=used,
    )
    expected_dim = packed_dim(n_channels, preprocess.window, preprocess.level, representation) + 1
    if corpus.sequences.shape[2] != expected_dim:
        raise ValueError(
            f"unexpected feature width {corpus.sequences.shape[2]}, expected {expected_dim}"
        )

    if cache_path is not None:
        cache_path.mkdir(parents=True, exist_ok=True)
        np.save(cache_path / "X.npy", corpus.sequences)
        np.save(cache_path / "labels.npy", np.asarray(corpus.labels, dtype=object))
        np.save(cache_path / "subjects.npy", np.asarray(corpus.subjects, dtype=object))
        np.save(cache_path / "files.npy", np.asarray(corpus.files, dtype=object))
        (cache_path / "meta.json").write_text(
            json.dumps(
                {
                    "representation": representation,
                    "window": preprocess.window,
                    "seq_len": preprocess.seq_len,
                    "stride": preprocess.stride,
                    "level": preprocess.level,
                    "interp": preprocess.interp,
                    "include_va": preprocess.include_va,
                    "data": str(root.resolve()),
                    "labels": str(labels_path.resolve()),
                },
                indent=2,
            )
        )
    return corpus


def encode_labels(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    """Map label strings to a fixed class order; unknown labels raise."""
    index = {name: position for position, name in enumerate(classes)}
    encoded = []
    for label in labels:
        if label not in index:
            raise ValueError(f"label {label!r} not in the class list {list(classes)}")
        encoded.append(index[label])
    return np.asarray(encoded, dtype=np.int64)


def clip_groups(files: Sequence[str]) -> np.ndarray:
    """Canonical clip key per sequence, used to keep videos in one fold."""
    reference = core()
    return np.asarray([reference.base_clip_key(name) for name in files], dtype=object)


def class_counts(labels: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def load_corpus(cache_path: str | Path) -> Corpus:
    """Load a corpus written by :func:`build_corpus`."""
    root = Path(cache_path)
    meta = root / "meta.json"
    if not meta.is_file():
        raise FileNotFoundError(f"no corpus cache at {root}")
    return Corpus(
        sequences=np.load(root / "X.npy"),
        labels=np.load(root / "labels.npy", allow_pickle=True).tolist(),
        subjects=np.load(root / "subjects.npy", allow_pickle=True).tolist(),
        files=np.load(root / "files.npy", allow_pickle=True).tolist(),
    )
