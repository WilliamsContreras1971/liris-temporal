#!/usr/bin/env python
"""Recompute the Experiment 1 tables from the shipped score matrices.

This is the reviewer-facing check: it needs no corpora, no checkpoints and no
GPU. It fails with a non-zero exit code if any aggregate differs from the CSV
that accompanies the paper.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liris_temporal.evaluate import aggregate_videos, evaluate_system  # noqa: E402
from liris_temporal.stats import paired_video_bootstrap  # noqa: E402

TOL = 1e-6
PROBS = ROOT / "results" / "probs"
TABLES = ROOT / "results" / "tables"


def read_csv(name: str) -> list[dict]:
    with (TABLES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float, label: str) -> None:
    if abs(float(actual) - float(expected)) > TOL:
        raise AssertionError(f"{label}: got {actual!r}, expected {expected!r}")


def main() -> int:
    reference = np.load(PROBS / "reference.npz", allow_pickle=True)
    targets = reference["targets"]
    clip_ids = reference["clip_ids"]
    classes = list(reference["classes"])

    systems = {
        name: np.load(PROBS / f"{name}_s42.npy")
        for name in ("scratch", "mmi", "ck", "ensemble")
    }

    # 1. Internal baselines.
    for row in read_csv("internal_baselines.csv"):
        metrics = evaluate_system(row["system"], systems[row["system"]], targets, clip_ids)[
            row["level"]
        ]
        for key in ("accuracy", "uar", "f1_weighted"):
            close(metrics[key], row[key], f"{row['system']}/{row['level']}/{key}")
    print("internal_baselines.csv: OK")

    # 2. Per-class ensemble report.
    for row in read_csv("ensemble_per_class.csv"):
        rule = "soft" if row["level"] == "video_soft" else "hard"
        video = aggregate_videos(systems["ensemble"], targets, clip_ids, rule)
        index = classes.index(row["class"])
        precision, recall, f1, support = precision_recall_fscore_support(
            video.targets, video.predictions, labels=[index], zero_division=0
        )
        close(precision[0], row["precision"], f"{row['level']}/{row['class']}/precision")
        close(recall[0], row["recall"], f"{row['level']}/{row['class']}/recall")
        close(f1[0], row["f1"], f"{row['level']}/{row['class']}/f1")
        if int(support[0]) != int(row["support"]):
            raise AssertionError(f"{row['level']}/{row['class']}/support")
    print("ensemble_per_class.csv: OK")

    # 3. Three-seed ensemble metrics.
    for seed in (42, 1, 2):
        result = evaluate_system(
            "ensemble", np.load(PROBS / f"ensemble_s{seed}.npy"), targets, clip_ids
        )
        for level in ("sequence", "video_soft", "video_hard"):
            row = next(
                r
                for r in read_csv("ensemble_seeds.csv")
                if int(r["seed"]) == seed and r["level"] == level
            )
            close(result[level]["accuracy"], row["accuracy"], f"s{seed}/{level}/acc")
            close(result[level]["uar"], row["uar"], f"s{seed}/{level}/uar")
    print("ensemble_seeds.csv: OK")

    # 4. Fusion weights reproduce the shipped ensemble matrices.
    for seed in (42, 1, 2):
        rows = [r for r in read_csv("fusion_weights.csv") if int(r["seed"]) == seed]
        weights_mmi = np.array([float(r["w_mmi"]) for r in rows])
        weights_ck = np.array([float(r["w_ck"]) for r in rows])
        fused = (
            np.load(PROBS / f"mmi_s{seed}.npy") * weights_mmi
            + np.load(PROBS / f"ck_s{seed}.npy") * weights_ck
        ) / (weights_mmi + weights_ck)
        shipped = np.load(PROBS / f"ensemble_s{seed}.npy")
        if not np.allclose(fused, shipped, atol=1e-6):
            raise AssertionError(f"fusion weights do not reproduce ensemble_s{seed}.npy")
    print("fusion_weights.csv: OK")

    # 5. Paired video bootstrap on hard voting.
    ensemble = aggregate_videos(systems["ensemble"], targets, clip_ids, "hard")
    for row in read_csv("paired_bootstrap.csv"):
        baseline = aggregate_videos(systems[row["baseline"]], targets, clip_ids, "hard")
        summary = paired_video_bootstrap(
            ensemble.targets, ensemble.predictions, baseline.predictions
        )[row["metric"]]
        for key in ("delta", "ci_low", "ci_high", "p_win"):
            close(summary[key], row[key], f"{row['baseline']}/{row['metric']}/{key}")
    print("paired_bootstrap.csv: OK")

    print("\nAll tables verified from results/probs/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
