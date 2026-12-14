#!/usr/bin/env python
"""Paired video bootstrap for soft voting, Experiment 1.

Protocol (same as the hard-voting table): B = 1000, videos resampled with
replacement, the same 43 videos and the same indices for the ensemble and the
baseline in every replicate (seed 42). The video prediction under soft voting
is the argmax of the mean sequence probabilities.

Usage:
    python scripts/bootstrap_soft.py          # write CSV/JSON
    python scripts/bootstrap_soft.py --check  # verify expected deltas only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from liris_temporal.evaluate import aggregate_videos  # noqa: E402
from liris_temporal.stats import paired_video_bootstrap  # noqa: E402

PROBS = ROOT / "results" / "probs"
TABLES = ROOT / "results" / "tables"
B = 1000
SEED = 42
EXPECTED = {
    "scratch": {"accuracy": 4.65, "uar": 4.50},
    "mmi": {"accuracy": 11.63, "uar": 5.34},
    "ck": {"accuracy": 2.33, "uar": 6.10},
}
BASELINES = ("scratch", "mmi", "ck")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing files")
    args = parser.parse_args(argv)

    reference = np.load(PROBS / "reference.npz", allow_pickle=True)
    targets = reference["targets"]
    clip_ids = reference["clip_ids"]

    probabilities = {
        name: np.load(PROBS / f"{name}_s42.npy")
        for name in ("scratch", "mmi", "ck", "ensemble")
    }
    # Soft voting: mean sequence probabilities, then argmax per video.
    videos = {
        name: aggregate_videos(prob, targets, clip_ids, "soft")
        for name, prob in probabilities.items()
    }
    ensemble = videos["ensemble"]

    rows = []
    for baseline in BASELINES:
        summary = paired_video_bootstrap(
            ensemble.targets,
            ensemble.predictions,
            videos[baseline].predictions,
            n_resamples=B,
            seed=SEED,
        )
        for metric in ("accuracy", "uar"):
            values = summary[metric]
            observed = values["delta"]
            expected = EXPECTED[baseline][metric]
            if abs(observed - expected) > 0.01:
                raise AssertionError(
                    f"{baseline}/{metric}: observed {observed:.4f}, expected {expected}"
                )
            rows.append(
                {
                    "baseline": baseline,
                    "metric": metric,
                    "delta_pp": observed,
                    "ci95_low_pp": values["ci_low"],
                    "ci95_high_pp": values["ci_high"],
                    "p_win": values["p_win"],
                    "n_resamples": B,
                    "seed": SEED,
                    "voting": "soft",
                    "ensemble": "seed42",
                    "script": "scripts/bootstrap_soft.py",
                }
            )

    metadata = {
        "experiment": "Experiment 1 (LIRIS-CSE)",
        "comparison": "ensemble seed 42 minus baseline",
        "voting": "soft",
        "n_sequences": int(len(targets)),
        "n_videos": int(len(ensemble)),
        "n_resamples": B,
        "seed": SEED,
        "resampling": "paired video bootstrap; same 43 videos and same indices for ensemble and baseline in every replicate",
        "probs": "results/probs",
        "script": "scripts/bootstrap_soft.py",
        "results": rows,
    }

    if args.check:
        print("Soft-voting bootstrap: expected observed deltas verified.")
        return 0

    TABLES.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (TABLES / "paired_bootstrap_soft.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (TABLES / "paired_bootstrap_soft.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    for row in rows:
        print(
            f"{row['baseline']:>8} {row['metric']:<9} "
            f"delta={row['delta_pp']:+7.2f} pp "
            f"CI=[{row['ci95_low_pp']:+7.2f}, {row['ci95_high_pp']:+7.2f}] "
            f"P(win)={row['p_win']:.3f}"
        )
    print(f"\nWrote {TABLES / 'paired_bootstrap_soft.csv'}")
    print(f"Wrote {TABLES / 'paired_bootstrap_soft.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
