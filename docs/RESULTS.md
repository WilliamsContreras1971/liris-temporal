# Results — Experiment 1

All values are recomputed by `scripts/verify_tables.py` from
`results/probs/`. Accuracy is in percent; UAR and F1 are on a 0–1 scale.

## Internal baselines

2,399 sequences / 43 videos from S11–S12. Seed 42.

| System | Sequence acc | Sequence F1 | Sequence UAR | Video-soft acc | Video-soft F1 | Video-soft UAR | Video-hard acc | Video-hard F1 | Video-hard UAR |
|---|---|---|---|---|---|---|---|---|---|
| BiMamba scratch | 58.02 | 0.5848 | 0.5074 | 69.77 | 0.6793 | 0.6174 | 69.77 | 0.6793 | 0.6174 |
| MMI expert (head-only) | 66.03 | 0.6716 | 0.6159 | 62.79 | 0.6240 | 0.6090 | 65.12 | 0.6518 | 0.6290 |
| CK+ expert (head-only) | 63.28 | 0.6140 | 0.5126 | 72.09 | 0.6882 | 0.6014 | 72.09 | 0.6882 | 0.6014 |
| **MMI + CK+ fusion** | **67.32** | **0.6743** | **0.6228** | **74.42** | **0.7297** | **0.6624** | **72.09** | **0.7109** | **0.6481** |

The ensemble improves on scratch by 9.30 accuracy points and 0.1154 UAR at
sequence level. At video level, soft voting has the highest UAR; hard voting has
a lower UAR but the same accuracy as CK+ alone.

## Per-class ensemble report

Seed 42; soft and hard video voting. Support is the number of test videos.

| Class | Soft Prec. | Soft Rec. | Soft F1 | Support | Hard Prec. | Hard Rec. | Hard F1 | Support |
|---|---|---|---|---|---|---|---|---|
| Disgust | 1.00 | 0.33 | 0.50 | 3 | 1.00 | 0.33 | 0.50 | 3 |
| Fear | 0.75 | 0.38 | 0.50 | 8 | 0.75 | 0.38 | 0.50 | 8 |
| Happiness | 0.76 | 0.93 | 0.84 | 14 | 0.75 | 0.86 | 0.80 | 14 |
| Sadness | 1.00 | 0.88 | 0.93 | 8 | 1.00 | 0.88 | 0.93 | 8 |
| Surprise | 0.57 | 0.80 | 0.67 | 10 | 0.53 | 0.80 | 0.64 | 10 |

The support is small: one video changes a class recall by 0.125 in Fear/Sadness
and by 0.10 in Surprise. These per-class counts are descriptive.

## Three training seeds

| Seed | Sequence acc | Sequence UAR | Soft acc | Soft UAR | Hard acc | Hard UAR |
|---|---|---|---|---|---|---|
| 42 | 67.32 | 0.6228 | 74.42 | 0.6624 | 72.09 | 0.6481 |
| 1 | 68.49 | 0.6275 | 74.42 | 0.6624 | 72.09 | 0.6481 |
| 2 | 63.03 | 0.5813 | 67.44 | 0.6024 | 67.44 | 0.6024 |
| **Mean** | **66.28** | **0.6105** | **72.09** | **0.6424** | **70.54** | **0.6329** |

The seed spread is 5.5 accuracy points at sequence level and 6.8 at video level;
the seed-42 table is not a stable point estimate by itself.

## Class-specific fusion weights

Seed 42 weights used for the main table; seeds 1 and 2 show the variability.

| Class | Seed 42 `w_MMI` | Seed 42 `w_CK` | Seeds 1/2 `w_MMI` |
|---|---|---|---|
| Disgust | 0.90 | 0.10 | 0.80, 0.90 |
| Fear | 0.00 | 1.00 | 0.50, 0.50 |
| Happiness | 0.50 | 0.50 | 0.60, 0.50 |
| Sadness | 0.40 | 0.60 | 0.60, 0.60 |
| Surprise | 0.50 | 0.50 | 0.20, 0.50 |

Fear moves from CK+-only to 50/50 across seeds, and Surprise from 0.20 to 0.50
MMI. The table illustrates the procedure, not a stable emotion ranking.
Full weights: `results/tables/fusion_weights.csv`.

## Paired video bootstrap

Hard voting, B = 1,000, resampling the 43 videos with replacement. Differences
are ensemble minus baseline; intervals are 2.5–97.5 percentiles.

| Baseline | Δ accuracy | 95% CI | P(win) | Δ UAR | 95% CI | P(win) |
|---|---|---|---|---|---|---|
| BiMamba scratch | +2.33 | [−9.30, +16.28] | 0.59 | +3.07 | [−8.46, +15.24] | 0.72 |
| MMI expert | +6.98 | [−6.98, +20.99] | 0.76 | +1.90 | [−15.69, +17.72] | 0.62 |
| CK+ expert | 0.00 | [−6.98, +6.98] | 0.35 | +4.67 | [−5.46, +20.00] | 0.63 |

Every interval includes zero. The point estimates favour the ensemble, but the
evidence is descriptive on 43 videos from two children; the bootstrap does not
remove dependence between videos of the same child.

## Paired video bootstrap: soft voting

Same protocol as the hard-voting table: B = 1,000, the 43 videos are resampled
with replacement, and the same indices are used for the ensemble and the
baseline in every replicate (seed 42). Soft-voting predictions are the argmax of
the mean sequence probabilities.

| Baseline | Δ accuracy | 95% CI | P(win) | Δ UAR | 95% CI | P(win) |
|---|---|---|---|---|---|---|
| BiMamba scratch | +4.65 | [−4.65, +16.34] | 0.753 | +4.50 | [−6.12, +16.67] | 0.775 |
| MMI expert | +11.63 | [−2.33, +25.64] | 0.912 | +5.33 | [−11.24, +20.72] | 0.757 |
| CK+ expert | +2.33 | [−4.65, +11.63] | 0.617 | +6.10 | [−4.46, +20.50] | 0.759 |

The observed differences are recomputed directly from the soft-voting
predictions and verified by `scripts/bootstrap_soft.py`; the same script writes
`results/tables/paired_bootstrap_soft.csv` and `.json`.

## Files

| File | Content |
|---|---|
| `results/tables/internal_baselines.csv` | table above |
| `results/tables/ensemble_per_class.csv` | per-class precision/recall/F1 |
| `results/tables/ensemble_seeds.csv` | seed-level metrics |
| `results/tables/fusion_weights.csv` | weights by seed |
| `results/tables/paired_bootstrap.csv` | bootstrap summary |
| `results/probs/` | score matrices and reference labels |
