# liris-temporal

Self-contained reference implementation of **Experiment 1** in *Bidirectional
Mamba Models for Childhood Facial Emotion Recognition*.

Adult experts trained on CK+ and MMI are adapted to the children corpus
LIRIS-CSE by updating only their classification heads. Per-emotion fusion
weights are fitted on video-grouped development folds and frozen before the
blind test on two held-out children. The wavelet packing is **cross-temporal**:
each descriptor channel is decomposed along time, never across channels.

This repository contains everything needed to rebuild the Experiment 1 tables
except the corpora themselves, which cannot be redistributed (see
[`docs/DATA.md`](docs/DATA.md)).

## Headline results

LIRIS-CSE blind test: 2,399 sequences from 43 videos of two held-out children
(S11–S12); five classes. Accuracy (%) and UAR; ensemble row is seed 42.

| System | Sequence acc / UAR | Video soft acc / UAR | Video hard acc / UAR |
|---|---|---|---|
| BiMamba scratch | 58.02 / 0.5074 | 69.77 / 0.6174 | 69.77 / 0.6174 |
| MMI expert, head-only | 66.03 / 0.6159 | 62.79 / 0.6090 | 65.12 / 0.6290 |
| CK+ expert, head-only | 63.28 / 0.5126 | 72.09 / 0.6014 | 72.09 / 0.6014 |
| **Class-specific fusion (MMI + CK+)** | **67.32 / 0.6228** | **74.42 / 0.6624** | **72.09 / 0.6481** |

Across three seeds the ensemble reaches 66.28 / 0.6105 (sequence),
72.09 / 0.6424 (soft) and 70.54 / 0.6329 (hard).

The paired video bootstrap on hard voting gives accuracy differences of
+2.33, +6.98 and 0.00 points against scratch, MMI and CK+, but every 95 %
interval includes zero. The result is descriptive, not a claim of broad
statistical superiority on 43 videos from two children.

## What you can verify without the data

The corpora cannot be redistributed, so retraining is not possible without
access. Two things are:

```bash
python scripts/verify_tables.py     # CPU only, no data, no checkpoints
pytest -q                           # unit tests on synthetic fixtures
```

`results/probs/` ships the score matrices behind every table (one `.npy` per
system and seed, plus `reference.npz` with the labels and pseudonymous clip
ids). `verify_tables.py` recomputes the internal baselines, the per-class
ensemble report, the three-seed metrics, the fusion equation and the paired
bootstrap, and exits non-zero on any mismatch. This is the check that shows the
paper numbers follow from the code's output.

Re-running the pipeline reproduces the **procedure**, not the exact figures:
training is stochastic and the CUDA kernels are not bit-deterministic. The
matrices in `results/probs/` are the record of the run that produced the paper.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"              # packing, fusion, metrics, tests (CPU)
```

For GPU training install a CUDA build of PyTorch and the Mamba kernels; see
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

Training BiMamba additionally requires the `mamba_ssm` CUDA kernels, built
against your CUDA toolkit. Packing, fusion, evaluation, the bootstrap and all
tests run on CPU.

## Quick start

```bash
export LIRIS_DATA_ROOT=/path/to/Extractions_CK_MMI
export LIRIS_CACHE=/path/to/cache
export LIRIS_OUT=/path/to/runs

# 1. Pack the five target classes and the two source corpora
liris-pack --data "$LIRIS_DATA_ROOT/30FPS/CK_PyFeat" \
    --labels "$LIRIS_DATA_ROOT/labels_CK_MMI/ckplus_emotions_metadata.csv" \
    --out "$LIRIS_CACHE/ck_f353" --representation all
liris-pack --data "$LIRIS_DATA_ROOT/30FPS/MMI_PyFeat" \
    --labels "$LIRIS_DATA_ROOT/labels_CK_MMI/mmi_emotions_metadata.csv" \
    --out "$LIRIS_CACHE/mmi_f353" --representation all
liris-pack --data "$LIRIS_DATA_ROOT/30FPS/LIRIS_PyFeat" \
    --labels splits/liris_train_split.csv \
    --out "$LIRIS_CACHE/liris_train_f353" --representation all
liris-pack --data "$LIRIS_DATA_ROOT/30FPS/LIRIS_PyFeat" \
    --labels splits/liris_test_split.csv \
    --out "$LIRIS_CACHE/liris_test_f353" --representation all

# 2. Train the adult sources (BiMamba-4, 30 epochs, selection on UAR)
liris-train-source --cache "$LIRIS_CACHE/ck_f353" \
    --classes Anger,Disgust,Fear,Happiness,Sadness,Surprise \
    --backbone bimamba --n-layers 4 --folds 5 --epochs 30 \
    --out "$LIRIS_OUT/ck_bimamba4"
liris-train-source --cache "$LIRIS_CACHE/mmi_f353" \
    --classes Anger,Disgust,Fear,Happiness,Sadness,Surprise \
    --backbone bimamba --n-layers 4 --folds 5 --epochs 30 \
    --out "$LIRIS_OUT/mmi_bimamba4"

# 3. Head-only adaptation to LIRIS
liris-adapt --source "$LIRIS_OUT/ck_bimamba4/model.pt" \
    --train-cache "$LIRIS_CACHE/liris_train_f353" \
    --test-cache "$LIRIS_CACHE/liris_test_f353" \
    --classes Disgust,Fear,Happiness,Sadness,Surprise \
    --regime head_only --seeds 42,1,2 --folds 5 --epochs 20 \
    --lr 1e-4 --head-init random \
    --out "$LIRIS_OUT/transfer_ck"
liris-adapt --source "$LIRIS_OUT/mmi_bimamba4/model.pt" \
    --train-cache "$LIRIS_CACHE/liris_train_f353" \
    --test-cache "$LIRIS_CACHE/liris_test_f353" \
    --classes Disgust,Fear,Happiness,Sadness,Surprise \
    --regime head_only --seeds 42,1,2 --folds 5 --epochs 20 \
    --lr 2e-5 --head-init transfer --class-weights --frozen-eval \
    --out "$LIRIS_OUT/transfer_mmi"

# 4. Fit per-emotion weights on OOF, evaluate on the blind test
liris-ensemble \
    --mmi-oof "$LIRIS_OUT/transfer_mmi/oof_predictions_seed42.npz" \
    --ck-oof  "$LIRIS_OUT/transfer_ck/oof_predictions_seed42.npz" \
    --mmi-test "$LIRIS_OUT/transfer_mmi/test_predictions_seed42.npz" \
    --ck-test  "$LIRIS_OUT/transfer_ck/test_predictions_seed42.npz" \
    --out "$LIRIS_OUT/ensemble_seed42"
```

The full recipe, including the scratch baseline, the three seeds and the
bootstrap, is in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Design notes

**Cross-temporal, never cross-channel.** The Haar transform runs along time for
each descriptor channel over a 16-frame window, giving 16 coefficients per
channel and 353 features per step (22 channels plus timestamp). Applying it
across channels would treat the enumeration of action units as a signal, which
it is not.

**Subject-disjoint target.** S1–S10 are used for training and development;
S11 and S12 are never seen during training, early stopping or weight fitting.

**Head-only adaptation.** The adult encoder is frozen. Only the five-class head
is trained on the LIRIS training partition; development folds are grouped by
video and the epoch is selected on pooled out-of-fold video UAR.

**Class-specific fusion.** For each emotion `c`, the fused score is a convex
combination of the MMI and CK+ experts with weights fitted on out-of-fold
probabilities from the training children and frozen before test.

## Repository layout

```
src/liris_temporal/     packing, data, models, training, transfer, fusion, evaluation, stats, CLI
splits/                 LIRIS S1–S10 / S11–S12 lists + liris_metadata.csv
results/probs/          score matrices and reference labels behind every table
results/tables/         CSV tables used by the paper
scripts/verify_tables.py
docs/                   PROTOCOL, DATA, RESULTS, REPRODUCIBILITY
tests/                  unit tests on synthetic fixtures (no corpora needed)
```

## Dataset sources

LIRIS-CSE, CK+, MMI and DFEW are cited in
[`docs/DATASETS.md`](docs/DATASETS.md); no recordings are redistributed. The
LIRIS-CSE identifier table is in [`splits/liris_metadata.csv`](splits/liris_metadata.csv).

## Citation and licence

Code is released under Apache-2.0 (see [`LICENSE`](LICENSE)). The corpora keep
their own terms; see [`docs/DATA.md`](docs/DATA.md). Citation metadata is in
[`CITATION.cff`](CITATION.cff).

The code, split tables and score matrices are available in this repository at
https://github.com/WilliamsContreras1971/liris-temporal.
