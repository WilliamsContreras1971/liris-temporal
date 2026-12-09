# Reproducibility

## Environment

- Ubuntu 24.04, RTX 3080 (10 GB), i9-12900K, 64 GB RAM.
- Python 3.9–3.11; PyTorch 2.1.2 with CUDA 12.1.
- `mamba-ssm 2.2.2`, `causal-conv1d 1.3.0.post1`.
- PyFeat 2.1.1 descriptor tables at 30 FPS (the paper's `30FPS` exports).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev,train]"
pip install causal-conv1d==1.3.0.post1 mamba-ssm==2.2.2
```

## Pack the corpora

The command is identical for CK+, MMI, LIRIS-train and LIRIS-test; only the
paths and labels change.

```bash
liris-pack --data /path/to/CK_PyFeat \
    --labels /path/to/ckplus_emotions_metadata.csv \
    --out runs/ck_f353 --representation all

liris-pack --data /path/to/MMI_PyFeat \
    --labels /path/to/mmi_emotions_metadata.csv \
    --out runs/mmi_f353 --representation all

liris-pack --data /path/to/LIRIS_PyFeat \
    --labels splits/liris_train_split.csv \
    --out runs/liris_train_f353 --representation all

liris-pack --data /path/to/LIRIS_PyFeat \
    --labels splits/liris_test_split.csv \
    --out runs/liris_test_f353 --representation all
```

`--representation all` is the 353-feature temporal representation used in the
paper. `reduced` (243) and `none` (raw) are historical ablations; they are not
used for the Experiment 1 tables.

## Source experts

CK+ and MMI: six classes, five source folds, 30 epochs with early stopping on
UAR, final model on all source sequences for the mean best epoch.

```bash
for CORPUS in ck mmi; do
  liris-train-source --cache runs/${CORPUS}_f353 \
      --classes Anger,Disgust,Fear,Happiness,Sadness,Surprise \
      --backbone bimamba --n-layers 4 --folds 5 --epochs 30 --patience 7 \
      --out runs/${CORPUS}_bimamba4
done
```

The checkpoints used for the paper are BiMamba-4 with 603,397 parameters.

## Scratch baseline

```bash
liris-train-source --cache runs/liris_train_f353 \
    --classes Disgust,Fear,Happiness,Sadness,Surprise \
    --backbone bimamba --n-layers 4 --folds 1 --epochs 40 \
    --out runs/liris_scratch

liris-evaluate --checkpoint runs/liris_scratch/model.pt \
    --test-cache runs/liris_test_f353 --out runs/liris_scratch_test
```

`liris-evaluate` writes sequence and video-level metrics. The released
`results/probs/scratch_s42.npy` is the score matrix behind the scratch row.

## Head-only adaptation

Five video-grouped folds inside S1–S10, fixed 20 epochs, epoch selected on pooled
out-of-fold video UAR. Three seeds.

```bash
liris-adapt --source runs/ck_bimamba4/model.pt \
    --train-cache runs/liris_train_f353 --test-cache runs/liris_test_f353 \
    --classes Disgust,Fear,Happiness,Sadness,Surprise \
    --regime head_only --seeds 42,1,2 --folds 5 --epochs 20 --lr 1e-4 \
    --head-init random --out runs/transfer_ck

liris-adapt --source runs/mmi_bimamba4/model.pt \
    --train-cache runs/liris_train_f353 --test-cache runs/liris_test_f353 \
    --classes Disgust,Fear,Happiness,Sadness,Surprise \
    --regime head_only --seeds 42,1,2 --folds 5 --epochs 20 --lr 2e-5 \
    --head-init transfer --class-weights --frozen-eval \
    --out runs/transfer_mmi
```

MMI uses the S3 recipe (lower learning rate, class weights, transfer head,
frozen-eval backbone); CK+ uses S0. The recipe difference was selected on
training-only OOF evidence.

## Fusion and final tables

Fit class-specific weights on OOF and freeze before test. Repeat for each seed by
changing the four `*_seed*.npz` paths.

```bash
liris-ensemble \
    --mmi-oof runs/transfer_mmi/oof_predictions_seed42.npz \
    --ck-oof  runs/transfer_ck/oof_predictions_seed42.npz \
    --mmi-test runs/transfer_mmi/test_predictions_seed42.npz \
    --ck-test  runs/transfer_ck/test_predictions_seed42.npz \
    --out runs/ensemble_seed42
```

The released `results/probs/` contains the score matrices for seeds 42, 1 and 2
and the reference labels. No checkpoint is required to verify the tables:

```bash
python scripts/verify_tables.py
pytest -q
```

`verify_tables.py` recomputes the internal baselines, per-class report, seed
metrics, fusion equation and paired bootstrap from those matrices. Training a
fresh model reproduces the procedure, not the exact figures: CUDA kernels and
data order are not bit-deterministic.
