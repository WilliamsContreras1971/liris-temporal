# Protocol — Experiment 1 (LIRIS-CSE)

## Question

Do adult facial-expression experts transfer to children, and can a
class-specific late fusion of two adult experts improve on either expert or on
a childhood-only model?

## Target corpus

LIRIS-CSE, five classes: Disgust, Fear, Happiness, Sadness, Surprise. Anger is
excluded because the working subset contains a single sample. The study-specific
split is subject-disjoint:

| Partition | Children | Videos | Sequences |
|---|---|---|---|
| Train / development (S1–S10) | 10 | 153 | 8,674 |
| Blind test (S11–S12) | 2 | 43 | 2,399 |

The 196 working videos are listed in `splits/liris_train_split.csv` and
`splits/liris_test_split.csv`. S11 and S12 are never used for training, early
stopping or fusion-weight fitting.

## Representation

- 20 AUs + valence/arousal = 22 channels.
- Akima interpolation: 4× (30 → 120 equivalent FPS on CK+/LIRIS; 25 → 100 on MMI).
- Four-level Haar `db1`, `periodization`, applied **along time** per channel.
- Window 16, stride 8, sequence 32, 16 coefficients per channel.
- 22 × 16 + timestamp = **353 features per step**.

The transform never runs across channels.

## Sources and adaptation

- **CK+** and **MMI** experts: BiMamba-4, six adult classes, five source folds,
  30 epochs with early stopping on UAR; final model fitted on all source
  sequences for the mean best epoch.
- **Scratch**: BiMamba-4 trained on the LIRIS S1–S10 partition only.
- **Head-only adaptation**: the source encoder is frozen; the five-class head is
  trained on the 153 LIRIS training videos. Development uses five video-grouped
  folds within S1–S10; the epoch is selected on pooled out-of-fold video UAR.
- CK+ uses the S0 recipe (random head, no class weights, lr 1e-4).
- MMI uses the S3 recipe (transfer head, inverse-frequency class weights,
  frozen-eval backbone, lr 2e-5).

## Fusion

For each emotion `c`:

```
P_hat(v,c) = (w_MMI(c) * P_MMI(v,c) + w_CK(c) * P_CK(v,c)) / (w_MMI(c) + w_CK(c))
```

with `w_MMI(c) + w_CK(c) = 1`. Weights are fitted by coordinate ascent on
out-of-fold video UAR from S1–S10 and frozen before S11–S12. Three training
seeds (42, 1, 2) are reported.

## Evaluation

- **UAR** (macro recall) is the primary metric; accuracy and weighted F1 are
  reported.
- Sequence-level metrics use 2,399 sequences.
- Video-level soft voting averages class scores; hard voting counts sequence
  winners. The 43 videos are the unit of the paired bootstrap.
- The bootstrap resamples videos with replacement (B = 1,000) and recomputes the
  ensemble-minus-baseline difference; intervals are descriptive and conditional
  on two test children.
