# Released result artefacts

- `tables/` contains the CSV tables used by the paper. Every aggregate is
  recomputed by `scripts/verify_tables.py`; the soft-voting bootstrap is
  regenerated and checked by `scripts/bootstrap_soft.py`.
- `probs/` contains the score matrices behind those tables:
  - `reference.npz`: integer targets, pseudonymous clip ids, class list.
  - `scratch_s42.npy`: LIRIS-only BiMamba baseline (seed 42).
  - `mmi_s{42,1,2}.npy`: MMI expert, head-only adaptation.
  - `ck_s{42,1,2}.npy`: CK+ expert, head-only adaptation.
  - `ensemble_s{42,1,2}.npy`: class-specific fusion.

The arrays have shape `(2399, 5)` and hold softmax probabilities; no frames,
names or raw recordings are included. The clip ids are the pseudonymous LIRIS
video identifiers used by the split files.
