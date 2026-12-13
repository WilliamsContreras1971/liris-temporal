# LIRIS-CSE identifier metadata

`splits/liris_metadata.csv` is the compact split artefact for reviewers:

| Column | Meaning |
|---|---|
| `video_id` | Pseudonymous LIRIS video identifier (no file extension) |
| `child_id` | Pseudonymous child identifier S1–S12 |
| `emotion` | One of Disgust, Fear, Happiness, Sadness, Surprise |
| `partition` | `train` (S1–S10) or `test` (S11–S12) |

It contains **196 rows** (153 train, 43 test), 10 training children and 2 test
children. The partitions are child-disjoint. Only identifiers, labels and the
split assignment are included: no frames, audio, video files, names or contact
data.

The file is released under the LIRIS-CSE terms as a split/identifier table. The
underlying recordings remain subject to the original corpus licence and are not
redistributed here.

`liris_train_split.csv` and `liris_test_split.csv` are the files consumed by
`liris-pack`; `liris_metadata.csv` is the human-readable union for reviewers.

## Table 1 — LIRIS-CSE distribution

Reproduced from Table 1 of the manuscript: subject demographics and video-clip
distribution across emotion classes. S11 and S12 form the blind,
subject-independent test set; both belong to the unconstrained *home* recording
regime. The counts match `liris_metadata.csv`.

| Partition | Subject | Condition | Age | Sex | Disgust | Fear | Happiness | Sadness | Surprise | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | S1 | Controlled | 9 | M | 2 | 0 | 5 | 1 | 4 | 12 |
| | S2 | Controlled | 5 | M | 0 | 4 | 2 | 1 | 6 | 13 |
| | S3 | Controlled | 6 | M | 0 | 1 | 5 | 3 | 6 | 15 |
| | S4 | Controlled | 10 | F | 0 | 3 | 11 | 2 | 1 | 17 |
| | S5 | Controlled | 12 | F | 1 | 1 | 4 | 1 | 9 | 16 |
| | S6 | Controlled | 7 | F | 1 | 0 | 6 | 2 | 2 | 11 |
| | S7 | Controlled | 6 | M | 0 | 1 | 5 | 2 | 6 | 14 |
| | S8 | Home | 4 | F | 2 | 9 | 6 | 4 | 2 | 23 |
| | S9 | Home | 7 | F | 0 | 2 | 8 | 4 | 4 | 18 |
| | S10 | Home | 7 | F | 0 | 5 | 0 | 2 | 7 | 14 |
| | | *subtotal* | **7.30** | 6F/4M | **6** | **26** | **52** | **22** | **47** | **153** |
| Test | S11 | Home | 8 | F | 3 | 5 | 6 | 5 | 5 | 24 |
| | S12 | Home | 7 | M | 0 | 3 | 8 | 3 | 5 | 19 |
| | | *subtotal* | **7.50** | 1F/1M | **3** | **8** | **14** | **8** | **10** | **43** |
| | | Total | **7.33** | 7F/5M | **9** | **34** | **66** | **30** | **57** | **196** |

Subtotal ages are participant means. Overall median age: 7; range: 4–12 years.

