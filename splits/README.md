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
