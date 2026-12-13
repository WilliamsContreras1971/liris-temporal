# Data access

No corpus, extracted descriptor table or model checkpoint is redistributed in
this repository. The score matrices in `results/probs/` are model outputs over
pseudonymous clip ids; they contain no frames, names or raw recordings.

## LIRIS-CSE

LIRIS-CSE is distributed by the LIRIS laboratory for scientific research. Access
and terms must be obtained from the original providers. We use 196 videos from
12 children, five classes, with pseudonymous identifiers S1–S12 assigned for this
study. The split lists in `splits/` contain only video names, labels and the
pseudonymous subject id. `splits/liris_metadata.csv` is the compact
reviewer-facing union: `video_id,child_id,emotion,partition` for all 196 videos
(153 train / 43 test, 10/2 children, child-disjoint). No frames or recordings
are included; see [`splits/README.md`](../splits/README.md).

## CK+ and MMI

CK+ and MMI are used as adult source corpora under their own research terms.
They are not redistributed here. The working descriptors are the 30 FPS PyFeat
tables used in the paper.

## Expected layout

The extraction root is expected to contain, for example:

```
Extractions_CK_MMI/
├── 30FPS/
│   ├── CK_PyFeat/
│   ├── MMI_PyFeat/
│   └── LIRIS_PyFeat/
└── labels_CK_MMI/
    ├── ckplus_emotions_metadata.csv
    ├── mmi_emotions_metadata.csv
    └── liris_emotions_metadata.csv
```

Each descriptor CSV has one row per frame and `AU*` columns, plus optional
`valence`/`arousal`. `gaze_*` columns are ignored. The label CSV has
`csv_filename,emotion_name,subject`.

## Released artefacts

| Artefact | Contains | Licence |
|---|---|---|
| Source code | packing, models, adaptation, fusion, evaluation | Apache-2.0 |
| `splits/` | video names, labels, pseudonymous subjects | research use |
| `results/probs/` | model score matrices and labels | released for verification |
| `results/tables/` | aggregate tables | released for verification |

No checkpoint is published: the paper reports a procedure, and the score
matrices are the record of the run that produced the tables.
