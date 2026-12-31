# Annotation files

| File | What it is |
|---|---|
| `Annotation_Guidelines_Codebook_FINAL_v16.pdf` | Definitions and rules for the 24 flags |
| `second_annotation_61PRs.csv` | The labels of the second annotation, as they were in version 1.0.0. The second annotators could see the first annotator's labels |
| `Blind_annotation_20flags_56PRs.xlsx` | 56 PRs (28 merged, 28 unmerged) annotated again for the 20 flags that do not depend on the discussion. The outcome, the discussion and all earlier labels were hidden |
| `draw_blind_sample.py` | Draws the 56 PRs (seed 2026) and writes the text shown to the annotator for the 20 blind flags |
| `Discussion_flags_56PRs.xlsx` | The four discussion flags for the same 56 PRs, annotated from the discussion |
| `compare_annotations.py` | Compares the two re-annotation files with the dataset labels |
| `agreement_blind_20flags.csv`, `agreement_discussion_4flags.csv` | Agreement and Cohen's kappa per flag |
| `flag_changes_v1_to_v16.csv` | Every flag added or removed since version 1.0.0 |

## Agreement with the dataset labels

| Part | Same answer | Agreement |
|---|---|---|
| 20 flags, blind | 931 of 1,055 | 88.25% |
| 4 discussion flags, not blind | 208 of 224 | 92.86% |

The two parts are reported separately. The annotation of the four discussion flags was not blind: review comments can reveal the outcome, and the annotator consulted an AI assistant that had access to the dataset labels.

Row numbers are sheet rows: sheet row = index + 2.
