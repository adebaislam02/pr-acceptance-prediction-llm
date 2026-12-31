# Changes

## Version 2.0.0

**Dataset**
- Contributor acceptance rates are computed from the author's history up to the day the PR was opened. Open PRs are not counted, and at least 10 decided PRs are needed for a contributor flag.
- Size flags count code lines only: fewer than 200 is manageable and more than 400 is large.
- PR reviews were collected in addition to comments. New columns: `pr_author`, `pr_comments_full`, `pr_review_comments_full`, `pr_reviews`.
- Labels were checked against written annotation guidelines. An AI tool was used to point out doubtful labels, and the authors decided every change.
- 493 flags changed in 250 of the 300 pairs: contributor 180, commit messages 119, discussion flags 70, testing 42, title, description and alignment 33, code quality 27, size 22. `annotation/flag_changes_v1_to_v16.csv` lists each one.
- `Evidence note (codebook audit)` gives the reason for label changes made in the audit.

**Experiments**
- All models were run again with one script, `run_v12.py`, at temperature 0. The 16 earlier scripts were removed.
- The main run does not show the PR comments. A second run shows them, and a third run defines only the six flags that were defined before.
- DeepSeek R1-0528 replaces DeepSeek R1, which was no longer available.
- The predictions and results of version 1.0.0 were replaced. They are still in the Git history and in release 1.0.0. The two versions are not directly comparable, because the labels, prompts, flags and one model changed.

**Added**
- Annotation guidelines, a re-annotation of 56 PRs, the second-annotation labels, feature-based baselines and the scoring scripts.

## Version 1.0.0
First release.
