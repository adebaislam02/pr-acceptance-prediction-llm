# LLMs for Pull Request Acceptance Prediction and Flag Identification

Replication package for the paper *"LLMs for Pull Request Acceptance Prediction and Flag Identification: An Annotated Dataset and Evaluation"*, submitted to the *e-Informatica Software Engineering Journal*.

`CHANGES.md` lists what changed since version 1.0.0.

## Contents

| Path | What it is |
|---|---|
| `FINAL_DATASET_FIXED.csv` | 300 PR-issue pairs (299 distinct PRs) with the annotated flags (dataset version v16) |
| `annotation/` | Annotation guidelines, second annotation, re-annotation files and label changes (see `annotation/README.md`) |
| `run_v12.py` | Builds the prompts and calls the models |
| `flag_definitions_v12g.txt`, `prompts/` | Flag definitions and the exact prompts, with a placeholder for the PR to judge |
| `predictions/` | 36 files with all 10,752 model answers |
| `evaluation/` | Scripts that compute every file in `results/` |
| `results/` | Result tables; `results/README.txt` explains each one |
| `baselines/` | Feature-based baselines (logistic regression, random forest, XGBoost, and a RoBERTa/CodeBERT variant) |
| `data_collection/`, `data_extraction.ipynb` | Scripts that collected the PRs, reviews and contributor history |

## Dataset

- **Labels to use:** the `(Final)` columns when either of them is filled for a row, otherwise the `(Annotator 1)` columns. `gold_flags()` in `run_v12.py` applies this rule.
- **Row numbers:** `index` starts at 0. `sheet_row` is the row in a spreadsheet, so `sheet_row = index + 2`.
- **Annotator columns:** they include label corrections made after the second annotation. Use `annotation/second_annotation_61PRs.csv`, not these columns, to compute the agreement of the second annotation.
- **Label checks:** an AI tool was used to point out doubtful labels. The authors decided every change.

## Data collection

- `data_extraction.ipynb` collected the PRs, issues, comments and diffs. **Do not use its contributor acceptance rates:** they count open PRs. `data_collection/fetch_asof_stats.py` replaces that part. It counts only merged and closed PRs, up to the day each PR was opened, and it produced the `contributor_stats` column in the dataset.
- `data_collection/rescrape_reviews.py` collected the full comments and the PR reviews.
- `data_collection/fetch_pr_dates.py` collected the dates.
- `data_collection/diff_splitter.py` counts code, test and documentation lines.

## Runs

| Run | PR comments shown | Flags | Flags defined in the prompt | Prompt types |
|---|---|---|---|---|
| A (main) | No | 20 | All | zero-shot, one-shot merged, one-shot unmerged, few-shot |
| B | Yes | 24 | All | the same four |
| C | No | 20 | 6 | zero-shot |

| Model | OpenRouter identifier | Provider |
|---|---|---|
| GPT-4o-mini | `openai/gpt-4o-mini` | OpenAI |
| Mistral Small 3.2-24B | `mistralai/mistral-small-3.2-24b-instruct` | DeepInfra |
| Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` | Anthropic |
| DeepSeek R1-0528 | `deepseek/deepseek-r1-0528` | DeepInfra |

All runs use temperature 0. Example PRs are left out of the evaluation of the prompt that contains them, so N is 300 for zero-shot, 299 for each one-shot prompt and 296 for few-shot.

## Reproduce the results (free, no API calls)

```bash
pip install -r requirements.txt
python3 evaluation/1_acceptance_and_flags.py          # results 1-3
python3 evaluation/2_effect_of_comments.py            # result 4
python3 evaluation/3_effect_of_definitions.py         # results 5-6
python3 evaluation/4_other_analyses.py                # results 7-13
python3 evaluation/5_contributor_threshold_check.py   # result 14
python3 evaluation/6_second_annotation_kappa.py       # agreement of the second annotation
python3 evaluation/7_keyword_baseline.py              # result 15
python3 annotation/compare_annotations.py             # agreement of the re-annotation of 56 PRs
python3 baselines/baseline_features.py
python3 baselines/baseline_eval.py                    # feature-based baselines
```

`baselines/colab_deep_epredictor.py` needs a GPU and was run on Google Colab.

## Run the models again (costs money)

Copy `.env.example` to `.env`, add an OpenRouter key, and see the instructions at the top of `run_v12.py`. The full set of runs cost about USD 38 in December 2026. Answers can differ slightly even at temperature 0.

## License

The dataset is released under CC BY 4.0 (`LICENSE-DATA.md`) and the code under MIT (`LICENSE`).
