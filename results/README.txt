RESULTS
Scored with FINAL_DATASET_FIXED.csv (dataset version v16). Runs: 25-27 December 2026.

RUNS
  A = main run: no comments, 20 flags, all 20 defined in the prompt. 4 models x 4 prompt types.
  B = comparison: with comments, 24 flags, all 24 defined. 4 models x 4 prompt types.
  C = definitions check: no comments, 20 flags, only the 6 flags of the original prompt defined. 4 models, zero-shot only.

FILES
  1_acceptance_all_runs.csv            merged / not merged: accuracy with 95% bootstrap interval, precision, recall, F1
  2_flags_all_runs.csv                 flag scores per run, in groups, plus contradictions and unknown flag names
  3_per_flag_all_runs.csv              precision, recall, F1 for every flag in every run
  4_effect_of_comments_A_vs_B.csv      same PRs, same 20 flags. A/B at the end of a column name = the run.
                                       dlo/dhi = 95% interval of the accuracy difference, p = McNemar, p_holm = corrected p
  5_effect_of_definitions_A_vs_C.csv   zero-shot only. lo/hi = 95% interval of the F1 difference (A minus C)
  6_effect_of_definitions_per_flag.csv
  7_model_vs_model_mcnemar.csv         models compared in pairs. p = McNemar, p_holm = corrected p
  8_multilabel_full.csv                macro/micro precision, recall, F1, Hamming loss, exact match
  9_contradictions_and_unknown_flags.csv
  10_memory_check_by_date.csv          accuracy before and after each model's cutoff.
                                       DeepSeek R1-0528 has two cutoffs: 2024-07-31 and 2025-03-31
  11_error_analysis_per_flag.csv       missed and wrongly added flags, summed over models and prompt types
  12_flags_vs_merge_outcome.csv        share of merged PRs with and without each flag, Fisher test
  13_flag_correlations.csv             phi correlations between the gold flags
  14_contributor_threshold_check.csv   contributor flags with a minimum of 5 to 20 decided PRs
  15_keyword_baseline_vs_models.csv    keyword baseline against each model with comments (Run B), McNemar test, p_holm = corrected p.
                                       The baseline predicts "not merged" when the comments contain closing language
                                       (such as duplicate, superseded, closing this) and "merged" otherwise.
                                       Made by evaluation/7_keyword_baseline.py. An anonymous reviewer suggested the rule and word list.
                                       All 300 pairs: accuracy 0.780, macro-F1 0.683, recall 0.971 merged and 0.362 not merged.
  results_table_perflag_kappa.csv      agreement of the second annotation (61 PRs)
  ../predictions/                      36 files, one per run, model and prompt type, with the raw answers
  ../prompts/, ../run_v12.py           the 9 prompt texts used in the runs, the flag definitions and the script

FLAG GROUPS
  17 main flags = 4 number flags (size, contributor) + 13 judgement flags. This is the headline macro-F1.
  3 discussion-influenced flags, reported separately: fails_tests, breaks_compatibility, solution_incorrect_or_inefficient.
  4 comment flags: Run B only.

SETTINGS
  Temperature 0. Through OpenRouter, each model on one fixed provider:
    openai/gpt-4o-mini (OpenAI), anthropic/claude-haiku-4.5 (Anthropic),
    mistralai/mistral-small-3.2-24b-instruct (DeepInfra), deepseek/deepseek-r1-0528 (DeepInfra).
  Output limit: 2,048 tokens, and 16,000 for DeepSeek R1-0528.
  N = 300 zero-shot, 299 for each one-shot, 296 few-shot (3 examples and index 57, the same PR as example 88, are left out).
  No failed or unreadable answers in any run (10,752 answers).

WHAT CHANGED FROM v15 TO v16
  57 PRs: one sentiment flag added or removed in each (Positive 104 -> 140 PRs, Negative 14 -> 25 PRs).
  An AI tool pointed out the doubtful labels; two authors approved the changes.
  No model was run again: the prompts are identical with v15 and v16. Only these results changed: the sentiment flags in Run B,
  scores over all 24 flags, and files 11, 12 and 13. Merge prediction, Run A and Run C are the same as before.

NOTES
  - DeepSeek R1-0528 is used because the original R1 was no longer available through OpenRouter.
  - Run B differs from Run A by the comments and by the 4 comment flags with their rules.
  - The script read dataset v13 (Run A) and v15 (Runs B and C). The Run A prompts are identical with v13 and v15.
  - The clear-title example in the prompt is invented, because the codebook's example is a PR in the test set.
  - "v12" in the file names is the script version, not the dataset version.
