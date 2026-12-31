"""Keyword baseline without a language model, compared with every model that saw the comments (Run B): result 15.

Rule: predict "not merged" when the PR comments, review comments or reviews contain closing language, otherwise "merged".
The rule and its word list were suggested by an anonymous reviewer of the paper.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import binom

from common import DATASET, RESULTS, R

CLOSING = re.compile(
    r"supersed|in favou?r of|duplicate|already (?:fixed|been fixed|implemented)|won'?t (?:fix|merge|accept)|not going to"
    r"|\bstale\b|inactiv|closing (?:this|as|in)|i'?ll close|let'?s close|close this|closed (?:this|in favor|as)", re.IGNORECASE)
NAME = {"gpt4omini": "GPT-4o-mini", "mistral": "Mistral Small 3.2-24B", "haiku45": "Claude Haiku 4.5", "r1_0528": "DeepSeek R1-0528"}


def discussion_text(row):
    """The same discussion text that the models see in Run B."""
    authors = {str(json.loads(row["contributor_stats"]).get("contributor")).lower(), str(row["pr_author"]).lower()}
    return "\n".join([R.discussion(row["pr_comments_full"], authors), R.discussion(row["pr_review_comments_full"], authors),
                      R.discussion(row["pr_reviews"], authors, True)])


d = pd.read_csv(DATASET)
merged = d["pr_merged"].astype(bool).to_numpy()
predicted = ~np.array([bool(CLOSING.search(discussion_text(r))) for _, r in d.iterrows()])

tp, fp = (predicted & merged).sum(), (predicted & ~merged).sum()
fn, tn = (~predicted & merged).sum(), (~predicted & ~merged).sum()
print(f"Closing language in {(~predicted).sum()} of {len(d)} pairs, {tn} of them not merged")
print(f"Accuracy {(predicted == merged).mean():.3f}, macro-F1 {(2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2:.3f}, "
      f"recall {tp / (tp + fn):.3f} merged and {tn / (tn + fp):.3f} not merged")

P, rows = R.Prompts(), []
for m in R.MODELS:
    for c in R.CONDITIONS:
        answers = R.current(P, "B", m, c)
        ids = P.rows(c)
        model = np.array([(answers[i]["accepted"] == "yes") == merged[i] for i in ids])
        keyword = (predicted == merged)[ids]
        a, b = int((model & ~keyword).sum()), int((keyword & ~model).sum())
        rows.append(dict(model=NAME[m], condition=c, N=len(ids), accuracy_model_with_comments=round(model.mean(), 3),
                         accuracy_keyword_baseline=round(keyword.mean(), 3), only_model_right=a, only_keyword_right=b,
                         p=min(1, 2 * binom.cdf(min(a, b), a + b, 0.5)) if a + b else 1.0))
t = pd.DataFrame(rows)
running, holm = 0, {}
for k, (i, p) in enumerate(t["p"].sort_values().items()):  # Holm correction over the 16 comparisons
    running = max(running, min(1, p * (len(t) - k)))
    holm[i] = running
t["p_holm"] = pd.Series(holm)
t.round(4).to_csv(RESULTS + "15_keyword_baseline_vs_models.csv", index=False)
print(t.round(4).to_string(index=False))
