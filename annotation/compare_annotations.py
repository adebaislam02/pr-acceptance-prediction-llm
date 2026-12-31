"""Agreement of the re-annotation of 56 PRs with the dataset labels, per flag.

Part 1: the 20 flags annotated blind (no outcome, no discussion, no earlier labels).
Part 2: the four discussion flags, annotated from the discussion. This part was not blind, so it is reported separately.
Writes agreement_blind_20flags.csv and agreement_discussion_4flags.csv.
"""
import os, re, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import run_v12 as R

ALIAS = {"risks_breaking_compatibility": "breaks_compatibility",
         "solution_is_incorrect_or_inefficient": "solution_incorrect_or_inefficient"}


def name(text):
    key = re.sub(r"[^a-z]+", "_", text.lower()).strip("_")
    return ALIAS.get(key, key)


def names(cell):
    return {name(t) for t in re.split(r"[,;\n]", cell) if name(t)} if isinstance(cell, str) else set()


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)


def table(chosen, skipped, flags, out):
    rows = []
    for f in flags:
        k = [r for r in chosen if f not in skipped[r]]
        if not k:
            continue
        g, h = [f in gold[r] for r in k], [f in chosen[r] for r in k]
        same = sum(x == y for x, y in zip(g, h))
        rows.append(dict(flag=f, PRs_judged=len(k), set_in_dataset=sum(g), set_by_annotator=sum(h), set_by_both=sum(x and y for x, y in zip(g, h)),
                         same_answer=same, agreement=round(same / len(k), 4), kappa=round(kappa(g, h), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(HERE, out), index=False)
    print(t.to_string(index=False))
    print(f"Agreement: {t.same_answer.sum()} of {t.PRs_judged.sum()} = {t.same_answer.sum() / t.PRs_judged.sum():.2%}; mean kappa {t.kappa.mean():.3f} over {t.kappa.notna().sum()} flags\n")


d = pd.read_csv(os.path.join(ROOT, "FINAL_DATASET_FIXED.csv"))
gold = {i + 2: set(sum(R.gold_flags(d.loc[i]), [])) for i in d.index}

b = pd.read_excel(os.path.join(HERE, "Blind_annotation_20flags_56PRs.xlsx"))
b.columns = [str(c).strip().lower() for c in b.columns]
b = b.dropna(subset=["sheet row"])
main20 = [f for f in list(R.RED.values()) + list(R.GREEN.values()) if f not in R.DISCUSSION]
print("Part 1: 20 flags, blind")
table({int(r["sheet row"]): names(r["green flags"]) | names(r["red flags"]) for _, r in b.iterrows()},
      {int(r["sheet row"]): names(r["not assessable"]) for _, r in b.iterrows()}, main20, "agreement_blind_20flags.csv")

c = pd.read_excel(os.path.join(HERE, "Discussion_flags_56PRs.xlsx"))
cols = [x for x in c.columns if name(x) in R.DISCUSSION]
print("Part 2: 4 discussion flags, not blind")
table({int(r["sheet row"]): {name(x) for x in cols if str(r[x]).strip().lower() == "applies"} for _, r in c.iterrows()},
      {int(r["sheet row"]): {name(x) for x in cols if str(r[x]).strip().lower() == "cannot judge"} for _, r in c.iterrows()}, sorted(R.DISCUSSION), "agreement_discussion_4flags.csv")
