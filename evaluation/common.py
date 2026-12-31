"""Shared loader: reads the dataset and the prediction CSVs from this repository."""
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run_v12 as R  # flag names, definitions, prompt builder and gold-label rule

DATASET = os.path.join(ROOT, "FINAL_DATASET_FIXED.csv")
RESULTS = os.path.join(ROOT, "results") + os.sep


def _from_csv(P, run, model, cond):
    """{index: answer} for one run, model and prompt type. Checks that each answer was made with the current prompt."""
    path = os.path.join(ROOT, "predictions", f"{model}_{cond}_{R.SUFFIX[run]}.csv")
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d["index"] = d["index"].astype(int)
    out = {r["index"]: r for r in d.to_dict("records")}
    for i, r in out.items():
        if r["prompt_sha"] != R.fingerprint(model, *P.build(run, cond, i)):
            sys.exit(f"{path}: row {i} was not made with the prompt built from this repository")
    return out


R.current = _from_csv
