#!/usr/bin/env python3
"""
Feature-based baselines on the 300 PR-issue pairs.
Feature families reimplemented from CTCPPre / MFPRPre / E-PRedictor; evaluated
on OUR data under the same protocol as the LLMs. Not a replication of their
reported numbers.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "baselines") + os.sep
import sys; sys.path.insert(0, os.path.join(ROOT, "data_collection"))
import json, re
import numpy as np, pandas as pd
from diff_splitter import split_diff, classify_file

DATA = os.path.join(ROOT, "FINAL_DATASET_FIXED.csv")

def parse_contrib(cell):
    try:
        j = json.loads(cell)
    except Exception:
        return (np.nan, np.nan, np.nan)
    dec = j.get("decided_prs", np.nan)
    mrg = j.get("merged_prs", np.nan)
    rate = j.get("acceptance_rate", None)
    if isinstance(rate, str) and rate.strip().endswith("%"):
        rate = float(rate.strip().rstrip("%"))
    elif rate is not None:
        try: rate = float(rate)
        except Exception: rate = np.nan
    else:
        rate = np.nan
    try: dec = float(dec)
    except Exception: dec = np.nan
    try: mrg = float(mrg)
    except Exception: mrg = np.nan
    return (dec, mrg, rate)

def list_len(cell):
    if pd.isna(cell) or not str(cell).strip(): return 0
    try:
        v = json.loads(cell)
        return len(v) if isinstance(v, list) else (1 if str(cell).strip() else 0)
    except Exception:
        s = str(cell).strip()
        return s.count("\n\n") + 1 if s else 0

def diff_detail(diff):
    """additions, deletions, n_files on top of code/test/doc split."""
    add = dele = 0; files = set()
    if isinstance(diff, str):
        cur = None
        for ln in diff.split("\n"):
            if ln.startswith("diff --git"):
                m = re.match(r"diff --git a/(.+?) b/(.+)$", ln)
                if m: files.add(m.group(2))
            elif ln.startswith("+") and not ln.startswith("+++"):
                add += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                dele += 1
    return add, dele, len(files)

def word_set(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower())) if isinstance(s, str) else set()

def build():
    d = pd.read_csv(DATA)
    d = d[d["pr_diff"].notna() & (d["pr_diff"].astype(str).str.strip() != "")].reset_index(drop=True)
    rows = []
    for _, r in d.iterrows():
        dec, mrg, rate = parse_contrib(r["contributor_stats"])
        sp = split_diff(r["pr_diff"]); add, dele, nfiles = diff_detail(r["pr_diff"])
        ti, iss = word_set(r.get("title")), word_set(r.get("issue_titles"))
        overlap = len(ti & iss) / max(len(ti | iss), 1)
        feat = dict(
            # --- contributor track record (as-of) : CTCPPre/MFPRPre/E-PRedictor ---
            contrib_decided_prs = dec,
            contrib_merged_prs = mrg,
            contrib_closed_unmerged = (dec - mrg) if (not np.isnan(dec) and not np.isnan(mrg)) else np.nan,
            contrib_acceptance_rate = rate,
            contrib_stats_missing = int(np.isnan(dec)),
            # --- PR size / content (creation-time) ---
            num_changed_lines = int(r["num_changed_lines"]),
            lines_code = sp["code"], lines_test = sp["test"], lines_doc = sp["doc"],
            additions = add, deletions = dele, n_files = nfiles,
            contain_test_file = int(sp["test"] > 0),
            contain_doc_file = int(sp["doc"] > 0),
            pr_commit_count = list_len(r.get("pr_commit_messages")),
            pr_desc_len = len(str(r.get("body"))) if pd.notna(r.get("body")) else 0,
            has_body = int(pd.notna(r.get("body")) and bool(str(r.get("body")).strip())),
            title_len = len(str(r.get("title"))) if pd.notna(r.get("title")) else 0,
            issue_desc_len = len(str(r.get("issue_description"))) if pd.notna(r.get("issue_description")) else 0,
            title_issue_overlap = overlap,
            # --- review-discussion features (LEAK regime only) ---
            n_pr_comments = list_len(r.get("pr_comments")),
            n_review_comments = list_len(r.get("pr_review_comments")),
            comments_len = (len(str(r.get("pr_comments"))) if pd.notna(r.get("pr_comments")) else 0)
                           + (len(str(r.get("pr_review_comments"))) if pd.notna(r.get("pr_review_comments")) else 0),
            # target
            y = bool(r["pr_merged"]),
        )
        rows.append(feat)
    df = pd.DataFrame(rows)
    return df

COMMENT_FEATS = ["n_pr_comments", "n_review_comments", "comments_len"]

if __name__ == "__main__":
    df = build()
    df.to_csv(BASE + "baseline_features.csv", index=False)
    print("features shape:", df.shape, " merged:", int(df.y.sum()), " unmerged:", int((~df.y).sum()))
    print("contrib_stats_missing:", int(df.contrib_stats_missing.sum()))
    print("creation-time feature count:", df.shape[1]-1-len(COMMENT_FEATS))
    print("cols:", [c for c in df.columns if c!="y"])
