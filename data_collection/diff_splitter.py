#!/usr/bin/env python3
"""
R1.6 helper: split each PR diff's changed lines into code / test / doc buckets,
then check how often the size flag (manageable/large) would flip if test+doc
lines were excluded from the count.

Reusable: classify_file(path) and split_diff(diff_text) also feed the
baseline's size features.
"""
import re
import pandas as pd

# ---- file-path classification ---------------------------------------------
DOC_EXT = (".md", ".rst", ".txt", ".adoc", ".mdx")
DOC_BASENAMES = ("readme", "changelog", "contributing", "license", "authors",
                 "history", "notice", "changes", "code_of_conduct")
TEST_PATTERNS = [
    r"(^|/)tests?/", r"(^|/)__tests__/", r"(^|/)specs?/", r"(^|/)testing/",
    r"(^|/)test_[^/]+$", r"[^/]+_test\.[a-z0-9]+$", r"[^/]+_spec\.[a-z0-9]+$",
    r"[^/]+\.test\.[a-z0-9]+$", r"[^/]+\.spec\.[a-z0-9]+$",
    r"(^|/)conftest\.py$", r"(^|/)fixtures?/",
]
TEST_RE = re.compile("|".join(TEST_PATTERNS), re.IGNORECASE)
DOC_DIR_RE = re.compile(r"(^|/)docs?/", re.IGNORECASE)

def classify_file(path: str) -> str:
    if not path or path == "/dev/null":
        return "code"
    p = path.lower()
    base = p.rsplit("/", 1)[-1]
    # doc files by extension take priority (a .md anywhere is documentation)
    if p.endswith(DOC_EXT):
        return "doc"
    if any(base == b or base.startswith(b + ".") for b in DOC_BASENAMES):
        return "doc"
    if TEST_RE.search(p):
        return "test"
    if DOC_DIR_RE.search(p):
        return "doc"
    return "code"

# ---- diff parsing ----------------------------------------------------------
def split_diff(diff: str):
    """Return dict with added/deleted line counts per bucket + total."""
    buckets = {"code": 0, "test": 0, "doc": 0}
    cur = "code"
    a_path = b_path = None
    if not isinstance(diff, str):
        return {**buckets, "total": 0}
    for line in diff.split("\n"):
        if line.startswith("diff --git"):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", line)
            a_path, b_path = (m.group(1), m.group(2)) if m else (None, None)
            cur = classify_file(b_path or a_path or "")
            continue
        if line.startswith("--- "):
            a_path = line[4:].lstrip("ab/").strip() if line[4:] != "/dev/null" else None
            continue
        if line.startswith("+++ "):
            newp = line[4:]
            if newp.strip() == "/dev/null":
                cur = classify_file(a_path or "")
            else:
                cur = classify_file(newp.lstrip("ab/").strip())
            continue
        if line.startswith("+") and not line.startswith("+++"):
            buckets[cur] += 1
        elif line.startswith("-") and not line.startswith("---"):
            buckets[cur] += 1
    buckets["total"] = buckets["code"] + buckets["test"] + buckets["doc"]
    return buckets

# ---- size flag --------------------------------------------------------------
def size_flag(n, low=200, high=400):
    """<low -> manageable (green); >high -> large (red); between -> neutral."""
    if n < low:
        return "manageable"
    if n > high:
        return "large"
    return "neutral"

def main():
    d = pd.read_csv(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))), "FINAL_DATASET_FIXED.csv"))
    d = d[d["pr_diff"].notna() & (d["pr_diff"].astype(str).str.strip() != "")].reset_index(drop=True)
    rows = d["pr_diff"].map(split_diff)
    d["lines_code"] = [r["code"] for r in rows]
    d["lines_test"] = [r["test"] for r in rows]
    d["lines_doc"] = [r["doc"] for r in rows]
    d["lines_parsed_total"] = [r["total"] for r in rows]
    d["num_changed_lines"] = d["num_changed_lines"].astype(int)

    # sanity: parsed total vs recorded num_changed_lines
    diff_match = (d["lines_parsed_total"] == d["num_changed_lines"]).sum()
    med_abs = (d["lines_parsed_total"] - d["num_changed_lines"]).abs().median()
    print(f"N = {len(d)}")
    print(f"parsed-total exactly equals num_changed_lines: {diff_match}/{len(d)}  (median abs diff {med_abs})")
    print(f"PRs with any test lines: {(d.lines_test>0).sum()}   any doc lines: {(d.lines_doc>0).sum()}")
    print(f"total changed lines: code={d.lines_code.sum()}  test={d.lines_test.sum()}  doc={d.lines_doc.sum()}")

    # size flag on the two bases (use recorded num_changed_lines for 'total' basis,
    # code-only parsed count for 'code' basis)
    for (lo, hi, label) in [(200, 400, "NEW 200/400"), (300, 500, "OLD 300/500")]:
        f_total = d["num_changed_lines"].map(lambda n: size_flag(n, lo, hi))
        f_code  = d["lines_code"].map(lambda n: size_flag(n, lo, hi))
        flipped = (f_total != f_code)
        print(f"\n=== thresholds {label} ===")
        print(f"  total-basis:  manageable={ (f_total=='manageable').sum() }  "
              f"large={ (f_total=='large').sum() }  neutral={ (f_total=='neutral').sum() }")
        print(f"  code-basis:   manageable={ (f_code=='manageable').sum() }  "
              f"large={ (f_code=='large').sum() }  neutral={ (f_code=='neutral').sum() }")
        print(f"  size flag FLIPS (total vs code-only): {flipped.sum()} / {len(d)}")
        if flipped.sum():
            fl = d[flipped]
            trans = (f_total[flipped] + " -> " + f_code[flipped]).value_counts()
            for k, v in trans.items():
                print(f"      {k}: {v}")
    # save per-row for reuse
    d[["pr_url","num_changed_lines","lines_code","lines_test","lines_doc","lines_parsed_total"]]\
        .to_csv("line_split_per_pr.csv", index=False)
    print("\nsaved -> line_split_per_pr.csv")

if __name__ == "__main__":
    main()
