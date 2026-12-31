# Draws the blind sample and writes one text file per PR.
# It reads the merged/unmerged column only to balance the sample, and never prints it.
import os
import pandas as pd

DATASET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "FINAL_DATASET_FIXED.csv")
N_PER_GROUP = 28            # 28 merged + 28 unmerged = 56 PRs
SEED = 2026
PRACTICE_ROWS = {2, 25, 44, 59, 90, 102}   # the five practice PRs (sheet rows)

d = pd.read_csv(DATASET)
d["sheet_row"] = d.index + 2                 # row number in the Google Sheet
pool = d[~d["sheet_row"].isin(PRACTICE_ROWS)]
merged = pool[pool["pr_merged"] == True].sample(N_PER_GROUP, random_state=SEED)
unmerged = pool[pool["pr_merged"] == False].sample(N_PER_GROUP, random_state=SEED)
sample = pd.concat([merged, unmerged]).sort_values("sheet_row")

os.makedirs("blind_prs", exist_ok=True)
def txt(v):
    return "" if pd.isna(v) else str(v)

for _, r in sample.iterrows():
    parts = [
        f"SHEET ROW: {r['sheet_row']}",
        f"REPOSITORY: {txt(r['project'])}",
        f"\n=== LINKED ISSUE: TITLE ===\n{txt(r['issue_titles'])}",
        f"\n=== LINKED ISSUE: DESCRIPTION ===\n{txt(r['issue_description'])}",
        f"\n=== PR TITLE ===\n{txt(r['title'])}",
        f"\n=== PR DESCRIPTION ===\n{txt(r['body'])}",
        f"\n=== COMMIT MESSAGES ===\n{txt(r['pr_commit_messages'])}",
        f"\n=== NUMBERS ===\nchanged lines (all files): {r['num_changed_lines']}\n"
        f"code lines (tests and docs excluded): {r['code_lines']}\n"
        f"test lines: {r['test_lines']}\n"
        f"contributor history before the PR: {txt(r['contributor_stats'])}",
        f"\n=== CODE DIFF ===\n{txt(r['pr_diff'])}",
    ]
    with open(f"blind_prs/row_{int(r['sheet_row']):03d}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

print(f"Wrote {len(sample)} files to blind_prs/")
print("Keep this list of sheet rows in your annotation sheet:")
print(sorted(sample["sheet_row"].tolist()))
