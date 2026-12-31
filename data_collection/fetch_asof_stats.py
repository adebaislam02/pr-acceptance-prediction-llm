#!/usr/bin/env python3
"""
Recount each PR author's track record AS OF the moment their PR was opened,
counting only DECIDED PRs (merged, or closed without merging).

For every row in the dataset (one row = one PR-issue pair) it asks the GitHub
search API two questions, both across all of GitHub (same scope as the
original scrape):

  merged_before          = author's PRs merged            before the PR's created_at
  closed_unmerged_before = author's PRs closed, not merged, before the PR's created_at

  decided_before   = merged_before + closed_unmerged_before   (the new denominator)
  rate_asof        = merged_before / decided_before

Open PRs are left out of both numbers. The PR being predicted is never counted,
because it was only opened at that moment.

It can also measure how often a PR was revised after it was opened
(--task commits). For each PR it counts commits written after the PR was
opened, and after the first comment/review from someone other than the author
(bots ignored). Commit "author date" is used as the main measure because it
survives rebases; "committer date" is also saved as an upper bound.
This is an estimate: if a PR was force-pushed, replaced commits are not visible.

Usage
-----
  export GITHUB_TOKEN=...          # NEW token, public-repo read only. Never write it in this file.
  python fetch_asof_stats.py --csv FINAL_DATASET_FIXED_with_dates_corrected.csv --dry-run --limit 3
  python fetch_asof_stats.py --csv FINAL_DATASET_FIXED_with_dates_corrected.csv

  python fetch_asof_stats.py --csv ... --task commits     # only the commit-timing check
  python fetch_asof_stats.py --csv ... --task fix         # retry rows that failed (renamed/deleted accounts)
  (default is --task both; the two tasks write separate output files)

  It saves after every row, so if it stops you can run the same command again
  and it carries on where it left off. Output: contributor_stats_asof.csv

Runtime: the recount is about 600 search calls (30 a minute with a token, so
roughly 25 minutes). The commit check is about 1,200 ordinary calls (a few
minutes; GitHub allows 5,000 an hour).
"""
import argparse
import csv
import json
import os
import sys
import re
import time

import pandas as pd
import requests

API = "https://api.github.com/search/issues"
REPOS = "https://api.github.com/repos"
OUT_COLS = [
    "row", "pr_url", "login", "created_at",
    "merged_before", "closed_unmerged_before", "decided_before", "rate_asof",
    "snapshot_total_prs", "snapshot_merged_prs", "sanity_ok",
]

COMMIT_COLS = [
    "row", "pr_url", "pr_author", "created_at", "first_feedback_at",
    "n_commits", "commits_after_open", "commits_after_feedback",
    "commits_after_open_committer", "commits_after_feedback_committer", "note",
]


def queries(login, t):
    merged = f"author:{login} is:pr is:merged merged:<{t}"
    closed_unmerged = f"author:{login} is:pr is:closed is:unmerged closed:<{t}"
    return merged, closed_unmerged


def count(session, q, delay):
    """Return total_count for a search query, waiting out rate limits."""
    for attempt in range(8):
        time.sleep(delay)
        r = session.get(API, params={"q": q, "per_page": 1}, timeout=30)
        if r.status_code == 200:
            data = r.json()
            if data.get("incomplete_results"):
                print("  note: GitHub says results may be incomplete for:", q, file=sys.stderr)
            return int(data["total_count"])
        if r.status_code in (403, 429):
            wait = r.headers.get("Retry-After")
            if wait:
                wait = int(wait) + 2
            else:
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - time.time(), 0) + 3
            print(f"  rate limited, sleeping {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        if r.status_code == 422:
            print("  GitHub rejected this query (422):", q, file=sys.stderr)
            return -1
        print(f"  HTTP {r.status_code}, retrying: {q}", file=sys.stderr)
        time.sleep(2 ** attempt)
    raise RuntimeError("giving up on query: " + q)


def get_json(session, url, params=None, delay=0.3):
    """GET with rate-limit and retry handling; returns parsed JSON (or None for 404/410)."""
    for attempt in range(8):
        time.sleep(delay)
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (404, 410):
            return None
        if r.status_code in (403, 429):
            wait = r.headers.get("Retry-After")
            if wait:
                wait = int(wait) + 2
            else:
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - time.time(), 0) + 3
            print(f"  rate limited, sleeping {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
            continue
        print(f"  HTTP {r.status_code}, retrying: {url}", file=sys.stderr)
        time.sleep(2 ** attempt)
    raise RuntimeError("giving up on: " + url)


def parse_pr_url(u):
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)/pull/(\d+)", str(u))
    if not m:
        raise ValueError("not a PR url: " + str(u))
    return m.group(1), m.group(2), int(m.group(3))


def first_feedback_time(session, owner, repo, num, pr_author, delay):
    """Earliest comment/review by someone who is not the PR author and not a bot."""
    times = []
    sources = [
        (f"{REPOS}/{owner}/{repo}/issues/{num}/comments", "created_at"),
        (f"{REPOS}/{owner}/{repo}/pulls/{num}/comments", "created_at"),
        (f"{REPOS}/{owner}/{repo}/pulls/{num}/reviews", "submitted_at"),
    ]
    for url, key in sources:
        items = get_json(session, url, {"per_page": 100}, delay) or []
        for it in items:
            user = it.get("user") or {}
            if user.get("type") == "Bot" or user.get("login", "").endswith("[bot]"):
                continue
            if user.get("login") == pr_author:
                continue
            if it.get(key):
                times.append(it[key])
    return min(times) if times else None


def commit_timing(session, owner, repo, num, created_at, pr_author, delay):
    commits, note = [], ""
    for page in (1, 2, 3):  # the API returns at most 250 commits for a PR
        chunk = get_json(session, f"{REPOS}/{owner}/{repo}/pulls/{num}/commits",
                         {"per_page": 100, "page": page}, delay)
        if chunk is None:
            note = "commits not available"
            break
        commits += chunk
        if len(chunk) < 100:
            break
    if len(commits) >= 250:
        note = "250+ commits (API limit)"
    fb = first_feedback_time(session, owner, repo, num, pr_author, delay)

    def after(ts_key, t):
        if t is None:
            return ""
        return sum(1 for c in commits
                   if (c["commit"][ts_key] or {}).get("date", "") > t)

    return {
        "n_commits": len(commits),
        "first_feedback_at": fb or "",
        "commits_after_open": after("author", created_at),
        "commits_after_open_committer": after("committer", created_at),
        "commits_after_feedback": after("author", fb),
        "commits_after_feedback_committer": after("committer", fb),
        "note": note,
    }


def summarize_commits(path):
    d = pd.read_csv(path)
    n = len(d)
    ao = pd.to_numeric(d["commits_after_open"], errors="coerce")
    has_fb = d["first_feedback_at"].notna() & (d["first_feedback_at"].astype(str) != "")
    af = pd.to_numeric(d["commits_after_feedback"], errors="coerce")
    print(f"\n{n} PRs checked")
    print(f"  with at least one commit written after the PR was opened : {(ao > 0).sum()} ({100*(ao>0).mean():.1f}%)")
    print(f"  PRs that received feedback from someone else              : {has_fb.sum()}")
    if has_fb.sum():
        print(f"  ... of those, with commits written after first feedback   : {(af[has_fb] > 0).sum()} ({100*(af[has_fb] > 0).mean():.1f}%)")
    print("  (estimate based on commit author dates; force-pushed commits are not visible)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="dataset CSV that has created_at and contributor_stats")
    ap.add_argument("--task", choices=["asof", "commits", "both", "fix"], default="both")
    ap.add_argument("--out", default="contributor_stats_asof.csv")
    ap.add_argument("--out-commits", default="commit_timing.csv")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (for a test)")
    ap.add_argument("--dry-run", action="store_true", help="print the queries, call nothing")
    ap.add_argument("--delay", type=float, default=2.2, help="seconds between calls (2.2 keeps under 30/min)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    for col in ("created_at", "contributor_stats", "pr_url"):
        if col not in df.columns:
            sys.exit(f"column '{col}' missing from {args.csv}")
    if args.limit:
        df = df.head(args.limit)

    if args.dry_run:
        for i, r in df.iterrows():
            stats = json.loads(r["contributor_stats"])
            if args.task in ("asof", "both"):
                for q in queries(stats["contributor"], r["created_at"]):
                    print(f"row {i}: {q}")
            if args.task in ("commits", "both"):
                o, rp, n = parse_pr_url(r["pr_url"])
                print(f"row {i}: commits + comments + reviews of {o}/{rp}#{n} (opened {r['created_at']})")
        return

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("Set GITHUB_TOKEN first (export GITHUB_TOKEN=...). Do not write it into the script.")
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })

    if args.task in ("asof", "both"):
        run_asof(args, df, session)
    if args.task in ("commits", "both"):
        run_commits(args, df, session)
    if args.task == "fix":
        run_fix(args, df, session)


def run_asof(args, df, session):
    done = set()
    if os.path.exists(args.out):
        done = set(pd.read_csv(args.out)["row"].tolist())
        print(f"[recount] resuming: {len(done)} rows already saved")
    new_file = not os.path.exists(args.out)

    with open(args.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        if new_file:
            w.writeheader()
        for i, r in df.iterrows():
            if i in done:
                continue
            stats = json.loads(r["contributor_stats"])
            login, t = stats["contributor"], r["created_at"]
            qm, qc = queries(login, t)
            m = count(session, qm, args.delay)
            c = count(session, qc, args.delay)
            ok_counts = m >= 0 and c >= 0
            decided = m + c if ok_counts else ""
            rate = round(100 * m / decided, 2) if ok_counts and decided > 0 else ""
            # sanity: counting only the past can never exceed the April-2025 snapshot
            sane = ok_counts and m <= stats["merged_prs"] and decided <= stats["total_prs"]
            w.writerow({
                "row": i, "pr_url": r["pr_url"], "login": login, "created_at": t,
                "merged_before": m, "closed_unmerged_before": c,
                "decided_before": decided, "rate_asof": rate,
                "snapshot_total_prs": stats["total_prs"],
                "snapshot_merged_prs": stats["merged_prs"],
                "sanity_ok": bool(sane),
            })
            f.flush()
            print(f"[recount] row {i}: {login} @ {t}  merged={m} closed_unmerged={c} rate={rate}")
    print("done ->", args.out)


def run_fix(args, df, session):
    """Retry rows that failed or looked wrong, using the author's CURRENT username.

    GitHub keeps the author of a PR by account id, so the PR page always shows the
    current username even if the account was renamed after the data was collected.
    """
    a = pd.read_csv(args.out)
    bad = a[~a["sanity_ok"].astype(bool)]
    print(f"[fix] {len(bad)} rows to retry: {bad['row'].tolist()}")
    for idx, r in bad.iterrows():
        owner, repo, num = parse_pr_url(r["pr_url"])
        pr = get_json(session, f"{REPOS}/{owner}/{repo}/pulls/{num}")
        user = (pr or {}).get("user") or {}
        now = user.get("login")
        if not now:
            print(f"[fix] row {r['row']}: author account no longer exists (shown as deleted/ghost) - cannot recount")
            continue
        note = "same username" if now.lower() == str(r["login"]).lower() else f"renamed: {r['login']} -> {now}"
        t = r["created_at"]
        qm, qc = queries(now, t)
        m = count(session, qm, args.delay)
        c = count(session, qc, args.delay)
        ok = m >= 0 and c >= 0
        decided = m + c if ok else ""
        rate = round(100 * m / decided, 2) if ok and decided > 0 else ""
        sane = ok and m <= r["snapshot_merged_prs"] and decided <= r["snapshot_total_prs"]
        print(f"[fix] row {r['row']}: {note}; merged={m} closed_unmerged={c} rate={rate} sane={bool(sane)}")
        if ok:
            a.loc[idx, ["login", "merged_before", "closed_unmerged_before", "decided_before", "rate_asof", "sanity_ok"]] = [
                now, m, c, decided, rate, bool(sane)]
    a.to_csv(args.out, index=False)
    print("updated ->", args.out)


def run_commits(args, df, session):
    done = set()
    if os.path.exists(args.out_commits):
        done = set(pd.read_csv(args.out_commits)["row"].tolist())
        print(f"[commits] resuming: {len(done)} rows already saved")
    new_file = not os.path.exists(args.out_commits)

    with open(args.out_commits, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COMMIT_COLS)
        if new_file:
            w.writeheader()
        for i, r in df.iterrows():
            if i in done:
                continue
            owner, repo, num = parse_pr_url(r["pr_url"])
            author = json.loads(r["contributor_stats"])["contributor"]
            res = commit_timing(session, owner, repo, num, r["created_at"], author, 0.3)
            w.writerow({"row": i, "pr_url": r["pr_url"], "pr_author": author,
                        "created_at": r["created_at"], **res})
            f.flush()
            print(f"[commits] row {i}: {owner}/{repo}#{num} commits={res['n_commits']} "
                  f"after_open={res['commits_after_open']} after_feedback={res['commits_after_feedback']}")
    print("done ->", args.out_commits)
    summarize_commits(args.out_commits)


if __name__ == "__main__":
    main()
