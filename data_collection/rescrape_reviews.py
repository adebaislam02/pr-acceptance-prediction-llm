"""
Re-scrape PR feedback for the 300 PR-issue pairs, with pagination.

Adds these columns to the dataset (existing columns are never changed):
  pr_author            login of the PR author
  pr_comments_full     ordinary PR comments   (list of {user, assoc, created_at, body})
  pr_review_comments_full  inline review comments (same fields)
  pr_reviews           review submissions: "LGTM", "changes requested", ... (+ state)
(Count columns are used only for the printed summary and are NOT saved to the output file.)

The token is NEVER stored in this file. It is read from:
  1. the Colab secret  GITHUB_TOKEN   (Colab: key icon in the left bar), or
  2. the environment variable GITHUB_TOKEN

Usage in Colab:
  from google.colab import files; files.upload()      # upload the dataset csv
  %run rescrape_reviews.py FINAL_DATASET_v8_labels.csv FINAL_DATASET_v8_rescraped.csv

Safe to stop and re-run: finished PRs are cached in rescrape_cache.json.
"""
import json
import os
import re
import sys
import time

import pandas as pd
import requests

API = "https://api.github.com"
PER_PAGE = 100
CACHE_FILE = "rescrape_cache.json"


def get_token():
    try:  # Colab secret
        from google.colab import userdata  # type: ignore
        tok = userdata.get("GITHUB_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    tok = os.environ.get("GITHUB_TOKEN")
    if not tok:
        sys.exit("No token. Add a Colab secret named GITHUB_TOKEN (or set the env variable).")
    return tok


SESSION = requests.Session()


def request(url, params=None, max_tries=6):
    """GET with retry and rate-limit handling. Returns the Response, or None on 404/410."""
    for attempt in range(max_tries):
        try:
            r = SESSION.get(url, params=params, timeout=60)
        except requests.RequestException as e:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code in (404, 410, 451):
            return None
        if r.status_code in (403, 429):
            remaining = r.headers.get("X-RateLimit-Remaining")
            reset = r.headers.get("X-RateLimit-Reset")
            if remaining == "0" and reset:
                wait = max(5, int(reset) - int(time.time()) + 5)
                print(f"  rate limit reached, sleeping {wait}s")
                time.sleep(wait)
            else:  # secondary limit
                time.sleep(30 * (attempt + 1))
            continue
        if r.status_code >= 500:
            time.sleep(3 * (attempt + 1))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"giving up on {url}")


def paged(url):
    """All pages of a list endpoint."""
    out, page = [], 1
    while True:
        r = request(url, {"per_page": PER_PAGE, "page": page})
        if r is None:
            return out
        items = r.json()
        out.extend(items)
        if len(items) < PER_PAGE:
            return out
        page += 1


def slim(items, body_key="body", extra=()):
    rows = []
    for c in items:
        u = c.get("user") or {}
        row = {
            "user": u.get("login"),
            "assoc": c.get("author_association"),
            "created_at": c.get("created_at") or c.get("submitted_at"),
            "body": c.get(body_key) or "",
        }
        for k in extra:
            row[k] = c.get(k)
        rows.append(row)
    return rows


def parse_url(u):
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)/pull/(\d+)", str(u))
    if not m:
        raise ValueError(f"bad pr_url: {u}")
    return m.group(1), m.group(2), int(m.group(3))


def fetch_pr(owner, repo, num):
    base = f"{API}/repos/{owner}/{repo}"
    pr = request(f"{base}/pulls/{num}")
    author = ((pr.json().get("user") or {}).get("login")) if pr else None
    return {
        "pr_author": author,
        "comments": slim(paged(f"{base}/issues/{num}/comments")),
        "review_comments": slim(paged(f"{base}/pulls/{num}/comments")),
        "reviews": slim(paged(f"{base}/pulls/{num}/reviews"), extra=("state",)),
    }


def count(cell):
    try:
        return len(json.loads(cell))
    except Exception:
        return 0


def main(src, dst):
    SESSION.headers.update({
        "Authorization": f"Bearer {get_token()}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    df = pd.read_csv(src)
    cache = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}

    keys = []
    for i, u in enumerate(df["pr_url"]):
        o, r, n = parse_url(u)
        keys.append(f"{o}/{r}#{n}")
    todo = [k for k in dict.fromkeys(keys) if k not in cache]
    print(f"{len(df)} rows, {len(set(keys))} distinct PRs, {len(todo)} to fetch")

    for j, k in enumerate(todo, 1):
        o, rest = k.split("/", 1)
        r, n = rest.split("#")
        cache[k] = fetch_pr(o, r, int(n))
        if j % 10 == 0 or j == len(todo):
            json.dump(cache, open(CACHE_FILE, "w"))
            print(f"  {j}/{len(todo)} fetched")

    df["pr_author"] = [cache[k]["pr_author"] for k in keys]
    df["pr_comments_full"] = [json.dumps(cache[k]["comments"], ensure_ascii=False) for k in keys]
    df["pr_review_comments_full"] = [json.dumps(cache[k]["review_comments"], ensure_ascii=False) for k in keys]
    df["pr_reviews"] = [json.dumps(cache[k]["reviews"], ensure_ascii=False) for k in keys]
    df["n_pr_comments_old"] = [count(c) for c in df["pr_comments"]]
    df["n_pr_comments_new"] = [len(cache[k]["comments"]) for k in keys]
    df["n_review_comments_old"] = [count(c) for c in df["pr_review_comments"]]
    df["n_review_comments_new"] = [len(cache[k]["review_comments"]) for k in keys]
    df["n_reviews"] = [len(cache[k]["reviews"]) for k in keys]

    # summary printed first (no secrets, just counts) ...
    print("PRs whose comment list grew:",
          int((df.n_pr_comments_new > df.n_pr_comments_old).sum()),
          "| review-comment list grew:",
          int((df.n_review_comments_new > df.n_review_comments_old).sum()))
    print("PRs with at least one review submission:", int((df.n_reviews > 0).sum()))
    print("PRs with no comments, no review comments and no reviews:",
          int(((df.n_pr_comments_new + df.n_review_comments_new + df.n_reviews) == 0).sum()))
    cut = df[(df.n_pr_comments_old == 30) | (df.n_review_comments_old == 30)]
    print("Rows that were at the old 30 cap (sheet rows):", [i + 2 for i in cut.index])

    # ... then the helper count columns are dropped, so the saved file only has the new text columns
    df = df.drop(columns=["n_pr_comments_old", "n_pr_comments_new",
                          "n_review_comments_old", "n_review_comments_new", "n_reviews"])
    df.to_csv(dst, index=False)
    print("\nSaved:", dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: rescrape_reviews.py INPUT.csv OUTPUT.csv")
    main(sys.argv[1], sys.argv[2])
