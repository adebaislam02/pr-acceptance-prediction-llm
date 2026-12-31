# -*- coding: utf-8 -*-
"""
PR acceptance and quality-flag experiment. One script for all models, so every model gets the same prompt.

  python3 run_v12.py check                 no API calls: builds every prompt, tests for leaks, estimates cost
  python3 run_v12.py pilot                 5 PRs x 4 models x 4 conditions (80 calls)
  python3 run_v12.py run --run A           main run: no comments, 20 flags
  python3 run_v12.py run --run B --conditions zero_shot     comparison run: with comments, 24 flags
  python3 run_v12.py run --run C --conditions zero_shot     definitions check: like A, but only the 6 flags defined in the original prompt
  python3 run_v12.py status                what is done, what it cost, what the rest should cost

Stop with Ctrl+C at any time and start again with the same command: finished PRs are not paid for twice.
Needs: pip install pandas requests     and a .env file with OPENROUTER_API_KEY=...
"""
import argparse, ast, hashlib, json, os, re, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(HERE, "FINAL_DATASET_FIXED.csv")
DEFINITIONS = os.path.join(HERE, "flag_definitions_v12g.txt")
OUT = os.path.join(HERE, "predictions_v12")
PROMPTS = os.path.join(HERE, "prompts")
API = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") + "/chat/completions"

# ---------------------------------------------------------------- settings
VERSION = "v12h, runs A B C"
TEMPERATURE = 0
MODELS = {  # price: USD per 1M input / output tokens (only for the estimate; real cost comes from OpenRouter)
    "gpt4omini": dict(id="openai/gpt-4o-mini", provider="openai", max_tokens=2048, price=(0.15, 0.60), out=150),
    "mistral":   dict(id="mistralai/mistral-small-3.2-24b-instruct", provider="deepinfra", max_tokens=2048, price=(0.075, 0.20), out=150),
    "haiku45":   dict(id="anthropic/claude-haiku-4.5", provider="anthropic", max_tokens=2048, price=(1.00, 5.00), out=150, cache=True),
    "r1_0528":   dict(id="deepseek/deepseek-r1-0528", provider="deepinfra", max_tokens=16000, price=(0.50, 2.15), out=2500),
}
CONDITIONS = {"zero_shot": [], "one_shot_merged": [7], "one_shot_unmerged": [215], "few_shot": [88, 140, 261]}
TWINS = {88: [57]}                       # index 57 is the same PR as few-shot example 88
PILOT_ROWS = [1, 60, 152, 200, 297]      # 152 has no contributor history, 297 is the longest PR
SUFFIX = {"A": "v12_nocomments", "B": "v12_comments", "C": "v12_nocomments_6defs"}
ORIGINAL_6 = ["clear_alignment_with_issue", "pr_not_aligned_with_issue", "manageable_number_of_changed_lines",
              "large_number_of_changed_lines", "high_contributor_acceptance_rate", "low_contributor_acceptance_rate"]

RED = {"PR not aligned with issue": "pr_not_aligned_with_issue",
       "Missing or inadequate test cases": "missing_or_inadequate_test_cases",
       "Low contributor acceptance rate": "low_contributor_acceptance_rate",
       "Negative sentiment in comments": "negative_sentiment_in_comments",
       "Large number of changed lines": "large_number_of_changed_lines",
       "Unclear or missing PR title": "unclear_or_missing_pr_title",
       "Unclear or missing PR description": "unclear_or_missing_pr_description",
       "Unclear or missing commit messages": "unclear_or_missing_commit_messages",
       "Poor code quality": "poor_code_quality",
       "Unresponsive after feedback": "unresponsive_after_feedback",
       "Fails tests": "fails_tests",
       "Risks breaking compatibility": "breaks_compatibility",
       "Solution is incorrect or inefficient": "solution_incorrect_or_inefficient",
       "Overengineered solution": "overengineered_solution"}
GREEN = {"Clear alignment with issue": "clear_alignment_with_issue",
         "Includes test cases": "includes_test_cases",
         "High contributor acceptance rate": "high_contributor_acceptance_rate",
         "Positive sentiment in comments": "positive_sentiment_in_comments",
         "Manageable number of changed lines": "manageable_number_of_changed_lines",
         "Clear PR title": "clear_pr_title",
         "Clear PR description": "clear_pr_description",
         "Clear commit message": "clear_commit_message",
         "Good code quality": "good_code_quality",
         "Responsive to feedback": "responsive_to_feedback"}
DISCUSSION = {"positive_sentiment_in_comments", "negative_sentiment_in_comments",
              "responsive_to_feedback", "unresponsive_after_feedback"}

# The ONLY columns a prompt may use. Everything else in the CSV is never handed to the prompt builder.
COLS_A = ["title", "body", "pr_commit_messages", "pr_diff", "issue_titles", "issue_description",
          "code_lines", "test_lines", "contributor_stats"]
COLS_B = COLS_A + ["pr_comments_full", "pr_review_comments_full", "pr_reviews", "pr_author"]   # pr_author only marks the author's comments


# ---------------------------------------------------------------- data
def clean(s):
    """Text for the prompt; removes broken unicode halves that crash the request."""
    if not isinstance(s, str) or not s.strip():
        return "(none)"
    return s.encode("utf-8", "ignore").decode("utf-8").strip()


def flag_list(v):
    if not isinstance(v, str) or not v.strip():
        return []
    try:
        return [x.strip() for x in ast.literal_eval(v)]
    except (ValueError, SyntaxError):
        return [x.strip() for x in v.split(",") if x.strip()]


def gold_flags(r):
    """Final columns if either is filled, otherwise Annotator 1. Never Annotator 2."""
    red, green = flag_list(r["Red Flags (Final)"]), flag_list(r["Green Flags (Final)"])
    if not (red or green):
        red, green = flag_list(r["Red Flags (Annotator 1)"]), flag_list(r["Green Flags (Annotator 1)"])
    return [RED[f] for f in red], [GREEN[f] for f in green]


def read_definitions():
    t = open(DEFINITIONS, encoding="utf-8").read()
    p1 = re.search(r"===== PART 1:[^\n]*\n(.*?)\n===== END OF PART 1", t, re.S).group(1)
    p2 = re.search(r"===== PART 2:[^\n]*\n(.*?)\n===== END OF PART 2", t, re.S).group(1)
    return p1.strip(), p2.strip()


def six_definitions(p1):
    """Run C: the opening line and the definitions of the 6 flags that the original prompt defined, word for word as in Run A."""
    out = ["Flag definitions:"]
    for block in p1.split("\n\n"):
        lines = block.split("\n")
        names = [m.group(1) for m in (re.match(r"- ([a-z_]+):", x) for x in lines) if m]
        if names and set(names) <= set(ORIGINAL_6):
            out += ["", *lines]
    assert set(re.findall(r"^- ([a-z_]+):", "\n".join(out), re.M)) == set(ORIGINAL_6)
    return "\n".join(out)


# ---------------------------------------------------------------- prompt
def discussion(v, authors, reviews=False):
    out = []
    for c in json.loads(v) if isinstance(v, str) else []:
        body = (c.get("body") or "").strip()
        state = f" [{c.get('state')}]" if reviews else ""
        who = ", PR author" if str(c.get("user")).lower() in authors else ""
        # A review with no text and state COMMENTED is only the wrapper of inline comments that are already listed.
        if body or (reviews and c.get("state") != "COMMENTED"):
            out.append(f"- {c.get('user')} ({c.get('assoc')}{who}){state}: {body or '(no text)'}")
    return clean("\n".join(out))


def pr_block(r, run):
    L = [f"PR Title: {clean(r['title'])}", f"Description: {clean(r['body'])}",
         "Commit Messages:", clean(r["pr_commit_messages"]), ""]
    if run == "B":
        authors = {str(json.loads(r["contributor_stats"]).get("contributor")).lower(), str(r["pr_author"]).lower()}
        L += ["PR Comments:", discussion(r["pr_comments_full"], authors), "",
              "Review Comments:", discussion(r["pr_review_comments_full"], authors), "",
              "Reviews:", discussion(r["pr_reviews"], authors, True), ""]
    L += ["Code Diff:", clean(r["pr_diff"]), "",
          f"Changed code lines: {int(r['code_lines'])}", f"Changed test lines: {int(r['test_lines'])}",
          f"Contributor Stats: {clean(r['contributor_stats'])}",
          f"Issue Title: {clean(r['issue_titles'])}", f"Issue Description: {clean(r['issue_description'])}"]
    return "\n".join(L)


class Prompts:
    def __init__(self):
        full = pd.read_csv(DATASET)
        assert len(full) == 300, "expected 300 rows"
        self.url = full["pr_url"].tolist()
        self.view = {"A": full[COLS_A], "B": full[COLS_B], "C": full[COLS_A]}
        self.p1, self.p2 = read_definitions()
        self.p6 = six_definitions(self.p1)
        used = {i for ex in CONDITIONS.values() for i in ex}
        # Outcome and labels are read for the example PRs only.
        self.answers = {i: ("yes" if bool(full.loc[i, "pr_merged"]) else "no", *gold_flags(full.loc[i])) for i in used}
        assert self.answers[7][0] == "yes" and self.answers[215][0] == "no"
        self.head = {(run, c): self._head(run, c) for run in "ABC" for c in CONDITIONS}

    def allowed(self, run):
        keep = lambda d: [f for f in d.values() if run == "B" or f not in DISCUSSION]
        return keep(RED), keep(GREEN)

    def _head(self, run, cond):
        """Everything that is the same for all PRs of a condition: instruction, definitions, examples."""
        red, green = self.allowed(run)
        s = ('Instruction:\nYou are a pull-request review assistant. Given PR metadata and code diff, first predict '
             'acceptance ("yes" or "no"), then select which flags apply.\nReturn valid JSON with exactly three keys: '
             '"accepted", "red_flags", and "green_flags"—no extra text.\n\n'
             f"Allowed red_flags: {', '.join(red)}\nAllowed green_flags: {', '.join(green)}\n\n{self.p6 if run == 'C' else self.p1}\n")
        if run == "B":
            s += f"\n{self.p2}\n"
        ex = CONDITIONS[cond]
        if ex:
            s += "\nHere is a worked example. Copy this structure exactly:\n" if len(ex) == 1 else \
                 "\nHere are some worked examples. Copy this structure exactly:\n"
            for n, i in enumerate(ex, 1):
                acc, r, g = self.answers[i]
                ans = json.dumps({"accepted": acc, "red_flags": [f for f in red if f in r],
                                  "green_flags": [f for f in green if f in g]})
                tag = f" {n}" if len(ex) > 1 else ""
                s += f"\nExample{tag} Input:\n{pr_block(self.view[run].loc[i], run)}\n\nExample{tag} Output:\n{ans}\n---\n"
        return s + "\nNow process this new PR:\n"

    def tail(self, run, i):
        return (pr_block(self.view[run].loc[i], run) +
                "\n\nAnswer with only the JSON object starting at '{' and ending at '}':")

    def build(self, run, cond, i):
        return self.head[run, cond], self.tail(run, i)

    def rows(self, cond):
        drop = set(CONDITIONS[cond]) | {t for e in CONDITIONS[cond] for t in TWINS.get(e, [])}
        return [i for i in range(300) if i not in drop]


def request_body(mkey, head, tail):
    m = MODELS[mkey]
    if m.get("cache"):   # same text; the repeated first part is billed at the lower cached price
        content = [{"type": "text", "text": head, "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": tail}]
    else:
        content = head + tail
    return {"model": m["id"], "messages": [{"role": "user", "content": content}], "temperature": TEMPERATURE,
            "max_tokens": m["max_tokens"], "usage": {"include": True},
            "provider": {"only": [m["provider"]], "allow_fallbacks": False}}


def fingerprint(mkey, head, tail):
    return hashlib.sha256(json.dumps(request_body(mkey, head, tail), sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- answers
def parse_answer(text):
    """First {...} block that is valid JSON and has 'accepted'. Raises ValueError otherwise."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and "accepted" in obj:
            acc = {"yes": "yes", "no": "no", "true": "yes", "false": "no"}.get(str(obj["accepted"]).strip().lower())
            if acc is None:
                raise ValueError(f"accepted is {obj['accepted']!r}")
            fl = lambda k: [str(x).strip() for x in (obj.get(k) or [])] if isinstance(obj.get(k) or [], list) else [str(obj[k])]
            return acc, fl("red_flags"), fl("green_flags")
    raise ValueError("no valid JSON answer")


class Stop(Exception):
    pass


class Failed(RuntimeError):
    def __init__(self, msg, cost):
        super().__init__(msg)
        self.cost = cost


def call(mkey, head, tail, key, stop):
    """Returns (reply, cost of empty replies that had to be thrown away)."""
    import requests
    last, wasted, empty = "", 0.0, 0
    for attempt in range(6):
        if stop.is_set():
            raise Stop("stopped")
        try:
            r = requests.post(API, json=request_body(mkey, head, tail), timeout=600,
                              headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 403 and "limit" not in r.text.lower() and "key" not in r.text.lower():
                last = f"HTTP 403: {r.text[:300]}"      # this PR's text was refused; the other PRs go on
                break
            if r.status_code in (401, 402, 403, 404):
                raise Stop({401: "OpenRouter did not accept the API key.", 402: "Not enough OpenRouter credit.",
                            403: "OpenRouter refused the key (often its credit limit).",
                            404: f"Provider '{MODELS[mkey]['provider']}' is not serving {MODELS[mkey]['id']}."}[r.status_code]
                           + " " + r.text[:300])
            if r.status_code == 200:
                d = r.json()
                ch = (d.get("choices") or [{}])[0]
                if not d.get("error") and not ch.get("error") and ((ch.get("message") or {}).get("content") or ch.get("finish_reason") == "length"):
                    return d, wasted
                wasted += (d.get("usage") or {}).get("cost") or 0
                empty += 1
                last = json.dumps(d.get("error") or ch.get("error") or "empty reply")[:300]
            else:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code == 400:
                    break
            if empty >= 3:                              # do not keep paying for empty replies
                break
        except (requests.exceptions.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"[:300]
        stop.wait(min(60, 3 * 2 ** attempt))
    raise Failed(last, wasted)


# ---------------------------------------------------------------- log (one line per answer, never overwritten)
def log_path(run, mkey, cond):
    return os.path.join(OUT, "raw", f"{mkey}_{cond}_{SUFFIX[run]}.jsonl")


def read_log(run, mkey, cond):
    p, out = log_path(run, mkey, cond), []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass          # half-written last line after a crash
    return out


def cells(runs="ABC", models=MODELS, conds=CONDITIONS):
    return [(r, m, c) for r in runs for m in models for c in conds]


def spent():
    return sum(x.get("cost") or 0 for k in cells() for x in read_log(*k))


def current(P, run, mkey, cond):
    """Finished answers that were made with the prompt and settings as they are now."""
    fp = {i: fingerprint(mkey, *P.build(run, cond, i)) for i in P.rows(cond)}
    return {x["index"]: x for x in read_log(run, mkey, cond)
            if x["status"] != "api_error" and fp.get(x["index"]) == x["prompt_sha"]}


def write_csv(P, run, mkey, cond):
    done = current(P, run, mkey, cond)
    if done:
        keep = ["index", "pr_url", "accepted", "red_flags", "green_flags", "error", "status", "model", "provider", "date_utc",
                "temperature", "max_tokens", "finish_reason", "prompt_tokens", "cached_tokens", "completion_tokens",
                "reasoning_tokens", "cost", "prompt_sha"]
        pd.DataFrame([done[i] for i in sorted(done)])[keep].to_csv(
            os.path.join(OUT, f"{mkey}_{cond}_{SUFFIX[run]}.csv"), index=False)


# ---------------------------------------------------------------- run
def api_key():
    k = os.environ.get("OPENROUTER_API_KEY", "")
    p = os.path.join(HERE, ".env")
    if not k and os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip().startswith("OPENROUTER_API_KEY"):
                k = line.split("=", 1)[1].strip().strip("\"'")
    if not k:
        sys.exit("No API key found. Put OPENROUTER_API_KEY=... in a file named .env next to this script.")
    return k


def execute(P, todo_cells, only_rows, budget, workers):
    key = api_key()
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    stop, lock = threading.Event(), threading.Lock()
    S = {"cost": spent(), "why": ""}
    print(f"Spent so far: ${S['cost']:.2f}. This script stops at ${budget:.2f}.\n")

    def one(run, mkey, cond, i):
        if stop.is_set():
            return
        if S["cost"] >= budget:
            S["why"] = f"budget of ${budget:.2f} reached"
            stop.set()
            return
        head, tail = P.build(run, cond, i)
        rec = dict(index=i, pr_url=P.url[i], run=run, model_key=mkey, condition=cond, accepted=None, red_flags="[]",
                   green_flags="[]", error=None, status="api_error", model=MODELS[mkey]["id"], provider=None,
                   date_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), temperature=TEMPERATURE,
                   max_tokens=MODELS[mkey]["max_tokens"], finish_reason=None, prompt_tokens=None, cached_tokens=None,
                   completion_tokens=None, reasoning_tokens=None, cost=0, prompt_sha=fingerprint(mkey, head, tail), raw=None)
        try:
            d, wasted = call(mkey, head, tail, key, stop)
            ch, u = d["choices"][0], d.get("usage") or {}
            raw = ch["message"].get("content") or ""
            pin, pout = MODELS[mkey]["price"]
            cost = u.get("cost")
            if cost is None:
                cost = ((u.get("prompt_tokens") or 0) * pin + (u.get("completion_tokens") or 0) * pout) / 1e6
            rec.update(raw=raw, model=d.get("model"), provider=d.get("provider"), finish_reason=ch.get("finish_reason"),
                       prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                       cached_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                       reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"), cost=cost + wasted)
            try:
                a, r, g = parse_answer(raw)
                rec.update(accepted=a, red_flags=str(r), green_flags=str(g), status="ok")
            except ValueError as e:
                rec.update(error=str(e), status="bad_answer")
        except Stop as e:
            if str(e) != "stopped":
                S["why"] = str(e)
            stop.set()
            return
        except Failed as e:
            rec.update(error=str(e), cost=e.cost)
        with lock:
            S["cost"] += rec["cost"] or 0
            with open(log_path(run, mkey, cond), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    try:
        for run, mkey, cond in todo_cells:
            rows = [i for i in P.rows(cond) if only_rows is None or i in only_rows]
            done = current(P, run, mkey, cond)
            todo = [i for i in rows if i not in done]
            t0, c0 = time.time(), S["cost"]
            if todo:
                one(run, mkey, cond, todo[0])        # first call alone, so the shared part is cached for the others
                with ThreadPoolExecutor(workers) as ex:
                    try:
                        list(ex.map(lambda i: one(run, mkey, cond, i), todo[1:]))
                    except KeyboardInterrupt:
                        stop.set()               # queued PRs must not be sent (or paid for) after Ctrl+C
                        raise
            write_csv(P, run, mkey, cond)
            done = {i: x for i, x in current(P, run, mkey, cond).items() if i in rows}
            bad = sum(x["status"] == "bad_answer" for x in done.values())
            fails = [x for x in read_log(run, mkey, cond) if x["status"] == "api_error" and x["index"] in rows and x["index"] not in done]
            if fails and not stop.is_set():
                print(f"  {len({x['index'] for x in fails})} PRs failed, last reason: {fails[-1]['error'][:200]}")
            print(f"Run {run} {mkey:10s} {cond:18s} {len(done):3d}/{len(rows)} answered, {bad} unreadable, "
                  f"${S['cost'] - c0:.3f}, {time.time() - t0:.0f}s, total ${S['cost']:.2f}", flush=True)
            if stop.is_set():
                break
    except KeyboardInterrupt:
        stop.set()
        S["why"] = "you pressed Ctrl+C"
    if S["why"]:
        print(f"\nSTOPPED: {S['why']}\nRun the same command again to continue; finished PRs are skipped.")
    return not S["why"]


# ---------------------------------------------------------------- check / status
def estimate(P, run, mkey, cond):
    """Rough USD for one cell from text length (3.25 characters per token, measured on the old Haiku runs)."""
    m = MODELS[mkey]
    rows = P.rows(cond)
    head = len(P.head[run, cond]) / 3.25
    tails = sum(len(P.tail(run, i)) for i in rows) / 3.25
    n = len(rows)
    shared = head * (1.25 + 0.1 * (n - 1)) if m.get("cache") and head >= 4096 else head * n
    return ((shared + tails) * m["price"][0] + n * m["out"] * m["price"][1]) / 1e6


def check(P):
    full = pd.read_csv(DATASET)
    problems = []
    allowed_text = full[COLS_A].fillna("").astype(str).agg("\n".join, axis=1)
    names_all = set(RED.values()) | set(GREEN.values())
    for run in "ABC":
        red, green = P.allowed(run)
        defs = P.p6 if run == "C" else P.p1 + ("\n" + P.p2 if run == "B" else "")
        defined = set(re.findall(r"^- ([a-z_]+):", defs, re.M))
        if defined != (set(ORIGINAL_6) if run == "C" else set(red + green)):
            problems.append(f"Run {run}: definitions and allowed flags differ: {defined ^ set(red + green)}")
    # No real PR title from the dataset may be quoted in the definitions.
    for i, t in enumerate(full["title"].fillna("")):
        if len(t.strip()) > 12 and t.strip().lower() in (P.p1 + P.p2).lower():
            problems.append(f"definitions quote the real title of row {i}: {t}")
    n = 0
    note_cols = [c for c in full.columns if c.startswith("Notes") or c.startswith("Evidence")]
    for cond, ex in CONDITIONS.items():
        for run in "AC":
            if any(f in P.head[run, cond] for f in DISCUSSION):
                problems.append(f"Run {run} {cond}: a discussion flag is in the prompt")
        for run in "ABC":
            for m in re.finditer(r"Output:\n(\{.*\})", P.head[run, cond]):
                a = json.loads(m.group(1))
                red, green = P.allowed(run)
                if not (set(a["red_flags"]) <= set(red) and set(a["green_flags"]) <= set(green)):
                    problems.append(f"Run {run} {cond}: example answer uses a name that is not allowed")
        for i in P.rows(cond):
            for run in "ABC":
                text = "".join(P.build(run, cond, i))
                n += 1
                src = [i] + ex
                for j in src:
                    for c in note_cols:
                        for line in str(full.loc[j, c]).splitlines():
                            if len(line) > 40 and line in text and line not in allowed_text[j]:
                                problems.append(f"Run {run} {cond} row {i}: annotator note of row {j}")
                    if run != "B":
                        for c in ["pr_comments_full", "pr_review_comments_full", "pr_reviews"]:
                            for x in json.loads(full.loc[j, c]) if isinstance(full.loc[j, c], str) else []:
                                b = (x.get("body") or "").strip()
                                if len(b) > 40 and b in text and b not in allowed_text[j]:
                                    problems.append(f"Run {run} {cond} row {i}: comment text of row {j}")
                        for c in ["closed_at", "merged_at", "first_feedback_at"]:
                            v = str(full.loc[j, c])
                            if len(v) > 12 and v in text and v not in allowed_text[j]:
                                problems.append(f"Run {run} {cond} row {i}: date {c} of row {j}")
    print(f"Script version: {VERSION}")
    print(f"Built {n} prompts. Flags: Run A {len(sum(P.allowed('A'), []))}, Run B {len(sum(P.allowed('B'), []))}.")
    print("PRs per condition:", {c: len(P.rows(c)) for c in CONDITIONS})
    print("Longest prompt: about", round(max(len("".join(P.build(r, c, i))) for r in "ABC" for c in CONDITIONS for i in P.rows(c)) / 3.25), "tokens")
    os.makedirs(PROMPTS, exist_ok=True)
    for run in "ABC":
        for cond in CONDITIONS:
            with open(os.path.join(PROMPTS, f"{cond}_{SUFFIX[run]}.txt"), "w", encoding="utf-8") as f:
                f.write(P.head[run, cond] + "[THE PR TO JUDGE GOES HERE]\n\nAnswer with only the JSON object starting at '{' and ending at '}':")
    print(f"Final prompt texts saved in {os.path.basename(PROMPTS)}/.\n\nEstimated cost in USD:")
    T = Counter()
    for mkey in MODELS:
        a = {c: estimate(P, "A", mkey, c) for c in CONDITIONS}
        b = {c: estimate(P, "B", mkey, c) for c in CONDITIONS}
        T["C"] += estimate(P, "C", mkey, "zero_shot")
        T["A"] += sum(a.values()); T["Bz"] += b["zero_shot"]; T["B"] += sum(b.values())
        print(f"  {mkey:10s} Run A {sum(a.values()):6.2f} | Run B zero-shot only {b['zero_shot']:5.2f} | Run B all four {sum(b.values()):6.2f}")
    print(f"  {'TOTAL':10s} Run A {T['A']:6.2f} | Run B zero-shot only {T['Bz']:5.2f} | Run B all four {T['B']:6.2f}")
    print(f"  Run C zero-shot only, all 4 models: {T['C']:.2f}")
    print("\nPROBLEMS:\n  " + "\n  ".join(sorted(set(problems))) if problems else "\nNo leaks or prompt problems found.")
    return not problems


def status(P):
    ratio = {}
    for mkey in MODELS:
        real = est = 0
        for run in "ABC":
            for cond in CONDITIONS:
                n = len(P.rows(cond))
                for x in current(P, run, mkey, cond).values():
                    real += x["cost"] or 0
                    est += estimate(P, run, mkey, cond) / n
        ratio[mkey] = real / est if est else None
    left = defaultdict(float)
    for run, mkey, cond in cells():
        done = current(P, run, mkey, cond)
        n = len(P.rows(cond))
        if done:
            print(f"Run {run} {mkey:10s} {cond:18s} {len(done):3d}/{n}, "
                  f"unreadable {sum(x['status'] == 'bad_answer' for x in done.values())}, "
                  f"providers {dict(Counter(x['provider'] for x in done.values()))}, models {sorted({x['model'] for x in done.values()})}")
        left[run if run == "A" else (f"{run} zero-shot" if cond == "zero_shot" else f"{run} other")] += \
            estimate(P, run, mkey, cond) * (1 - len(done) / n) * (ratio[mkey] or 1)
    print(f"\nSpent so far: ${spent():.2f}")
    print("Real cost compared with my estimate:", {k: (f"x{v:.2f}" if v else "no data yet") for k, v in ratio.items()})
    print("Still to pay (corrected by real costs so far): " + ", ".join(f"Run {k} ${v:.2f}" for k, v in left.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "pilot", "run", "status"])
    ap.add_argument("--run", choices=["A", "B", "C"])
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--budget", type=float, default=27.0, help="stop when this many dollars are spent in total")
    ap.add_argument("--workers", type=int, default=8, help="calls at the same time")
    a = ap.parse_args()
    P = Prompts()
    if a.command == "check":
        sys.exit(0 if check(P) else 1)
    if a.command == "status":
        return status(P)
    if a.command == "run" and not a.run:
        sys.exit("Say which run: --run A, --run B or --run C")
    if a.command == "pilot":
        execute(P, cells("A", a.models, a.conditions), PILOT_ROWS, min(a.budget, 2.0), a.workers)
        print()
        return status(P)
    execute(P, cells(a.run, a.models, a.conditions), None, a.budget, a.workers)


if __name__ == "__main__":
    main()
