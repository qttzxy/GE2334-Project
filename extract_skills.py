#!/usr/bin/env python3
"""
GE2340 Group 5, Phase 2 - LLM skill extraction component.

Reads students-v10.csv, sends each Skills_Description to a local LLM through
Ollama, and writes predicted_skills.csv with one row per student.

Design notes (why the code looks like this):
  * Streaming writes + --resume, so a crash at record 150 does not cost you 150 calls.
  * Every response is validated against the six-key contract before it is accepted.
  * Failures are logged to failures.csv instead of silently becoming zeros.
  * Run metadata (model, prompt hash, timings) goes to run_log.json, because the
    report has to state the model version, the prompt, and the batch time.
  * --backend rules is an OFFLINE sanity backend (regular-expression matching).
    It exists to prove the plumbing works and to give the grouping stage a table to build
    the ILP against before the model is installed. It is NOT the deliverable.

Usage:
  python extract_skills.py --dry-run --limit 1              # see what the model sees
  python extract_skills.py --backend rules                   # offline baseline, all 200
  python extract_skills.py --limit 1                         # smoke test one record
  python extract_skills.py --resume                           # full run, resumable
"""


import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

SKILLS = [
    "Programming",
    "Vibe_Coding",
    "Data_Cleaning",
    "Data_Analysis",
    "Data_Visualization",
    "Presentation",
]

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Offline sanity backend: phrase rules derived from the written definitions.
# ---------------------------------------------------------------------------
RULE_PATTERNS = {
    "Programming": [
        r"python", r"c\+\+", r"\bjava\b", r"\bR (?:scripts|Studio)\b",
        r"\buse R for stats\b", r"html and css",
    ],
    "Vibe_Coding": [
        r"vibe coding", r"ai tools", r"ai coding tools", r"ai coding editors",
        r"ai assistants", r"ai editors", r"natural language prompts",
    ],
    "Data_Cleaning": [
        r"impute null", r"missing values", r"preprocess raw", r"tidy up raw data",
        r"data wrangling", r"formatting errors", r"noisy tables", r"clean messy csv",
        r"clean large spreadsheets", r"wrangle unstructured", r"remove duplicates",
    ],
    "Data_Analysis": [
        r"statistically significant trends", r"exploratory data analysis",
        r"summary statistics", r"statistical modeling", r"correlation checks",
        r"hypothesis tests", r"regression models", r"dig into metrics",
        r"key insights", r"clustering and classification", r"quantitative evaluations",
        r"a/b test", r"statistical analysis of survey",
    ],
    "Data_Visualization": [
        r"interactive dashboards", r"bar charts", r"matplotlib", r"seaborn",
        r"clean plots", r"visual reports", r"visual summaries", r"powerbi",
        r"visual charts", r"show trends", r"tableau", r"scatter plots", r"heatmaps",
    ],
    "Presentation": [
        r"oral presentations", r"pitch proposals", r"public speaking",
        r"project pitches", r"q&a", r"slide decks", r"narrate presentations",
        r"organize slides", r"present our team", r"present findings clearly",
        r"technical results to non-technical", r"group demos",
    ],
}


def rule_extract(description):
    text = description.lower()
    return {
        s: int(any(re.search(p, text) for p in RULE_PATTERNS[s])) for s in SKILLS
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_students(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"SID", "Skills_Description"}
    missing = required - set(rows[0].keys())
    if missing:
        sys.exit(f"input file is missing columns: {sorted(missing)}")
    return rows


def load_prompt(path, default_text):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return default_text


def load_done_sids(out_path):
    if not os.path.exists(out_path):
        return set()
    with open(out_path, encoding="utf-8", newline="") as f:
        return {r["SID"] for r in csv.DictReader(f)}


def write_header_once(out_path):
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(["SID"] + SKILLS)


def append_row(out_path, sid, labels):
    with open(out_path, "a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([sid] + [labels[s] for s in SKILLS])


def append_failure(path, sid, attempt, error):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["SID", "attempt", "error"])
        w.writerow([sid, attempt, str(error)[:300]])


# ---------------------------------------------------------------------------
# Response validation: this is the part that catches silent corruption.
# ---------------------------------------------------------------------------
def parse_labels(raw):
    """Accept a JSON object with the six keys valued 0/1. Raise otherwise."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # A model that chats instead of emitting JSON sometimes wraps the object.
        m = re.search(r"\{[^{}]*\}", text, re.S)
        if not m:
            raise ValueError(f"no JSON object found in: {raw[:120]!r}")
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("response is not a JSON object")
    if set(obj.keys()) != set(SKILLS):
        raise ValueError(f"wrong key set: {sorted(obj.keys())}")
    out = {}
    for s in SKILLS:
        v = obj[s]
        if isinstance(v, bool):
            v = int(v)
        elif isinstance(v, str) and v.strip() in {"0", "1"}:
            v = int(v.strip())
        if v not in (0, 1):
            raise ValueError(f"value for {s} is {v!r}, not 0/1")
        out[s] = int(v)
    return out


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------
def ollama_chat(host, model, system_prompt, user_prompt, temperature, seed, timeout):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",                 # Ollama constrains decoding to valid JSON
        "options": {                       # greedy decoding keeps the run reproducible
            "temperature": temperature,
            "seed": seed,
            "num_ctx": 4096,
            "num_predict": 64,
        },
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=r"students-v10.csv")
    ap.add_argument("--output", default=None,
                    help="default: out/predicted_skills.csv (or ..._rules.csv for the rules backend)")
    ap.add_argument("--backend", choices=["ollama", "rules"], default="ollama")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--system-prompt", default=os.path.join(HERE, "prompts", "system_v1.txt"))
    ap.add_argument("--user-template", default=os.path.join(HERE, "prompts", "user_template_v1.txt"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None, help="process only the first N pending records")
    ap.add_argument("--resume", action="store_true", help="skip SIDs already present in the output file")
    ap.add_argument("--dry-run", action="store_true", help="print the rendered prompt for the first record and exit")
    args = ap.parse_args()

    out_path = args.output or os.path.join(
        HERE, "out", "predicted_skills_rules.csv" if args.backend == "rules" else "predicted_skills.csv"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    students = load_students(args.input)
    system_prompt = load_prompt(args.system_prompt, "")
    user_template = load_prompt(
        args.user_template,
        'Student ID: {sid}\nSelf-introduction: "{description}"\n\nReturn the JSON object now.\n',
    )

    if args.backend == "ollama" and not system_prompt.strip():
        sys.exit(f"system prompt not found: {args.system_prompt}")

    first = students[0]
    rendered = user_template.format(sid=first["SID"], description=first["Skills_Description"])
    if args.dry_run:
        print("=== SYSTEM PROMPT ===")
        print(system_prompt)
        print("=== USER PROMPT (record 1) ===")
        print(rendered)
        return

    done = load_done_sids(out_path) if args.resume else set()
    if not args.resume and os.path.exists(out_path):
        # Fresh run: never append onto a table from an earlier experiment.
        os.replace(out_path, out_path + ".previous")
    write_header_once(out_path)

    pending = [r for r in students if r["SID"] not in done]
    if args.limit:
        pending = pending[: args.limit]

    fail_path = os.path.join(os.path.dirname(out_path), "failures.csv")
    latencies, n_retried = [], 0
    t_start = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for i, row in enumerate(pending, 1):
        sid, desc = row["SID"], row["Skills_Description"]
        if not desc.strip():
            append_failure(fail_path, sid, 0, "empty description")
            print(f"[{i}/{len(pending)}] {sid} SKIPPED empty description")
            continue

        user_prompt = user_template.format(sid=sid, description=desc)
        labels, last_error = None, None
        t0 = time.time()
        for attempt in range(1, args.max_retries + 1):
            try:
                if args.backend == "rules":
                    labels = rule_extract(desc)
                else:
                    raw = ollama_chat(args.host, args.model, system_prompt, user_prompt,
                                      args.temperature, args.seed, args.timeout)
                    labels = parse_labels(raw)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_error = e
                time.sleep(min(2 ** attempt, 10))     # back off before retrying
                n_retried += 1
            except (ValueError, json.JSONDecodeError) as e:
                last_error = e
                n_retried += 1                          # schema violation: retry once more
        dt = (time.time() - t0) * 1000

        if labels is None:
            append_failure(fail_path, sid, args.max_retries, last_error)
            print(f"[{i}/{len(pending)}] {sid} FAILED after {args.max_retries} attempts: {last_error}")
            continue

        append_row(out_path, sid, labels)
        latencies.append(dt)
        flagged = [s for s in SKILLS if labels[s] == 1]
        print(f"[{i}/{len(pending)}] {sid} {dt/1000:5.1f}s -> {','.join(flagged) or 'none'}")

    total = time.time() - t_start
    print("\n--- summary ---")
    print(f"processed      : {len(latencies)} / {len(pending)}")
    print(f"batch time     : {total:.1f}s")

    if latencies:
        print(f"mean latency   : {sum(latencies)/len(latencies)/1000:.2f}s per record")
        print(f"retry attempts : {n_retried}")

    ids = load_done_sids(out_path) if os.path.exists(out_path) else set()
    print(f"unique SIDs on disk : {len(ids)}")

    log = {
        "backend": args.backend,
        "model": args.model if args.backend == "ollama" else "rules",
        "temperature": args.temperature,
        "seed": args.seed,
        "system_prompt": os.path.relpath(args.system_prompt, HERE),
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest()[:16],
        "output": os.path.basename(out_path),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch_seconds": round(total, 1),
        "processed": len(latencies),
        "pending_at_start": len(pending),
        "retry_attempts": n_retried,
        "unique_sids_on_disk": len(ids),
    }
    with open(os.path.join(os.path.dirname(out_path), "run_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    if len(ids) < 200:
        print(f"WARNING: expected 200 unique SIDs, found {len(ids)}. Check failures.csv.")
    if os.path.exists(fail_path):
        print(f"failures logged to {os.path.relpath(fail_path, HERE)}")


if __name__ == "__main__":
    main()
