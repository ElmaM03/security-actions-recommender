#!/usr/bin/env python3
"""
Check, for every dependent repo, whether its GitHub Actions workflows actually
use the security action it was listed under.

Input : output/dependents_clean.csv  (one row per action_slug x dep_repo)
        Works whether the file is a real CSV or an Excel file saved as .csv.
Output: output/dependents_usage.csv  (input columns + usage columns, one row per
                                      action_slug x dep_repo)
        output/usage_by_action.csv   (per action: used / not used / unknown counts)
        output/workflow_scan.sqlite  (raw scan results; resumable)

How it works
  * Each UNIQUE dep_repo is fetched once (a repo can appear under several actions).
  * One GraphQL query fetches, for ~20 repos at a time, the text of every
    .yml/.yaml file directly inside .github/workflows/ on the default branch,
    plus a root action.yml / action.yaml (composite actions).
  * The raw `uses:` references are stored. Matching against each action happens
    at export time, so you can change the matching rules and re-export without
    re-fetching anything.

Setup:
    pip install requests pyyaml openpyxl
    set GITHUB_TOKEN=...          (Windows cmd)   |   export GITHUB_TOKEN=...   (bash)
    $env:GITHUB_TOKEN="..."                         (PowerShell)

Usage:
    python scan_workflows.py scan                      # fetch + store (resumable)
    python scan_workflows.py scan --limit 200          # quick test on 200 repos
    python scan_workflows.py export                    # build the CSVs
    python scan_workflows.py status
    python scan_workflows.py all

Ctrl-C any time; re-run the same command to continue.
Add --retry-errors to re-try repos that failed earlier.
"""
import argparse
import csv
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict

import requests
import yaml

GQL = "https://api.github.com/graphql"

FIELDS = """
  defaultBranchRef { name target { oid } }
  wf: object(expression: "HEAD:.github/workflows") {
    ... on Tree { entries { name type object { ... on Blob { text byteSize isTruncated } } } }
  }
  a1: object(expression: "HEAD:action.yml")  { ... on Blob { text isTruncated } }
  a2: object(expression: "HEAD:action.yaml") { ... on Blob { text isTruncated } }
"""

SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.I)
TAG_RE = re.compile(r"^v?\d+(\.\d+)*([-+].*)?$")
USES_FALLBACK_RE = re.compile(r"^\s*-?\s*uses:\s*['\"]?([^\s'\"#]+)", re.M)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------- input
def read_table(path):
    """Read a CSV, or an Excel file that was saved with a .csv extension."""
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic == b"PK\x03\x04":  # xlsx is a zip
        import openpyxl
        with open(path, "rb") as xfh:  # file handle: openpyxl rejects a .csv extension by name
            wb = openpyxl.load_workbook(xfh, read_only=True, data_only=True)
            rows = list(wb.active.iter_rows(values_only=True))
        header = [str(h).strip() for h in rows[0]]
        return header, [
            {h: ("" if v is None else v) for h, v in zip(header, r)} for r in rows[1:]
        ]
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                rd = csv.DictReader(fh)
                rows = list(rd)
                return [h.strip() for h in rd.fieldnames], rows
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not read {path}")


# --------------------------------------------------------------------- db
def init_db(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS repo_scan(
            repo TEXT PRIMARY KEY,
            status TEXT,          -- ok | no_workflows | empty | not_found | error
            default_branch TEXT,
            commit_sha TEXT,
            n_files INTEGER,
            n_truncated INTEGER,
            n_parse_errors INTEGER,
            files_json TEXT,      -- [{name, uses:[raw...], triggers:[...], parse_ok}]
            scanned_at TEXT,
            note TEXT
        );
        """
    )
    return db


# ------------------------------------------------------------ yaml parsing
def extract_uses(node, out):
    """Collect every `uses:` string under jobs.*.uses, jobs.*.steps[*].uses
    and runs.steps[*].uses (composite actions)."""
    if not isinstance(node, dict):
        return
    if isinstance(node.get("uses"), str):
        out.append(node["uses"].strip())
    for step in node.get("steps") or []:
        if isinstance(step, dict) and isinstance(step.get("uses"), str):
            out.append(step["uses"].strip())


def parse_workflow(name, text):
    """Returns dict(name, uses, triggers, parse_ok)."""
    uses, triggers, ok = [], [], True
    try:
        doc = yaml.safe_load(text)
        if not isinstance(doc, dict):
            raise ValueError("not a mapping")
        for job in (doc.get("jobs") or {}).values():
            extract_uses(job, uses)
        extract_uses(doc.get("runs"), uses)  # composite action.yml
        on = doc.get("on", doc.get(True))    # YAML 1.1 parses bare `on` as True
        if isinstance(on, str):
            triggers = [on]
        elif isinstance(on, list):
            triggers = [str(x) for x in on]
        elif isinstance(on, dict):
            triggers = [str(k) for k in on]
    except Exception:
        ok = False
        uses = [m.group(1) for m in USES_FALLBACK_RE.finditer(text)]
    return {"name": name, "uses": uses, "triggers": triggers, "parse_ok": ok}


# ---------------------------------------------------------- uses: matching
def parse_uses(raw):
    """-> dict(kind, repo, sub, ref, ref_type) or None.
    kind: action | reusable | local | docker"""
    raw = raw.strip()
    if raw.startswith(("./", "../")):
        return {"kind": "local", "repo": None, "sub": raw, "ref": "", "ref_type": ""}
    if raw.startswith("docker://"):
        return {"kind": "docker", "repo": None, "sub": raw, "ref": "", "ref_type": ""}
    path, _, ref = raw.partition("@")
    parts = path.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return None
    sub = "/".join(parts[2:])
    if SHA_RE.match(ref):
        rt = "sha"
    elif TAG_RE.match(ref):
        rt = "tag"
    elif ref:
        rt = "branch_other"
    else:
        rt = ""
    return {
        "kind": "reusable" if sub.startswith(".github/workflows/") else "action",
        "repo": f"{parts[0]}/{parts[1]}".lower(),
        "sub": sub,
        "ref": ref,
        "ref_type": rt,
    }


# ------------------------------------------------------------------ GraphQL
class RateLimited(Exception):
    pass


def gql_request(session, query):
    for attempt in range(5):
        try:
            resp = session.post(GQL, json={"query": query}, timeout=90)
        except requests.RequestException as e:
            log(f"network error: {e}; retry {attempt + 1}/5")
            time.sleep(15 * (attempt + 1))
            continue
        if resp.status_code == 401:
            sys.exit("GitHub rejected the token (401). Check GITHUB_TOKEN.")
        if resp.status_code in (403, 429):
            wait = int(resp.headers.get("Retry-After", 0)) or 60 * (attempt + 1)
            reset = resp.headers.get("x-ratelimit-reset")
            if resp.headers.get("x-ratelimit-remaining") == "0" and reset:
                wait = max(wait, int(reset) - int(time.time()) + 5)
            log(f"HTTP {resp.status_code}: sleeping {wait}s")
            time.sleep(min(wait, 3700))
            continue
        if resp.status_code in (502, 503, 504):
            time.sleep(10 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("GraphQL request kept failing")


def build_query(repos):
    parts = []
    for i, r in enumerate(repos):
        owner, name = r.split("/", 1)
        parts.append(f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{{FIELDS}}}")
    return "query{" + " ".join(parts) + " rateLimit{remaining resetAt}}"


def result_from_node(node):
    """Turn one GraphQL repository node into a repo_scan record."""
    if node is None:
        return {"status": "not_found"}
    branch = node.get("defaultBranchRef")
    if not branch:
        return {"status": "empty"}
    rec = {
        "default_branch": branch.get("name"),
        "commit_sha": (branch.get("target") or {}).get("oid"),
    }
    files, n_trunc = [], 0
    entries = ((node.get("wf") or {}).get("entries")) or []
    for e in sorted(entries, key=lambda x: x["name"]):
        if e.get("type") != "blob" or not e["name"].lower().endswith((".yml", ".yaml")):
            continue
        blob = e.get("object") or {}
        if blob.get("isTruncated") or blob.get("text") is None:
            n_trunc += 1
            continue
        files.append(parse_workflow(e["name"], blob["text"]))
    for key, fname in (("a1", "action.yml"), ("a2", "action.yaml")):
        blob = node.get(key)
        if blob and blob.get("text") is not None and not blob.get("isTruncated"):
            f = parse_workflow("ROOT:" + fname, blob["text"])
            if f["uses"]:
                files.append(f)
    rec.update(
        files=files,
        n_truncated=n_trunc,
        status="ok" if any(not f["name"].startswith("ROOT:") for f in files) else "no_workflows",
    )
    return rec


def fetch_batch(session, repos):
    """Returns {repo: record}. Splits the batch in half if GitHub chokes on it."""
    try:
        out = gql_request(session, build_query(repos))
        errs = [e for e in (out.get("errors") or []) if e.get("type") != "NOT_FOUND"]
        data = out.get("data")
        if errs or data is None:
            raise RuntimeError(f"GraphQL errors: {str(errs)[:300]}")
        rl = data.get("rateLimit") or {}
        results = {r: result_from_node(data.get(f"r{i}")) for i, r in enumerate(repos)}
        return results, rl
    except RuntimeError as e:
        if len(repos) == 1:
            return {repos[0]: {"status": "error", "note": str(e)[:300]}}, {}
        mid = len(repos) // 2
        log(f"batch of {len(repos)} failed ({str(e)[:80]}); splitting")
        a, rl1 = fetch_batch(session, repos[:mid])
        b, rl2 = fetch_batch(session, repos[mid:])
        a.update(b)
        return a, rl2 or rl1


# -------------------------------------------------------------------- scan
def unique_repos(rows):
    seen, out = set(), []
    for r in rows:
        d = str(r["dep_repo"]).strip()
        if d and "/" in d and d.lower() not in seen:
            seen.add(d.lower())
            out.append(d)
    return sorted(out, key=str.lower)


def stage_scan(db, args):
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("Set GITHUB_TOKEN in your environment first (never hard-code it).")
    _, rows = read_table(args.input)
    repos = unique_repos(rows)
    done_states = ("ok", "no_workflows", "empty", "not_found") + (() if args.retry_errors else ("error",))
    done = {r[0].lower() for r in db.execute(
        f"SELECT repo FROM repo_scan WHERE status IN ({','.join('?' * len(done_states))})", done_states)}
    todo = [r for r in repos if r.lower() not in done]
    if args.limit:
        todo = todo[: args.limit]
    log(f"{len(repos)} unique dependent repos, {len(todo)} still to scan")

    session = requests.Session()
    session.headers.update({"Authorization": f"bearer {token}"})
    B = args.batch_size
    t0 = time.time()
    for i in range(0, len(todo), B):
        chunk = todo[i:i + B]
        results, rl = fetch_batch(session, chunk)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for repo, rec in results.items():
            files = rec.get("files", [])
            db.execute(
                "INSERT OR REPLACE INTO repo_scan VALUES(?,?,?,?,?,?,?,?,?,?)",
                (repo, rec["status"], rec.get("default_branch"), rec.get("commit_sha"),
                 len([f for f in files if not f["name"].startswith("ROOT:")]),
                 rec.get("n_truncated", 0),
                 sum(1 for f in files if not f["parse_ok"]),
                 json.dumps(files) if files else None, now, rec.get("note")),
            )
        db.commit()
        n = min(i + B, len(todo))
        rate = n / max(time.time() - t0, 1)
        eta = (len(todo) - n) / rate / 60 if rate else 0
        log(f"scanned {n}/{len(todo)}  (~{eta:.0f} min left)  rate-limit remaining: {rl.get('remaining')}")
        if rl.get("remaining") is not None and rl["remaining"] < 100:
            log("rate limit nearly exhausted; sleeping 15 min")
            time.sleep(900)


# ------------------------------------------------------------------ export
def load_catalogue(rows, catalogue_db):
    cat = {str(r["action_repo"]).strip().lower() for r in rows if r.get("action_repo")}
    if catalogue_db and os.path.exists(catalogue_db):
        c = sqlite3.connect(catalogue_db)
        cat |= {r[0].lower() for r in c.execute("SELECT repo FROM actions WHERE repo IS NOT NULL")}
        c.close()
    return cat


def evaluate(scan, action_repo, catalogue):
    """Compute usage columns for one (dep_repo, action) pair from its scan record."""
    blank = dict(uses_action="", n_files_with_action="", n_workflow_files="", ref_type="", ref="",
                 triggers="", n_security_actions_in_repo="", reusable_unresolved="",
                 n_parse_errors="", n_truncated="", default_branch="", snapshot_sha="")
    if scan is None:
        return dict(blank, scan_status="not_scanned")
    status, branch, sha, n_files, n_trunc, n_perr, files_json = scan
    base = dict(blank, scan_status=status, default_branch=branch or "", snapshot_sha=sha or "")
    if status in ("not_found", "error"):
        return base  # unknown: leave uses_action empty so it drops out of the model
    files = json.loads(files_json) if files_json else []
    target = action_repo.lower()
    hits, sec_found, unresolved = [], set(), 0
    for f in files:
        file_hit = False
        for raw in f["uses"]:
            p = parse_uses(raw)
            if not p:
                continue
            if p["kind"] == "reusable":
                unresolved += 1
            if p["repo"]:
                if p["repo"] in catalogue:
                    sec_found.add(p["repo"])
                if p["repo"] == target and p["kind"] == "action":
                    hits.append((f, p))
                    file_hit = True
        f["_hit"] = file_hit
    wf_files = [f for f in files if not f["name"].startswith("ROOT:")]
    out = dict(
        base,
        uses_action=bool(hits),
        n_files_with_action=len({f["name"] for f, _ in hits}),
        n_workflow_files=n_files or 0,
        n_security_actions_in_repo=len(sec_found),
        reusable_unresolved=unresolved,
        n_parse_errors=n_perr or 0,
        n_truncated=n_trunc or 0,
    )
    if hits:
        f0, p0 = hits[0]
        out["ref_type"], out["ref"] = p0["ref_type"], p0["ref"]
        out["triggers"] = ";".join(sorted({t for f, _ in hits for t in f["triggers"]}))
    del wf_files
    return out


NEW_COLS = ["scan_status", "uses_action", "n_files_with_action", "n_workflow_files", "ref_type", "ref",
            "triggers", "n_security_actions_in_repo", "reusable_unresolved", "n_parse_errors",
            "n_truncated", "default_branch", "snapshot_sha"]


def stage_export(db, args):
    header, rows = read_table(args.input)
    catalogue = load_catalogue(rows, args.catalogue_db)
    scans = {r[0].lower(): r[1:] for r in db.execute(
        "SELECT repo, status, default_branch, commit_sha, n_files, n_truncated, n_parse_errors, files_json "
        "FROM repo_scan")}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "dependents_usage.csv")
    per_action = defaultdict(lambda: defaultdict(int))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header + NEW_COLS)
        for r in rows:
            ev = evaluate(scans.get(str(r["dep_repo"]).strip().lower()), str(r["action_repo"]), catalogue)
            w.writerow([r[h] for h in header] + [ev[c] for c in NEW_COLS])
            a = per_action[(r["action_slug"], r["action_repo"])]
            a["n_dependents"] += 1
            if ev["uses_action"] is True:
                a["used"] += 1
            elif ev["uses_action"] is False:
                a["not_used"] += 1
                if ev["scan_status"] == "no_workflows":
                    a["no_workflows"] += 1
            else:
                a["unknown"] += 1
    log(f"wrote {path}")
    path2 = os.path.join(args.out, "usage_by_action.csv")
    with open(path2, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["action_slug", "action_repo", "n_dependents", "used", "not_used",
                    "of_which_no_workflows", "unknown"])
        for (slug, repo), a in sorted(per_action.items(), key=lambda kv: -kv[1]["n_dependents"]):
            w.writerow([slug, repo, a["n_dependents"], a["used"], a["not_used"],
                        a["no_workflows"], a["unknown"]])
    log(f"wrote {path2}")
    tot = defaultdict(int)
    for a in per_action.values():
        for k, v in a.items():
            tot[k] += v
    print(f"\nTOTAL rows {tot['n_dependents']}: used={tot['used']}  not_used={tot['not_used']} "
          f"(no workflows: {tot['no_workflows']})  unknown={tot['unknown']}")


def stage_status(db, args):
    for status, n in db.execute("SELECT status, COUNT(*) FROM repo_scan GROUP BY status"):
        print(f"{status:14s}: {n}")
    print("total scanned  :", db.execute("SELECT COUNT(*) FROM repo_scan").fetchone()[0])


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["scan", "export", "status", "all"])
    ap.add_argument("--input", default=os.path.join("output", "dependents_clean.csv"))
    ap.add_argument("--out", default="output")
    ap.add_argument("--db", default=os.path.join("output", "workflow_scan.sqlite"))
    ap.add_argument("--catalogue-db", default="dependents.sqlite",
                    help="optional: your earlier SQLite file; its actions.repo values widen the "
                         "'any security action' catalogue beyond the actions in the input CSV")
    ap.add_argument("--batch-size", type=int, default=20, help="repos per GraphQL query")
    ap.add_argument("--limit", type=int, default=0, help="scan only this many repos (testing)")
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()

    db = init_db(args.db)
    try:
        if args.stage in ("scan", "all"):
            stage_scan(db, args)
        if args.stage in ("export", "all"):
            stage_export(db, args)
        if args.stage == "status":
            stage_status(db, args)
    except KeyboardInterrupt:
        log("interrupted - progress is saved, re-run to resume")
    finally:
        db.commit()
        db.close()


if __name__ == "__main__":
    main()