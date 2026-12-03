#!/usr/bin/env python3
"""
08_code_search_dependents.py
Find repos that use each security action by searching their workflow files with the
GitHub code search API. This fills the gaps in GitHub's "dependents" pages, which
show 0 for many actions that are widely used (e.g. zizmorcore/zizmor-action).

Steps (run in order; each step is resumable):

  export GITHUB_TOKEN=ghp_...            # never commit this

  # 0) quick test on one action
  python 08_code_search_dependents.py search --repos zizmorcore/zizmor-action

  # 1) search: actions with 0 dependents, plus the ones capped at ~3,000
  python 08_code_search_dependents.py search --actions actions1.csv --only zero,capped \
         --extras extra_actions.json

  # 2) enrich: stars / fork / archived / created / pushed / commits / language
  python 08_code_search_dependents.py enrich

  # 3) merge with the dependents-page data, de-duplicated
  python 08_code_search_dependents.py merge --dependents dependents1.csv

Outputs:
  cs_cache/<owner>__<repo>.json   raw cached results per action (resume point)
  cs_dependents.csv               one row per (action, repo, workflow file)
  cs_summary.csv                  per-action counts (reported, collected, unique repos)
  cs_dependents_enriched.csv      cs_dependents + repo metadata, one row per (action, repo)
  dependents_merged.csv           dependents page + code search, with a `source` column

Notes / limits (put these in threats to validity):
  * Code search only covers default branches and files < 384 KB.
  * The REST API uses GitHub's legacy search engine, so its totals can differ
    from the web UI's (the 14.2k you saw in the browser).
  * At most 1,000 results per query; we split queries by file size to get around
    this, up to --max-per-action files per action.
  * Search rate limit is ~10 requests/minute -> ~3-4 h for ~2,000 actions.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, csv, json, os, re, sys, time
from pathlib import Path

import requests

API = "https://api.github.com"
CACHE = Path(paths.CS_CACHE)
MIN_INTERVAL = 6.5            # seconds between search calls (10/min limit)
MAX_SIZE = 400_000            # bytes; code search ignores files > 384 KB
PER_PAGE = 100
_last_call = [0.0]


# ----------------------------------------------------------------------------- HTTP
def session():
    tok = os.environ.get("GITHUB_TOKEN")
    if not tok:
        sys.exit("Set GITHUB_TOKEN first:  export GITHUB_TOKEN=ghp_...")
    s = requests.Session()
    s.headers.update({
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github.text-match+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "msr-security-actions-study",
    })
    return s


def search_call(s, q, page):
    """One code-search request with rate limiting + retries. Returns json or None."""
    for attempt in range(6):
        wait = MIN_INTERVAL - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        try:
            r = s.get(f"{API}/search/code",
                      params={"q": q, "per_page": PER_PAGE, "page": page}, timeout=60)
        except requests.RequestException as e:
            print(f"    network error ({e}); retrying"); time.sleep(10 * (attempt + 1)); continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (403, 429):
            ra = r.headers.get("retry-after")
            if ra:
                sleep = int(ra) + 1
            elif r.headers.get("x-ratelimit-remaining") == "0":
                sleep = max(int(r.headers.get("x-ratelimit-reset", time.time() + 60)) - time.time(), 0) + 2
            else:
                sleep = 60 * (attempt + 1)      # secondary rate limit
            print(f"    rate limited, sleeping {int(sleep)}s"); time.sleep(sleep); continue
        if r.status_code == 422:
            print(f"    422 for query {q!r} page {page}: {r.text[:150]}"); return None
        if r.status_code >= 500:
            time.sleep(15 * (attempt + 1)); continue
        print(f"    HTTP {r.status_code}: {r.text[:200]}"); return None
    return None


# ---------------------------------------------------------------------- searching
def uses_regex(action_repo):
    o, n = action_repo.split("/", 1)
    return re.compile(
        r"uses:\s*['\"]?" + re.escape(o) + "/" + re.escape(n) + r"(?:/[^@\s'\"]*)?@([^\s'\"#]+)",
        re.I)


def collect_range(s, base_q, lo, hi, out, budget, depth=0):
    """Fetch all results for base_q restricted to size lo..hi; split the range if >1000."""
    q = f"{base_q} size:{lo}..{hi}"
    first = search_call(s, q, 1)
    if first is None:
        return False
    total = first.get("total_count", 0)
    if total > 1000 and hi - lo > 50 and depth < 14:
        mid = (lo + hi) // 2
        ok1 = collect_range(s, base_q, lo, mid, out, budget, depth + 1)
        if len(out) >= budget:
            return ok1
        ok2 = collect_range(s, base_q, mid + 1, hi, out, budget, depth + 1)
        return ok1 and ok2
    capped = total > 1000
    items = list(first.get("items", []))
    pages = min((min(total, 1000) + PER_PAGE - 1) // PER_PAGE, 10)
    for p in range(2, pages + 1):
        if len(out) + len(items) >= budget:
            break
        res = search_call(s, q, p)
        if not res:
            break
        items += res.get("items", [])
    out.extend(items)
    return not capped


def search_action(s, action_repo, max_files):
    o, n = action_repo.split("/", 1)
    cf = CACHE / f"{o}__{n}.json"
    if cf.exists():
        d = json.loads(cf.read_text())
        if d.get("done"):
            return d
    base_q = f'"{action_repo}" path:.github/workflows'
    first = search_call(s, base_q, 1)
    if first is None:
        return None
    reported = first.get("total_count", 0)
    items, complete = [], True
    if reported == 0:
        pass
    elif reported <= 1000:
        items = list(first.get("items", []))
        pages = min((reported + PER_PAGE - 1) // PER_PAGE, 10)
        for p in range(2, pages + 1):
            res = search_call(s, base_q, p)
            if not res:
                complete = False; break
            items += res.get("items", [])
    else:
        complete = collect_range(s, base_q, 0, MAX_SIZE, items, max_files)

    rx = uses_regex(action_repo)
    rows, seen = [], set()
    for it in items:
        repo = it.get("repository", {}) or {}
        full = repo.get("full_name", "")
        path = it.get("path", "")
        key = (full.lower(), path)
        if not full or key in seen:
            continue
        seen.add(key)
        frags = " ".join(m.get("fragment", "") for m in it.get("text_matches", []) or [])
        m = rx.search(frags)
        rows.append({
            "dep_repo": full,
            "path": path,
            "in_workflow_dir": bool(re.match(r"^\.github/workflows/[^/]+\.ya?ml$", path, re.I)),
            "verified_uses": bool(m),
            "ref": m.group(1) if m else "",
            "is_fork": bool(repo.get("fork")),
            "html_url": it.get("html_url", ""),
        })
    d = {"action_repo": action_repo, "reported_total": reported,
         "files_collected": len(rows), "complete": complete and len(rows) < max_files,
         "rows": rows, "done": True}
    CACHE.mkdir(exist_ok=True)
    cf.write_text(json.dumps(d))
    return d


def load_targets(args):
    targets = {}                         # action_repo -> dict(slug, partner_total)
    if args.repos:
        for r in args.repos:
            targets[r.strip()] = {"slug": "", "partner_dep_total": ""}
    if args.actions:
        modes = set(args.only.split(",")) if args.only else {"all"}
        with open(args.actions, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                repo = (row.get("repo") or "").strip()
                if not repo or "/" not in repo:
                    continue
                try:
                    tot = int(float(row.get("dep_total") or 0))
                    got = int(float(row.get("dep_collected") or 0))
                except ValueError:
                    tot, got = 0, 0
                status = (row.get("dep_status") or "").strip().lower()
                is_capped = status == "capped" if status else (tot > 0 and got < 0.5 * tot)
                pick = ("all" in modes or ("zero" in modes and tot == 0)
                        or ("capped" in modes and is_capped))
                if pick:
                    targets.setdefault(repo, {"slug": row.get("slug", ""), "partner_dep_total": tot})
    if args.extras and Path(args.extras).exists():
        for repo, meta in json.loads(Path(args.extras).read_text()).items():
            targets.setdefault(repo, {"slug": meta.get("slug", ""), "partner_dep_total": ""})
    return targets


def cmd_search(args):
    s = session()
    targets = load_targets(args)
    if not targets:
        sys.exit("No actions selected (check --actions/--only/--repos).")
    print(f"{len(targets)} actions to search")
    det = open(paths.CS_DEPENDENTS, "w", newline="", encoding="utf-8")
    dw = csv.DictWriter(det, fieldnames=["action_slug", "action_repo", "dep_repo", "path",
                                         "in_workflow_dir", "verified_uses", "ref", "is_fork", "html_url"])
    dw.writeheader()
    summ = []
    t0 = time.time()
    for i, (repo, meta) in enumerate(sorted(targets.items()), 1):
        d = search_action(s, repo, args.max_per_action)
        if d is None:
            print(f"[{i}/{len(targets)}] {repo}: FAILED"); continue
        good = set()
        for r in d["rows"]:
            if r["dep_repo"].lower() == repo.lower():
                continue                               # the action's own repo
            dw.writerow({"action_slug": meta["slug"], "action_repo": repo, **r})
            if r["in_workflow_dir"] and r["verified_uses"] and not r["is_fork"]:
                good.add(r["dep_repo"].lower())
        summ.append({"action_slug": meta["slug"], "action_repo": repo,
                     "partner_dep_total": meta["partner_dep_total"],
                     "cs_reported_total": d["reported_total"],
                     "cs_files_collected": d["files_collected"],
                     "cs_unique_repos_clean": len(good),
                     "cs_complete": d["complete"]})
        if i % 25 == 0 or d["reported_total"]:
            el = time.time() - t0
            print(f"[{i}/{len(targets)}] {repo}: reported={d['reported_total']} "
                  f"clean_repos={len(good)}  ({el/60:.0f} min elapsed)")
    det.close()
    with open(paths.CS_SUMMARY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)
    n_found = sum(1 for x in summ if x["cs_unique_repos_clean"] > 0)
    print(f"\nDone. {n_found}/{len(summ)} actions have >=1 clean dependent via code search.")
    print("Wrote cs_dependents.csv and cs_summary.csv")


# ---------------------------------------------------------------------- enriching
GQL_FIELDS = """stargazerCount forkCount isFork isArchived createdAt pushedAt
  primaryLanguage { name }
  defaultBranchRef { target { ... on Commit { history { totalCount } } } }"""


def cmd_enrich(args):
    s = session()
    s.headers["Accept"] = "application/json"
    rows = list(csv.DictReader(open(paths.CS_DEPENDENTS, encoding="utf-8")))
    # keep only real workflow usages
    rows = [r for r in rows if r["in_workflow_dir"] == "True" and r["verified_uses"] == "True"]
    pairs = {}
    for r in rows:
        pairs.setdefault((r["action_repo"], r["dep_repo"]), r)
    repos = sorted({dep for _, dep in pairs})
    meta_f = Path(paths.CS_REPO_META)
    meta = {}
    if meta_f.exists():
        for line in meta_f.open():
            d = json.loads(line); meta[d["repo"].lower()] = d
    todo = [r for r in repos if r.lower() not in meta]
    print(f"{len(repos)} unique repos, {len(todo)} to fetch")
    with meta_f.open("a") as out:
        for b in range(0, len(todo), 40):
            batch = todo[b:b + 40]
            parts = []
            for j, full in enumerate(batch):
                o, n = full.split("/", 1)
                parts.append(f'r{j}: repository(owner: {json.dumps(o)}, name: {json.dumps(n)}) {{ {GQL_FIELDS} }}')
            q = "query { " + "\n".join(parts) + " rateLimit { remaining resetAt } }"
            for attempt in range(5):
                r = s.post(f"{API}/graphql", json={"query": q}, timeout=90)
                if r.status_code == 200:
                    break
                time.sleep(20 * (attempt + 1))
            data = (r.json().get("data") or {}) if r.status_code == 200 else {}
            for j, full in enumerate(batch):
                node = data.get(f"r{j}")
                d = {"repo": full, "found": node is not None}
                if node:
                    hist = (((node.get("defaultBranchRef") or {}).get("target") or {}).get("history") or {})
                    d.update(stars=node["stargazerCount"], forks=node["forkCount"],
                             is_fork=node["isFork"], is_archived=node["isArchived"],
                             created_at=node["createdAt"], pushed_at=node["pushedAt"],
                             commits=hist.get("totalCount"),
                             language=(node.get("primaryLanguage") or {}).get("name"))
                out.write(json.dumps(d) + "\n"); meta[full.lower()] = d
            rl = data.get("rateLimit") or {}
            print(f"  {min(b + 40, len(todo))}/{len(todo)}  graphql remaining={rl.get('remaining')}")
    cols = ["action_slug", "action_repo", "dep_repo", "found", "is_fork", "is_archived", "stars",
            "forks", "created_at", "pushed_at", "commits", "language", "ref", "path"]
    with open(paths.CS_DEPENDENTS_ENRICHED, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for (act, dep), r in pairs.items():
            m = meta.get(dep.lower(), {})
            w.writerow({"action_slug": r["action_slug"], "action_repo": act, "dep_repo": dep,
                        "found": m.get("found"), "is_fork": m.get("is_fork"),
                        "is_archived": m.get("is_archived"), "stars": m.get("stars"),
                        "forks": m.get("forks"), "created_at": m.get("created_at"),
                        "pushed_at": m.get("pushed_at"), "commits": m.get("commits"),
                        "language": m.get("language"), "ref": r["ref"], "path": r["path"]})
    print("Wrote cs_dependents_enriched.csv")


# ------------------------------------------------------------------------ merging
def cmd_merge(args):
    import pandas as pd
    page = pd.read_csv(args.dependents)
    page["source"] = "dependents_page"
    cs = pd.read_csv(paths.CS_DEPENDENTS_ENRICHED)
    cs["source"] = "code_search"
    page["_k"] = page["action_repo"].str.lower() + "|" + page["dep_repo"].str.lower()
    cs["_k"] = cs["action_repo"].str.lower() + "|" + cs["dep_repo"].str.lower()
    both = set(page["_k"]) & set(cs["_k"])
    page.loc[page["_k"].isin(both), "source"] = "both"
    cs = cs[~cs["_k"].isin(both)]
    merged = pd.concat([page, cs], ignore_index=True, sort=False).drop(columns="_k")
    merged.to_csv(paths.DEPENDENTS_MERGED, index=False)
    print(merged["source"].value_counts().to_string())
    print(f"Wrote dependents_merged.csv ({len(merged):,} rows, "
          f"{merged['action_repo'].nunique():,} actions, {merged['dep_repo'].nunique():,} repos)")


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("search")
    a.add_argument("--actions", help="partner's actions1.csv (slug, repo, dep_total, dep_collected)")
    a.add_argument("--only", default="zero,capped", help="zero, capped, all (comma-separated)")
    a.add_argument("--repos", nargs="*", help="search specific owner/repo actions")
    a.add_argument("--extras", help="extra_actions.json (adds CodeQL etc.)")
    a.add_argument("--max-per-action", type=int, default=5000)
    sub.add_parser("enrich")
    m = sub.add_parser("merge")
    m.add_argument("--dependents", required=True, help="partner's dependents1.csv")
    args = ap.parse_args()
    for k in ("actions", "extras", "dependents"):        # bare names are looked up in data/
        if getattr(args, k, None):
            setattr(args, k, paths.find(getattr(args, k)))
    {"search": cmd_search, "enrich": cmd_enrich, "merge": cmd_merge}[args.cmd](args)
