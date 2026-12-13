#!/usr/bin/env python3
"""
09_build_dependents_dataset.py
Turn dependents_merged.csv into a clean, leakage-safe training set:
  clean  -> filter repos, attach categories, drop non-security actions,
            remove repos already in Cardoen, de-duplicate
  adopt  -> for every (repo, action) find the commit that FIRST added
            `uses: owner/repo@...` to a workflow, and the parent commit
            (the "before adoption" snapshot used for features)

  export GITHUB_TOKEN=ghp_...
  python 09_build_dependents_dataset.py clean
  caffeinate -i python 09_build_dependents_dataset.py adopt        # resumable, a few hours
  python 09_build_dependents_dataset.py adopt --limit 50           # quick test first

Inputs (same folder): dependents_merged.csv, actions_dataset.csv,
                      extra_actions.json, repos.csv (Cardoen)
Outputs:
  deps_clean.csv          one row per (repository, action) with categories
  deps_adopt_cache.jsonl  raw per-(repo, workflow file) history results (resume point)
  deps_usage_events.csv   repository, action_repo, slug, categories, adopt_commit,
                          adopt_date, path, status
  deps_repos.csv          same columns as Cardoen repos.csv, cutoff_commit = parent of
                          the repo's FIRST security adoption -> feed to 05_fetch_repo_features
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, csv, json, os, re, sys, time
from collections import defaultdict
from pathlib import Path

import pandas as pd

EXCLUDE = {"other", "credential_auth", "general_security", "unknown", ""}
NORMALISE = {                       # extras / older names -> catalogue names
    "provenance": "provenance_signing", "signing": "provenance_signing",
    "sbom": "sbom_license", "license": "sbom_license",
    "container": "container_scanning", "iac": "iac_scanning",
    "secrets": "secret_scanning", "secret": "secret_scanning",
    "dependencies": "dependency_scanning", "sca": "dependency_scanning",
    "updates": "dependency_updates", "hardening": "workflow_hardening",
}
MANUAL = {                          # actions found by code search but not in the catalogue
    "microsoft/devskim-action": "sast",
    "microsoft/msvc-code-analysis-action": "sast",
    "microsoft/psscriptanalyzer-action": "sast",
    "fike/horusec-action": "sast",
    "microsoft/ps-rule": "iac_scanning",
    "azure/artifact-signing-action": "provenance_signing",
}
API = "https://api.github.com/graphql"


# ============================================================== helpers
def to_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return s in ("1", "true", "t", "yes")


def norm_cats(raw):
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    if isinstance(raw, (list, tuple)):
        parts = raw
    else:
        parts = re.split(r"[;|,]", str(raw).strip("[]"))
    out = []
    for p in parts:
        c = p.strip().strip("'\" ").lower()
        c = NORMALISE.get(c, c)
        if c and c not in out:
            out.append(c)
    return out


def load_category_map():
    m, slug = {}, {}
    cat = pd.read_csv(paths.ACTIONS_DATASET_CSV)
    for _, r in cat.dropna(subset=["repo"]).iterrows():
        k = str(r["repo"]).lower()
        m.setdefault(k, norm_cats(r.get("categories")))
        slug.setdefault(k, r.get("slug", ""))
    if Path(paths.EXTRA_ACTIONS).exists():
        for repo, meta in json.loads(Path(paths.EXTRA_ACTIONS).read_text()).items():
            k = repo.lower()
            if not m.get(k):
                m[k] = norm_cats(meta.get("categories"))
                slug[k] = meta.get("slug", "")
    for k, c in MANUAL.items():
        m.setdefault(k, [c]); slug.setdefault(k, "")
    return m, slug


def uses_regex(action_repo):
    o, n = action_repo.split("/", 1)
    return re.compile(r"uses:\s*['\"]?" + re.escape(o) + "/" + re.escape(n)
                      + r"(?:/[^@\s'\"]*)?@", re.I)


# ============================================================== clean
def cmd_clean(args):
    d = pd.read_csv(paths.DEPENDENTS_MERGED, low_memory=False)
    n0 = len(d)
    for c in ("found", "is_fork", "is_archived"):
        d[c] = d[c].map(to_bool)
    d["stars"] = pd.to_numeric(d["stars"], errors="coerce")
    pushed = pd.to_datetime(d["pushed_at"], errors="coerce", utc=True)
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=args.active_days)
    d = d[d.found & ~d.is_fork & ~d.is_archived & (d.stars >= args.min_stars) & (pushed >= cutoff)]
    print(f"quality filters: {n0:,} -> {len(d):,} rows")

    cmap, smap = load_category_map()
    d["k_action"] = d["action_repo"].str.lower()
    d["categories"] = d["k_action"].map(lambda k: [c for c in cmap.get(k, []) if c not in EXCLUDE])
    unmapped = d[d["k_action"].map(lambda k: k not in cmap)]["action_repo"].unique()
    if len(unmapped):
        print(f"  {len(unmapped)} actions not in catalogue (dropped), e.g. {list(unmapped[:5])}")
    d = d[d["categories"].map(len) > 0]
    print(f"security categories only: {len(d):,} rows")

    card = set(pd.read_csv(paths.REPOS)["repository"].str.lower())
    d["k_repo"] = d["dep_repo"].str.lower()
    before = d["k_repo"].nunique()
    d = d[~d["k_repo"].isin(card)]
    print(f"removed repos already in Cardoen: {before:,} -> {d['k_repo'].nunique():,} repos")

    # de-duplicate (repo, action); keep a workflow path if any source has one
    d["path"] = d.get("path", pd.Series(index=d.index, dtype=object))
    d = d.sort_values("path", na_position="last")
    agg = d.groupby(["k_repo", "k_action"], as_index=False).agg(
        repository=("dep_repo", "first"), action_repo=("action_repo", "first"),
        categories=("categories", "first"),
        sources=("source", lambda s: ";".join(sorted(set(map(str, s))))),
        path=("path", "first"), stars=("stars", "max"),
        created_at=("created_at", "first"), language=("language", "first"))
    agg["slug"] = agg["k_action"].map(smap)
    agg["categories"] = agg["categories"].map(";".join)
    agg = agg.drop(columns=["k_repo", "k_action"])
    agg.to_csv(paths.DEPS_CLEAN, index=False)

    ex = agg.assign(c=agg.categories.str.split(";")).explode("c")
    print("\nrepos per category:")
    print(ex.groupby("c")["repository"].nunique().sort_values(ascending=False).to_string())
    print(f"\nWrote deps_clean.csv: {len(agg):,} (repo, action) pairs, "
          f"{agg.repository.nunique():,} repos, {agg.action_repo.nunique():,} actions, "
          f"{agg.path.notna().sum():,} with a known workflow path")


# ============================================================== GitHub GraphQL
class GQL:
    def __init__(self):
        tok = os.environ.get("GITHUB_TOKEN")
        if not tok:
            sys.exit("Set GITHUB_TOKEN first:  export GITHUB_TOKEN=ghp_...")
        import requests
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {tok}",
                               "User-Agent": "msr-security-actions-study"})
        self.remaining = None

    def run(self, query):
        for attempt in range(6):
            try:
                r = self.s.post(API, json={"query": query}, timeout=120)
            except Exception as e:
                print(f"    network error ({e}); retrying"); time.sleep(15 * (attempt + 1)); continue
            if r.status_code == 200:
                j = r.json()
                rl = (j.get("data") or {}).get("rateLimit") or {}
                self.remaining = rl.get("remaining", self.remaining)
                if self.remaining is not None and self.remaining < 100:
                    reset = pd.Timestamp(rl["resetAt"]).timestamp()
                    wait = max(reset - time.time(), 0) + 5
                    print(f"    rate limit low, sleeping {int(wait)}s"); time.sleep(wait)
                return j
            if r.status_code in (403, 429):
                wait = int(r.headers.get("retry-after", 60 * (attempt + 1)))
                print(f"    rate limited, sleeping {wait}s"); time.sleep(wait); continue
            if r.status_code in (502, 503, 504):
                return {"_timeout": True}          # caller shrinks the batch
            print(f"    HTTP {r.status_code}: {r.text[:200]}"); time.sleep(10)
        return None


def q_repo(full):
    o, n = full.split("/", 1)
    return f"repository(owner: {json.dumps(o)}, name: {json.dumps(n)})"


def find_paths(g, repos_actions, batch=8):
    """For repos with no known path: read HEAD workflows, return {repo: {action: [paths]}}."""
    out = {}
    items = list(repos_actions.items())
    i = 0
    while i < len(items):
        chunk = items[i:i + batch]
        parts = [f'r{j}: {q_repo(repo)} {{ object(expression: "HEAD:.github/workflows") '
                 f'{{ ... on Tree {{ entries {{ name object {{ ... on Blob {{ text }} }} }} }} }} }}'
                 for j, (repo, _) in enumerate(chunk)]
        j = g.run("query { " + " ".join(parts) + " rateLimit { remaining resetAt } }")
        if j and j.get("_timeout") and batch > 1:
            batch = max(1, batch // 2); continue
        data = (j or {}).get("data") or {}
        for k, (repo, actions) in enumerate(chunk):
            tree = ((data.get(f"r{k}") or {}).get("object") or {}).get("entries") or []
            res = {}
            for a in actions:
                rx = uses_regex(a)
                res[a] = [f".github/workflows/{e['name']}" for e in tree
                          if re.search(r"\.ya?ml$", e["name"], re.I)
                          and rx.search(((e.get("object") or {}).get("text")) or "")]
            out[repo] = res
        i += len(chunk)
    return out


def history_query(jobs, first):
    parts = []
    for j, (repo, path, cursor) in enumerate(jobs):
        after = f", after: {json.dumps(cursor)}" if cursor else ""
        parts.append(
            f'h{j}: {q_repo(repo)} {{ defaultBranchRef {{ target {{ ... on Commit {{ '
            f'history(first: {first}, path: {json.dumps(path)}{after}) {{ '
            f'pageInfo {{ hasNextPage endCursor }} '
            f'nodes {{ oid committedDate parents(first: 1) {{ nodes {{ oid }} }} '
            f'file(path: {json.dumps(path)}) {{ object {{ ... on Blob {{ text }} }} }} }} }} }} }} }} }}')
    return "query { " + " ".join(parts) + " rateLimit { remaining resetAt } }"


def scan_histories(g, jobs, max_pages, cache_f, done):
    """jobs: list of (repo, path, [actions]). Appends one cache line per (repo, path)."""
    batch, first = 4, 50
    queue = [j for j in jobs if f"{j[0]}|{j[1]}" not in done]
    print(f"{len(queue):,} workflow files to scan ({len(jobs) - len(queue):,} cached)")
    t0, n = time.time(), 0
    with open(cache_f, "a") as out:
        while queue:
            chunk = queue[:batch]
            state = {k: {"commits": [], "cursor": None, "pages": 0, "more": True, "err": None}
                     for k in range(len(chunk))}
            active = list(range(len(chunk)))
            shrink = False
            while active:
                jobs_now = [(chunk[k][0], chunk[k][1], state[k]["cursor"]) for k in active]
                j = g.run(history_query(jobs_now, first))
                if j and j.get("_timeout"):
                    if batch > 1 or first > 10:
                        shrink = True; break
                    for k in active:
                        state[k]["err"] = "timeout"
                    break
                data = (j or {}).get("data") or {}
                nxt = []
                for idx, k in enumerate(active):
                    node = data.get(f"h{idx}")
                    hist = (((node or {}).get("defaultBranchRef") or {}).get("target") or {}).get("history")
                    if hist is None:
                        state[k]["err"] = "not_found"; continue
                    rxs = {a: uses_regex(a) for a in chunk[k][2]}
                    for c in hist["nodes"]:
                        text = (((c.get("file") or {}).get("object")) or {}).get("text") or ""
                        par = (c.get("parents") or {}).get("nodes") or []
                        state[k]["commits"].append({
                            "oid": c["oid"], "date": c["committedDate"],
                            "parent": par[0]["oid"] if par else None,
                            "has": [a for a, rx in rxs.items() if rx.search(text)]})
                    state[k]["pages"] += 1
                    state[k]["cursor"] = hist["pageInfo"]["endCursor"]
                    state[k]["more"] = hist["pageInfo"]["hasNextPage"]
                    if state[k]["more"] and state[k]["pages"] < max_pages:
                        nxt.append(k)
                active = nxt
            if shrink:
                if batch > 1:
                    batch = max(1, batch // 2)
                else:
                    first = max(10, first // 2)
                print(f"    timeout -> batch={batch}, page size={first}")
                continue
            for k, (repo, path, actions) in enumerate(chunk):
                st = state[k]
                out.write(json.dumps({"repo": repo, "path": path, "actions": actions,
                                      "commits": st["commits"], "truncated": st["more"],
                                      "err": st["err"]}) + "\n")
                done.add(f"{repo}|{path}")
            out.flush()
            queue = queue[len(chunk):]
            n += len(chunk)
            if batch < 4 and n % 40 == 0:
                batch, first = min(4, batch * 2), 50     # try bigger batches again
            if n % 200 < len(chunk):
                el = (time.time() - t0) / 60
                print(f"  {n:,} files scanned, {len(queue):,} left, {el:.0f} min, "
                      f"graphql remaining={g.remaining}")


# ============================================================== adopt
def cmd_adopt(args):
    d = pd.read_csv(paths.DEPS_CLEAN)
    if args.limit:
        keep = d["repository"].drop_duplicates().head(args.limit)
        d = d[d["repository"].isin(keep)]
    g = GQL()

    # 1) workflow paths: from code search, else read HEAD workflows
    need = defaultdict(list)
    for _, r in d[d["path"].isna()].iterrows():
        need[r["repository"]].append(r["action_repo"])
    known = defaultdict(lambda: defaultdict(set))       # repo -> path -> {actions}
    for _, r in d[d["path"].notna()].iterrows():
        known[r["repository"]][r["path"]].add(r["action_repo"])
    paths_f = Path(paths.DEPS_PATHS_CACHE)
    found = json.loads(paths_f.read_text()) if paths_f.exists() else {}
    todo = {k: v for k, v in need.items() if k not in found}
    if todo:
        print(f"finding workflow files for {len(todo):,} repos without a known path")
        items = list(todo.items())
        for b in range(0, len(items), 200):
            found.update(find_paths(g, dict(items[b:b + 200])))
            paths_f.write_text(json.dumps(found))
            print(f"  {min(b + 200, len(items)):,}/{len(items):,}")
    no_path = set()
    for repo, acts in need.items():
        for a in acts:
            ps = (found.get(repo) or {}).get(a) or []
            if not ps:
                no_path.add((repo, a))
            for p in ps:
                known[repo][p].add(a)
    # also check every other workflow file we know of in the repo for each action
    jobs = []
    for repo, pm in known.items():
        acts = sorted(set().union(*pm.values()))
        for p in pm:
            jobs.append((repo, p, acts))

    # 2) scan each workflow file's history
    cache_f = Path(paths.DEPS_ADOPT_CACHE)
    done = set()
    if cache_f.exists():
        for line in cache_f.open():
            x = json.loads(line); done.add(f"{x['repo']}|{x['path']}")
    scan_histories(g, jobs, args.max_pages, cache_f, done)

    # 3) earliest commit containing each action -> adoption event
    first = {}                                             # (repo, action) -> dict
    for line in cache_f.open():
        x = json.loads(line)
        for c in x["commits"]:
            for a in c["has"]:
                key = (x["repo"].lower(), a.lower())
                if key not in first or c["date"] < first[key]["adopt_date"]:
                    oldest = min(cc["date"] for cc in x["commits"])
                    first[key] = {"adopt_commit": c["oid"], "adopt_date": c["date"],
                                  "cutoff_commit": c["parent"], "path": x["path"],
                                  "status": "truncated" if (x["truncated"] and c["date"] == oldest)
                                  else ("no_parent" if not c["parent"] else "ok")}
    rows = []
    for _, r in d.iterrows():
        key = (r["repository"].lower(), r["action_repo"].lower())
        ev = first.get(key)
        status = ev["status"] if ev else ("no_workflow_file" if (r["repository"], r["action_repo"]) in no_path
                                          else "not_in_history")
        rows.append({"repository": r["repository"], "action_repo": r["action_repo"],
                     "slug": r.get("slug", ""), "categories": r["categories"],
                     "adopt_commit": (ev or {}).get("adopt_commit"),
                     "adopt_date": (ev or {}).get("adopt_date"),
                     "cutoff_commit": (ev or {}).get("cutoff_commit"),
                     "path": (ev or {}).get("path") or r.get("path"), "status": status,
                     "sources": r.get("sources", "")})
    ev = pd.DataFrame(rows)
    ev.to_csv(paths.DEPS_USAGE_EVENTS, index=False)
    print("\nadoption lookup status:")
    print(ev["status"].value_counts().to_string())

    # 4) one row per repo, Cardoen repos.csv schema; cutoff = before FIRST security adoption
    # The repo's FIRST adoption decides the cutoff, whatever its status. If that first
    # adoption has no parent (action present from the repo's first commit) or may be
    # earlier than we saw (truncated), there is no clean pre-adoption snapshot -> drop repo.
    dated = ev[ev["adopt_date"].notna()].copy()
    dated["adopt_ts"] = pd.to_datetime(dated["adopt_date"], utc=True)
    firsts = dated.sort_values("adopt_ts").groupby("repository", as_index=False).first()
    dropped = firsts[firsts["status"] != "ok"]
    if len(dropped):
        print(f"\ndropping {len(dropped):,} repos whose first adoption has no usable parent:")
        print(dropped["status"].value_counts().to_string())
    firsts = firsts[firsts["status"] == "ok"]
    counts = dated.groupby("repository")["action_repo"].nunique()
    # Same convention as Cardoen repos.csv: cutoff_commit = the adoption commit itself;
    # 5_fetch_repo_features takes features from its PARENT.
    firsts["cutoff_commit"] = firsts["adopt_commit"]
    out = pd.DataFrame({
        "repository": firsts["repository"],
        "n_workflow_versions": "", "n_workflow_files": "",
        "first_workflow_date": "", "last_workflow_date": "",
        "first_security_date": firsts["adopt_ts"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00"),
        "cutoff_commit": firsts["cutoff_commit"],
        "n_security_actions": firsts["repository"].map(counts),
        "cutoff_type": "first_adoption_parent"})
    out.to_csv(paths.DEPS_REPOS, index=False)
    print(f"\nWrote deps_usage_events.csv ({len(ev):,} rows) and deps_repos.csv "
          f"({len(out):,} repos with a clean pre-adoption cutoff)")


# ============================================================== main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clean")
    c.add_argument("--min-stars", type=int, default=10)
    c.add_argument("--active-days", type=int, default=365, help="pushed within this many days")
    a = sub.add_parser("adopt")
    a.add_argument("--limit", type=int, default=0, help="only the first N repos (testing)")
    a.add_argument("--max-pages", type=int, default=6, help="history pages of 50 commits per file")
    args = ap.parse_args()
    {"clean": cmd_clean, "adopt": cmd_adopt}[args.cmd](args)