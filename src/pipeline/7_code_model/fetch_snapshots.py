"""
fetch_snapshots.py: fetch every repo's code AS IT WAS just before its cutoff, and list its files.

Why: the new model reads code, not 58 metadata numbers. The code must come from the same moment
the label refers to, otherwise the model learns WHEN a snapshot was taken (old vs new code) instead
of WHAT the repo needs. So:
  adopters     (repos.csv, cutoff_type = adoption)          -> parent of the first-adoption commit
  non-adopters (repos.csv, matched_date / random_commit)    -> parent of the cutoff from pick_negative_cutoffs.py
  dependents   (deps_repos.csv, first_adoption_parent)      -> parent of the first-adoption commit
Never the current HEAD.

For each repo it shallow-fetches the cutoff commit + its parent (no token, no API calls; files over
1 MB are skipped), labels every file (workflow, manifest, lockfile, container, iac, source, test,
docs, ...), and records why a fetch failed (attrition: deleted/private, disabled, commit gone).
Checkouts are deleted unless you pass --keep.

Input : repos.csv, deps_repos.csv
Output: snapshots.csv        one row per (repository, cutoff_commit): status + file counts + timing
        snapshot_files.jsonl one line per fetched repo: the full file list
        data/snapshots/OWNER__REPO__SHA12/   only with --keep

Resumable: rerun the same command; finished repos (ok or a permanent failure) are skipped,
temporary failures (timeout, network, rate limit) are tried again.

Run:  python src/pipeline/7_code_model/fetch_snapshots.py --per-group 5 --workers 4      # quick test
      python src/pipeline/7_code_model/fetch_snapshots.py --per-group 1500 --workers 8   # stratified sample
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, snapshot.py)
import paths  # noqa: E402
import snapshot  # noqa: E402
import argparse
import csv
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

KINDS = ["workflow", "other_ci", "manifest", "lockfile", "container", "iac", "security_config",
         "build", "readme", "docs", "source", "test", "config", "binary", "symlink", "other"]
COLUMNS = (["repository", "cutoff_commit", "groups", "cutoff_type", "status", "detail",
            "snapshot_commit", "snapshot_date", "redirected_to",
            "n_files", "n_large_skipped", "n_vendored", "bytes_total", "lines_source", "lines_test",
            "top_lang", "n_langs"]
           + [f"n_{k}" for k in KINDS] + ["fetch_s", "extract_s", "attempted_at"])


def load_targets(groups):
    """All (repository, cutoff_commit) pairs to fetch, with the group(s) they belong to."""
    frames = []
    if {"adopters", "nonadopters"} & set(groups):
        r = pd.read_csv(paths.REPOS, dtype={"cutoff_commit": str})
        r["group"] = r["cutoff_type"].map(lambda t: "adopters" if t == "adoption" else "nonadopters")
        frames.append(r[r["group"].isin(groups)])
    if "dependents" in groups:
        d = pd.read_csv(paths.DEPS_REPOS, dtype={"cutoff_commit": str})
        d["group"] = "dependents"
        frames.append(d)
    t = pd.concat(frames, ignore_index=True)[["repository", "cutoff_commit", "cutoff_type", "group"]]
    t = t.dropna(subset=["repository", "cutoff_commit"])
    return t


def already_done(retry_all):
    """Keys finished in an earlier run (skipped now)."""
    done = set()
    if Path(paths.SNAPSHOTS_CSV).exists():
        prev = pd.read_csv(paths.SNAPSHOTS_CSV, dtype=str)
        if not retry_all:
            prev = prev[prev["status"].isin(snapshot.FINAL_STATUSES)]
        else:
            prev = prev[prev["status"] == "ok"]
        done |= set(zip(prev["repository"], prev["cutoff_commit"]))
    if Path(paths.SNAPSHOT_FILES).exists():           # in case a run stopped between the two writes
        with open(paths.SNAPSHOT_FILES) as f:
            for line in f:
                try:
                    j = json.loads(line)
                    done.add((j["repository"], j["cutoff_commit"]))
                except (ValueError, KeyError):
                    pass
    return done


def summarise(files):
    kinds = Counter(f["kind"] for f in files)
    langs = Counter()
    for f in files:
        if f["kind"] == "source" and not f["vendored"] and f["lines"]:
            langs[f["lang"]] += f["lines"]
    row = {
        "n_files": len(files),
        "n_large_skipped": sum(f["large"] for f in files),
        "n_vendored": sum(f["vendored"] for f in files),
        "bytes_total": sum(f["size"] or 0 for f in files),
        "lines_source": sum(f["lines"] or 0 for f in files if f["kind"] == "source" and not f["vendored"]),
        "lines_test": sum(f["lines"] or 0 for f in files if f["kind"] == "test" and not f["vendored"]),
        "top_lang": langs.most_common(1)[0][0] if langs else "",
        "n_langs": len(langs),
    }
    row.update({f"n_{k}": kinds.get(k, 0) for k in KINDS})
    return row


def work(item, args):
    repo, sha = item["repository"], item["cutoff_commit"]
    row = {"repository": repo, "cutoff_commit": sha, "groups": item["groups"],
           "cutoff_type": item["cutoff_type"],
           "attempted_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    keep_dir = None
    if args.keep:
        keep_dir = Path(paths.SNAPSHOTS_DIR) / f"{repo.replace('/', '__')}__{sha[:12]}"
        shutil.rmtree(keep_dir, ignore_errors=True)       # leftover from an interrupted run
    try:
        info, files = snapshot.fetch_snapshot(repo, sha, max_blob=args.max_blob, timeout=args.timeout,
                                              keep_dir=keep_dir)
    except snapshot.SnapshotError as e:
        if keep_dir:
            shutil.rmtree(keep_dir, ignore_errors=True)
        row.update(status=e.status, detail=e.detail.replace("\n", " ")[:300])
        return row, None
    except Exception as e:                                # never let one repo stop the run
        if keep_dir:
            shutil.rmtree(keep_dir, ignore_errors=True)
        row.update(status="error", detail=f"{type(e).__name__}: {e}"[:300])
        return row, None
    row.update(status="ok", detail="", **info, **summarise(files))
    record = {"repository": repo, "cutoff_commit": sha, "groups": item["groups"],
              "snapshot_commit": info["snapshot_commit"], "snapshot_date": info["snapshot_date"],
              "files": [{k: f[k] for k in ("path", "kind", "lang", "size", "lines", "binary",
                                            "large", "vendored")} for f in files]}
    return row, record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", default="adopters,nonadopters,dependents",
                    help="comma list of adopters, nonadopters, dependents")
    ap.add_argument("--per-group", type=int, default=None,
                    help="random sample of N repos per group (stratified; same seed = same sample)")
    ap.add_argument("--repos", default=None, help="only these repos (comma list OWNER/REPO), for testing")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=4, help="parallel fetches")
    ap.add_argument("--timeout", type=int, default=600, help="seconds per git fetch")
    ap.add_argument("--max-blob", default="1m", help="skip files larger than this (git size syntax)")
    ap.add_argument("--keep", action="store_true", help="keep the checked-out files in data/snapshots/")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also retry permanent failures (not_found, commit_missing, ...)")
    args = ap.parse_args()

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    t = load_targets(groups)
    if args.repos:
        t = t[t["repository"].isin([r.strip() for r in args.repos.split(",")])]
    if args.per_group:
        t = pd.concat([g.sample(min(len(g), args.per_group), random_state=args.seed)
                       for _, g in t.groupby("group")])
    # one fetch per (repo, cutoff) even if it is in two groups (e.g. adopter AND dependent)
    t = (t.groupby(["repository", "cutoff_commit"], as_index=False)
          .agg(groups=("group", lambda s: "+".join(sorted(set(s)))), cutoff_type=("cutoff_type", "first")))
    print(f"{len(t):,} snapshots selected:", t["groups"].value_counts().to_dict())

    done = already_done(args.retry_failed)
    todo = [r for r in t.to_dict("records") if (r["repository"], r["cutoff_commit"]) not in done]
    print(f"{len(t) - len(todo):,} already done, {len(todo):,} to fetch with {args.workers} workers")
    if not todo:
        return

    new_csv = not Path(paths.SNAPSHOTS_CSV).exists()
    statuses = Counter()
    t0 = time.time()
    with open(paths.SNAPSHOTS_CSV, "a", newline="") as fcsv, open(paths.SNAPSHOT_FILES, "a") as fjson, \
            ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(fcsv, fieldnames=COLUMNS, extrasaction="ignore")
        if new_csv:
            w.writeheader()
        futures = [pool.submit(work, item, args) for item in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row, record = fut.result()
            if record is not None:                         # file list first, then the status row
                fjson.write(json.dumps(record) + "\n")
                fjson.flush()
            w.writerow(row)
            fcsv.flush()
            statuses[row["status"]] += 1
            extra = (f"{row['n_files']} files, {row['lines_source']} src lines, {row['fetch_s']}s"
                     if row["status"] == "ok" else row["detail"][:80])
            print(f"[{i}/{len(todo)}] {row['status']:<14} {row['repository']}  {extra}", flush=True)

    mins = (time.time() - t0) / 60
    print(f"\nDone in {mins:.1f} min:", dict(statuses))
    print(f"Wrote {paths.SNAPSHOTS_CSV}\n      {paths.SNAPSHOT_FILES}")
    if any(s not in snapshot.FINAL_STATUSES for s in statuses):
        print("Some fetches failed temporarily; run the same command again to retry them.")


if __name__ == "__main__":
    main()
