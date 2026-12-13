"""
pick_negative_cutoffs.py: give repos that NEVER adopted a security action a historical snapshot too.

Why: adopters are profiled just before their first adoption (often years ago). If
non-adopters are profiled at today's HEAD, the model can tell the groups apart by
WHEN the snapshot was taken instead of by what the repo is like. That inflates the
results and breaks the time-based split.

Fix: for every non-adopter, draw a target date from the adopters' adoption dates
(restricted to the period the repo had workflows) and use the last workflow commit
on or before that date as its cutoff. fetch_repo_features.py then profiles the parent of that commit,
exactly like for adopters.

Input:  repos.csv, workflows.csv.gz
Output: repos.csv  (updated in place; backup kept as repos.backup.csv)
        new column cutoff_type = adoption | matched_date | random_commit

Run:    python pick_negative_cutoffs.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import gzip, shutil
import numpy as np
import pandas as pd

GZ_MAGIC = b"\x1f\x8b"

def open_gz(path):
    with open(path, "rb") as f:
        if f.read(2) != GZ_MAGIC:
            return open(path, "rb")
    f = gzip.open(path, "rb")
    if f.peek(2)[:2] == GZ_MAGIC:
        f = gzip.GzipFile(fileobj=f)
    return f

def parse_dates(s):
    raw = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]")
    num = pd.to_numeric(raw, errors="coerce")
    is_num = num.notna()
    if is_num.any():
        unit = "ms" if num[is_num].median() > 1e11 else "s"
        out[is_num] = pd.to_datetime(num[is_num], unit=unit, utc=True)
    for kw in ({"format": "ISO8601"}, {"format": "mixed"}, {}):
        todo = ~is_num & out.isna() & raw.ne("") & raw.ne("nan")
        if not todo.any():
            break
        try:
            out[todo] = pd.to_datetime(raw[todo], utc=True, errors="coerce", **kw)
        except (TypeError, ValueError):
            pass
    return out

repos = pd.read_csv(paths.REPOS, dtype={"cutoff_commit": str})
shutil.copy(paths.REPOS, paths.REPOS_BACKUP)
is_pos = repos["n_security_actions"] > 0
targets = np.sort(parse_dates(repos.loc[is_pos, "first_security_date"]).dropna().to_numpy())
neg_repos = set(repos.loc[~is_pos, "repository"])
print(f"{is_pos.sum():,} adopters (adoption dates {pd.Timestamp(targets[0]).date()} .. "
      f"{pd.Timestamp(targets[-1]).date()}), {len(neg_repos):,} non-adopters")

print("Reading workflows.csv ...")
wf = pd.read_csv(open_gz(paths.WORKFLOWS_CSV), usecols=["repository", "commit_hash", "committed_date"], dtype=str)
wf = wf[wf["repository"].isin(neg_repos)].copy()
wf["committed_date"] = parse_dates(wf["committed_date"])
wf = wf.dropna(subset=["committed_date"]).sort_values(["repository", "committed_date"])

rng = np.random.default_rng(42)
picked, kind = {}, {}
for repo, g in wf.groupby("repository", sort=False):
    dates = g["committed_date"].to_numpy()
    lo, hi = dates[0], dates[-1]
    i0, i1 = np.searchsorted(targets, lo, "left"), np.searchsorted(targets, hi, "right")
    if i1 > i0:                                   # an adopter date falls in this repo's workflow period
        t = targets[rng.integers(i0, i1)]
        idx = max(np.searchsorted(dates, t, "right") - 1, 0)
        kind[repo] = "matched_date"
    else:                                         # no overlap: pick a random workflow commit
        idx = int(rng.integers(0, len(dates)))
        kind[repo] = "random_commit"
    picked[repo] = g["commit_hash"].iloc[idx]

repos["cutoff_type"] = np.where(is_pos, "adoption", "")
neg = ~is_pos & repos["repository"].isin(picked)
repos.loc[neg, "cutoff_commit"] = repos.loc[neg, "repository"].map(picked)
repos.loc[neg, "cutoff_type"] = repos.loc[neg, "repository"].map(kind)
repos.to_csv(paths.REPOS, index=False)

print(repos["cutoff_type"].replace("", "none").value_counts().to_string())
print("Updated repos.csv (backup: repos.backup.csv)")
