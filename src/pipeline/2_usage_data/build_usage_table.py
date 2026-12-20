"""
build_usage_table.py: turn the Zenodo "GitHub Actions workflow histories" dataset into
a repo x security-action table.

Dataset: Cardoen, Mens & Decan, "A dataset of GitHub Actions workflow histories", MSR 2024.
         https://doi.org/10.5281/zenodo.10259013  (use the latest version)
Download: workflows.csv.gz (~311 MB) and workflows.tar.gz (~1.4 GB)
          Zenodo sometimes double-gzips files; this script handles both cases,
          so you do NOT need to rename anything.

Inputs : workflows.csv.gz, workflows.tar.gz
         listing_details.jsonl   (scrape_listing_details.py: maps action repo -> marketplace slug)
         actions_dataset.jsonl   (build_actions_dataset.py: slug -> categories)  [optional but recommended]
Outputs: usage_events.csv          one row per (repository, security action): first added, still used
         repos.csv                 one row per repository + the "cutoff" commit for leakage-free features
         repo_action_matrix.csv    repository x action (0/1), actions used by >= --min-repos repos
         repo_category_matrix.csv  repository x category (0/1)  <- the labels for the model

Run:     python build_usage_table.py
         (takes a while: it streams through ~4M workflow file versions; progress is printed)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, collections, gzip, json, os, re, sys, tarfile
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--csv", default=paths.WORKFLOWS_CSV)
p.add_argument("--tar", default=paths.WORKFLOWS_TAR)
p.add_argument("--listing", default=paths.LISTING_DETAILS)
p.add_argument("--actions", default=paths.ACTIONS_DATASET_JSONL)
p.add_argument("--min-repos", type=int, default=20, help="min repos using an action to get its own matrix column")
p.add_argument("--extra-actions", default=paths.EXTRA_ACTIONS,
               help="well-known security actions missing from the Marketplace security category "
                    "(added only if their repo isn't already in the catalog)")
args = p.parse_args()

GZ_MAGIC = b"\x1f\x8b"

def open_gz(path):
    """Open a .gz file that may be gzipped once, twice, or not at all."""
    with open(path, "rb") as f:
        if f.read(2) != GZ_MAGIC:
            return open(path, "rb")
    f = gzip.open(path, "rb")
    if f.peek(2)[:2] == GZ_MAGIC:          # Zenodo's extra gzip layer
        f = gzip.GzipFile(fileobj=f)
    return f

def parse_dates(s):
    """Parse commit dates whatever their format: epoch numbers, ISO 8601 (with or without
    time zone offsets), or anything else pandas/dateutil understands. Result is UTC."""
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

# ---------------- catalog: action repo -> slug, slug -> categories ----------------
catalog = {}
for line in open(args.listing):
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("owner") and r.get("repo"):
        catalog.setdefault(f"{r['owner']}/{r['repo']}".lower(), r["slug"])
n_market = len(catalog)
extra_cats = {}
if args.extra_actions and os.path.exists(args.extra_actions):
    for repo, info in json.load(open(args.extra_actions)).items():
        if repo.lower() not in catalog:
            catalog[repo.lower()] = info["slug"]
            extra_cats[info["slug"]] = info["categories"]
print(f"Catalog: {n_market} Marketplace security action repos + {len(extra_cats)} extra well-known actions")
if extra_cats:
    print("  added:", ", ".join(sorted(extra_cats)))

slug_cats = {}
if os.path.exists(args.actions):
    for line in open(args.actions):
        if line.strip():
            r = json.loads(line)
            slug_cats[r["slug"]] = [c for c in r.get("categories", []) if c not in ("unknown", "other", "general_security")]
else:
    print(f"WARNING: {args.actions} not found; repo_category_matrix.csv will be skipped")
slug_cats.update(extra_cats)

USES_RE = re.compile(r"""^[ \t]*-?[ \t]*uses[ \t]*:[ \t]*['"]?([^\s'"#]+)""", re.M)

def security_slugs(text):
    found = set()
    for ref in USES_RE.findall(text):
        if ref.startswith(("./", "docker://")):
            continue
        parts = ref.split("@")[0].split("/")
        if len(parts) >= 2:
            slug = catalog.get(f"{parts[0]}/{parts[1]}".lower())
            if slug:
                found.add(slug)
    return found

# ---------------- workflow file metadata ----------------
print("Reading workflows.csv ...")
cols = ["repository", "commit_hash", "committed_date", "file_path",
        "file_hash", "git_change_type", "uid"]
df = pd.read_csv(open_gz(args.csv), usecols=cols, dtype=str)   # author names/emails are not loaded
df["committed_date"] = parse_dates(df["committed_date"])
bad = df["committed_date"].isna()
print(f"  unparseable dates: {int(bad.sum()):,}")
if bad.mean() > 0.01:
    print("ERROR: too many dates could not be parsed. Example raw values:")
    print(pd.read_csv(open_gz(args.csv), usecols=["committed_date"], dtype=str, nrows=8)["committed_date"].tolist())
    sys.exit("Send these example values to Claude so the date format can be added.")
needed = set(df["file_hash"].dropna())
print(f"{len(df):,} workflow file versions from {df['repository'].nunique():,} repositories")

# ---------------- stream the tar and find security actions in each file version ----------------
print("Scanning workflow files in the tar (this is the slow part) ...")
uses_by_hash, matched, unmatched_examples = {}, 0, []
with tarfile.open(fileobj=open_gz(args.tar), mode="r|") as tf:
    for i, m in enumerate(tf, 1):
        if not m.isfile():
            continue
        base = os.path.basename(m.name)
        key = base if base in needed else os.path.splitext(base)[0]
        if key not in needed:
            if len(unmatched_examples) < 5:
                unmatched_examples.append(m.name)
            continue
        matched += 1
        data = tf.extractfile(m).read()
        if b"uses" not in data:
            continue
        slugs = security_slugs(data.decode("utf-8", errors="ignore"))
        if slugs:
            uses_by_hash[key] = sorted(slugs)
        if matched % 250_000 == 0:
            print(f"  {matched:,} files scanned, {len(uses_by_hash):,} contain a security action")

if matched == 0:
    print("ERROR: no tar members matched file_hash values from the CSV.")
    print("  Example tar member names:", unmatched_examples)
    print("  Example file_hash values:", list(needed)[:5])
    sys.exit("Send these two lines to Claude so the matching rule can be adjusted.")
print(f"Done: {matched:,} files scanned, {len(uses_by_hash):,} contain a catalog security action")

# ---------------- adoption events ----------------
df = df.sort_values("committed_date", kind="stable")
df["slugs"] = df["file_hash"].map(uses_by_hash)

ev = df.dropna(subset=["slugs"]).explode("slugs")
events = (ev.groupby(["repository", "slugs"], sort=False)
            .agg(first_added_date=("committed_date", "first"),
                 first_added_commit=("commit_hash", "first"),
                 n_versions_using=("commit_hash", "size"))
            .reset_index().rename(columns={"slugs": "slug"}))

latest = df.groupby(["repository", "uid"], sort=False).tail(1)       # newest version of each workflow file
active = latest[latest["git_change_type"] != "D"].dropna(subset=["slugs"]).explode("slugs")
current = set(zip(active["repository"], active["slugs"]))
events["still_used"] = [(r, s) in current for r, s in zip(events["repository"], events["slug"])]
events["categories"] = events["slug"].map(lambda s: ";".join(slug_cats.get(s, [])))
events.to_csv(paths.USAGE_EVENTS, index=False)

# ---------------- per-repo summary + cutoff commit ----------------
repos = df.groupby("repository").agg(
    n_workflow_versions=("file_hash", "size"),
    n_workflow_files=("uid", "nunique"),
    first_workflow_date=("committed_date", "min"),
    last_workflow_date=("committed_date", "max"))
first_adopt = (events.sort_values("first_added_date")
                     .groupby("repository")
                     .first()[["first_added_date", "first_added_commit"]]
                     .rename(columns={"first_added_date": "first_security_date",
                                      "first_added_commit": "cutoff_commit"}))
repos = repos.join(first_adopt)
repos["n_security_actions"] = events.groupby("repository").size()
repos["n_security_actions"] = repos["n_security_actions"].fillna(0).astype(int)
# cutoff_commit = first commit that added a security action. Features are taken from its
# PARENT commit (state just before adoption). Empty = repo never adopted one -> use HEAD.
repos.reset_index().to_csv(paths.REPOS, index=False)

# ---------------- matrices ----------------
all_repos = repos.index
counts = events.groupby("slug")["repository"].nunique().sort_values(ascending=False)
keep = counts[counts >= args.min_repos].index
am = (events[events["slug"].isin(keep)]
        .assign(v=1).pivot_table(index="repository", columns="slug", values="v", aggfunc="max")
        .reindex(all_repos).fillna(0).astype(int))
am.reset_index().to_csv(paths.REPO_ACTION_MATRIX, index=False)

if slug_cats:
    ce = events.assign(cat=events["categories"].str.split(";")).explode("cat")
    ce = ce[ce["cat"].fillna("") != ""]
    cm = (ce.assign(v=1).pivot_table(index="repository", columns="cat", values="v", aggfunc="max")
            .reindex(all_repos).fillna(0).astype(int))
    cm.reset_index().to_csv(paths.REPO_CATEGORY_MATRIX, index=False)

# ---------------- summary ----------------
n = len(all_repos)
print(f"\n{n:,} repositories; {int((repos['n_security_actions'] > 0).sum()):,} "
      f"({(repos['n_security_actions'] > 0).mean():.1%}) use at least one catalog security action")
print("\nTop 15 security actions by number of repos:")
print(counts.head(15).to_string())
if slug_cats:
    print("\nCategory prevalence (share of repos):")
    print((cm.sum() / n).sort_values(ascending=False).map("{:.1%}".format).to_string())
print("\nWrote usage_events.csv, repos.csv, repo_action_matrix.csv"
      + (", repo_category_matrix.csv" if slug_cats else ""))