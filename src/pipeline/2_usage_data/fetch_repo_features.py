"""
fetch_repo_features.py: collect features for the repos in repos.csv.

For repos that adopted a security action, features come from the commit JUST BEFORE
the first adoption (so the label can't leak into the features). Repos that never adopted
one are profiled at their current default branch.

Needs:  export GITHUB_TOKEN=github_pat_xxx
Input:  repos.csv (build_usage_table.py), listing_details.jsonl (scrape_listing_details.py)
Output: repo_features.jsonl  (resumable; run again to continue)

Run:    python fetch_repo_features.py --negatives 10000
        --negatives = how many never-adopted repos to sample (all adopters are always included)
        python fetch_repo_features.py --code-sample
        --code-sample = instead, every repo of the code model's main sample (code_sample.csv,
                        use_main) that has no features yet, at the same cutoff commit
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, os, time
import pandas as pd
from repo_features import fetch, load_catalog

p = argparse.ArgumentParser()
p.add_argument("--repos", default=paths.REPOS)
p.add_argument("--out", default=paths.REPO_FEATURES)
p.add_argument("--negatives", type=int, default=10000)
p.add_argument("--batch", type=int, default=5)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--code-sample", action="store_true",
               help="fetch the code model's main-sample repos (code_sample.csv) instead of a random sample")
args = p.parse_args()

token = os.environ.get("GITHUB_TOKEN") or exit("Set GITHUB_TOKEN first.")
catalog = load_catalog()

repos = pd.read_csv(args.repos, dtype={"cutoff_commit": str})
pos = repos[repos["n_security_actions"] > 0]
neg = repos[repos["n_security_actions"] == 0]
if args.code_sample:
    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    keep = set(cs.loc[cs["use_main"] == 1, "repository"])
    pos, neg = pos[pos.repository.isin(keep)], neg[neg.repository.isin(keep)]
else:
    neg = neg.sample(min(args.negatives, len(neg)), random_state=args.seed)
sample = pd.concat([pos, neg]).sample(frac=1, random_state=args.seed)
print(f"Sample: {len(pos):,} adopters + {len(neg):,} non-adopters")

done = set()
if os.path.exists(args.out):
    done = {json.loads(l)["repository"] for l in open(args.out) if l.strip()}
todo = [(r.repository, None if pd.isna(r.cutoff_commit) else r.cutoff_commit)
        for r in sample.itertuples() if r.repository not in done]
print(f"{len(done):,} already done, {len(todo):,} to go")

with open(args.out, "a") as out:
    for s in range(0, len(todo), args.batch):
        chunk = todo[s:s + args.batch]
        batch = [(*repo.split("/", 1), sha) for repo, sha in chunk]
        try:
            rows, rl = fetch(batch, token, catalog)
        except RuntimeError:
            print("Giving up for now; run the script again later to resume.")
            break
        for row, (_, sha) in zip(rows, chunk):
            row["used_cutoff"] = sha is not None
            out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"[{min(s + args.batch, len(todo)):,}/{len(todo):,}] rate limit left: {rl.get('remaining')}")
        if rl.get("remaining") is not None and rl["remaining"] < 50:
            print("Rate limit nearly used up; sleeping 15 minutes")
            time.sleep(900)
