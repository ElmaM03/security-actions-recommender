import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from recommender import Recommender

r = Recommender()
token = os.environ["GITHUB_TOKEN"]

orig = r.fetch_features("GatherPress/gatherpress", token)
fork = r.fetch_features("ElmaM03/gatherpress", token)

# Copy the "new fork" metadata (stars, forks, contributors, age, releases, topics, is_fork) from the original
meta = [c for c in orig if c.startswith(("f_log_", "f_age", "f_is_fork", "f_n_releases", "f_has_topics"))]
print("replaced:", {c: (fork.get(c), orig[c]) for c in meta})
for c in meta:
    fork[c] = orig[c]

out = r.recommend(fork)
print("covered:", sorted(out["covered"]))
print("rank:", [(c, round(p, 3)) for c, p in out["scores"]])
for s in out["shown"]:
    print(f"  {s['category']:22s} {s['score']:.3f} why={s['why']}")