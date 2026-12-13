#!/usr/bin/env python3
"""
filter_deps_strict.py  -  option A ("strict") for the dependents features.

Keeps only repos that had NO catalogue security action at their snapshot, so the
dependents data follows the same rule as Cardoen: features come from before the
repo's first security action of any kind.

Also: drops forks, clips negative ages (imported history) to 0.

Input : deps_repo_features.jsonl, actions_dataset.csv, extra_actions.json
Output: deps_repo_features_strict.jsonl   (same format, ready for training)
        deps_strict_dropped.csv           (why each dropped repo was dropped)

Run   : python filter_deps_strict.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import json, re
from pathlib import Path
import pandas as pd

EXCLUDE = {"other", "credential_auth", "general_security", "unknown", ""}


def cats(raw):
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return set()
    parts = raw if isinstance(raw, (list, tuple)) else re.split(r"[;|,]", str(raw).strip("[]"))
    return {p.strip().strip("'\" ").lower() for p in parts} - {""}


# slug -> security categories (empty set = not a security action, e.g. create-github-app-token)
slug_cats = {}
for _, r in pd.read_csv(paths.ACTIONS_DATASET_CSV).iterrows():
    slug_cats[str(r["slug"])] = cats(r.get("categories")) - EXCLUDE
if Path(paths.EXTRA_ACTIONS).exists():
    for meta in json.loads(Path(paths.EXTRA_ACTIONS).read_text()).values():
        slug_cats[meta.get("slug", "")] = cats(meta.get("categories")) - EXCLUDE

rows = [json.loads(l) for l in open(paths.DEPS_REPO_FEATURES) if l.strip()]
keep, dropped, unknown_slugs = [], [], set()
for r in rows:
    existing = [s for s in str(r.get("x_existing_security_actions") or "").split(";") if s]
    sec = []
    for s in existing:
        if s not in slug_cats:
            unknown_slugs.add(s)
            sec.append(s)            # unknown -> treat as security, to be safe
        elif slug_cats[s]:
            sec.append(s)
    if r.get("f_is_fork") == 1:
        dropped.append({"repository": r["repository"], "reason": "fork", "existing": ""}); continue
    if sec:
        dropped.append({"repository": r["repository"], "reason": "had_security_action",
                        "existing": ";".join(sec)}); continue
    if r.get("f_age_days_at_snapshot", 0) < 0:
        r["f_age_days_at_snapshot"] = 0
    keep.append(r)

with open(paths.DEPS_REPO_FEATURES_STRICT, "w") as f:
    for r in keep:
        f.write(json.dumps(r) + "\n")
d = pd.DataFrame(dropped)
d.to_csv(paths.DEPS_STRICT_DROPPED, index=False)

print(f"input repos      : {len(rows):,}")
print(f"kept (strict)    : {len(keep):,}")
print(d["reason"].value_counts().to_string() if len(d) else "dropped: 0")
if len(d):
    top = d[d.reason == "had_security_action"]["existing"].str.split(";").explode().value_counts().head(10)
    print("\nmost common existing actions among dropped repos:\n" + top.to_string())
if unknown_slugs:
    print(f"\nnote: {len(unknown_slugs)} slugs not in the catalogue were treated as security, "
          f"e.g. {sorted(unknown_slugs)[:5]}")
print("\nWrote deps_repo_features_strict.jsonl and deps_strict_dropped.csv")
