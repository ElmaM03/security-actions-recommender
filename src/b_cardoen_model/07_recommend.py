"""
Step 7: recommend security actions for any public repo.

  1. fetch the repo's current snapshot and compute the same features as training
  2. the model scores every security category
  3. skip categories the repo already covers
  4. inside each top category, pick the most trustworthy action from actions_dataset.jsonl

Needs:  export GITHUB_TOKEN=github_pat_xxx
Input:  model.joblib (step 6), actions_dataset.jsonl (step 3), listing_details.jsonl (step 1)

Run:    python 07_recommend.py owner/repo
        python 07_recommend.py owner/repo --model knn --k 3
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, math, os
import numpy as np, joblib
from repo_features import fetch, load_catalog

p = argparse.ArgumentParser()
p.add_argument("repo")
p.add_argument("--k", type=int, default=5)
p.add_argument("--model", choices=["gbm", "knn"], default="gbm")
p.add_argument("--min-score", type=float, default=0.05,
               help="hide categories the model scores below this (low confidence)")
p.add_argument("--features-json", help="use a saved feature dict instead of calling GitHub (for testing)")
p.add_argument("--before-adoption", action="store_true",
               help="backtest: profile the repo just BEFORE its first security action (cutoff from repos.csv) "
                    "and compare with what it actually adopted later (usage_events.csv)")
p.add_argument("--bundle", default=None,
               help="model file (default: model.joblib; with --before-adoption: model_train_only.joblib)")
args = p.parse_args()

import pandas as pd
bundle_path = paths.find(args.bundle) or (paths.MODEL_TRAIN_ONLY if args.before_adoption else paths.MODEL)
bundle = joblib.load(bundle_path)
cutoff = None
if args.before_adoption:
    repos_df = pd.read_csv(paths.REPOS, dtype={"cutoff_commit": str})
    row = repos_df[repos_df["repository"].str.lower() == args.repo.lower()]
    if row.empty or row.iloc[0]["n_security_actions"] == 0 or pd.isna(row.iloc[0]["cutoff_commit"]):
        exit(f"{args.repo} has no adoption cutoff in repos.csv (it never adopted a catalog security action).")
    cutoff = row.iloc[0]["cutoff_commit"]
    if os.path.exists(paths.TEST_REPOS) and bundle_path == paths.MODEL_TRAIN_ONLY:
        test_set = set(pd.read_csv(paths.TEST_REPOS)["repository"].str.lower())
        if args.repo.lower() not in test_set:
            print("NOTE: this repo was in the TRAINING split, so the result is optimistic. "
                  "Pick one from test_repos.csv for a fair test.")
catalog = load_catalog()
actions = [json.loads(l) for l in open(paths.ACTIONS_DATASET_JSONL) if l.strip()]
known_repos = {a["repo"].lower() for a in actions}
extras = json.load(open(paths.EXTRA_ACTIONS)) if os.path.exists(paths.EXTRA_ACTIONS) else {}
extras = {k.lower(): v for k, v in extras.items()}
for a in actions:                       # well-known actions that ARE in the Marketplace data
    info = extras.get(a["repo"].lower())
    if info:
        a["well_known"] = True
        if info.get("ecosystems"):
            a["ecosystems"] = info["ecosystems"]
        if info.get("needs_external_secret"):      # e.g. Snyk reads SNYK_TOKEN from env, not an input
            a["needs_external_secret"] = True
        if info.get("deprecated"):                 # never recommend deprecated actions
            a["archived"] = True
for repo, info in extras.items():       # well-known actions missing from the Marketplace data
    if repo not in known_repos:
        actions.append({"slug": info["slug"], "title": info["title"], "repo": repo,
                        "categories": info["categories"], "ecosystems": info.get("ecosystems", []),
                        "verified_creator": True, "stars": 0, "well_known": True,
                        "needs_external_secret": bool(info.get("needs_external_secret")),
                        "archived": bool(info.get("deprecated")),
                        "url": f"https://github.com/{repo}"})
slug_cats = {a["slug"]: a.get("categories", []) for a in actions}

# ---------- 1. features ----------
if args.features_json:
    f = json.load(open(args.features_json))
else:
    token = os.environ.get("GITHUB_TOKEN") or exit("Set GITHUB_TOKEN first.")
    owner, name = args.repo.split("/", 1)
    (f,), _ = fetch([(owner, name, cutoff)], token, catalog)
    if f.get("error"):
        exit(f"Could not read {args.repo}: {f['error']}")
x = np.array([[float(f.get(c) or 0) for c in bundle["feature_cols"]]])

# ---------- 2. score categories ----------
cats = bundle["categories"]
if args.model == "gbm":
    probs = np.array([bundle["gbm"][c].predict_proba(x)[0, 1] for c in cats])
else:
    xt = np.sign(x) * np.log1p(np.abs(x)) if bundle.get("knn_log_transform") else x
    _, nb = bundle["knn"].kneighbors(np.clip(np.nan_to_num(bundle["scaler"].transform(xt)), -5, 5))
    probs = bundle["knn_labels"][nb[0]].mean(axis=0)
    similar = [bundle["knn_repos"][i] for i in nb[0][:5]]

# ---------- 3. skip what's already covered ----------
existing = [s for s in (f.get("x_existing_security_actions") or "").split(";") if s]
covered = {c for s in existing for c in slug_cats.get(s, [])}
if f.get("x_has_dependabot") or f.get("x_has_renovate"):   # dependabot.yml / renovate.json = version updates
    covered.add("dependency_updates")
if f.get("x_has_snyk"):
    covered.add("dependency_scanning")

# ---------- 4. best action per category ----------
LANG_TO_ECO = {"javascript": "javascript", "typescript": "javascript", "python": "python", "java": "java",
               "kotlin": "java", "scala": "java", "go": "go", "ruby": "ruby", "php": "php", "rust": "rust",
               "c_": "dotnet", "dockerfile": "docker", "hcl": "terraform"}

def repo_ecosystems(f):
    eco = {k[len("f_eco_"):] for k, v in f.items() if k.startswith("f_eco_") and v}
    eco |= {e for lang, e in LANG_TO_ECO.items() if (f.get(f"f_lang_{lang}") or 0) >= 0.2}
    if f.get("f_has_dockerfile"):
        eco.add("docker")
    if f.get("f_has_terraform"):
        eco.add("terraform")
    return eco

REPO_ECO = repo_ecosystems(f)

def action_score(a):
    s = 3 * bool(a.get("verified_creator"))
    s += min(math.log1p(a.get("stars") or 0), math.log1p(5000))   # popularity, capped
    s += 15 * bool(a.get("well_known"))                           # curated list: CodeQL, Gitleaks, OSV-Scanner, ...
    if a.get("days_since_release") is not None and a["days_since_release"] < 365:
        s += 1.5
    s -= 3 * bool(a.get("needs_external_secret")) + 2 * bool(a.get("paid_hints"))
    eco = set(a.get("ecosystems") or []) - {"docker"}      # docker is mentioned by most READMEs
    if eco:
        s += 2 if eco & REPO_ECO else -4                   # language-specific tool for another language
    return s

def best_actions(cat, n=3):
    cands = [a for a in actions if cat in a.get("categories", []) and not a.get("archived")]
    return sorted(cands, key=action_score, reverse=True)[:n]

TIPS = {
    "dependency_updates": "Easiest option: add a .github/dependabot.yml file to turn on Dependabot version updates.",
    "secret_scanning": "Also free for public repos: turn on secret scanning + push protection (Settings > Code security).",
    "sast": "CodeQL can also be enabled without a workflow file: Settings > Code security > Code scanning > Default setup.",
    "dependency_scanning": "Also turn on Dependabot alerts (Settings > Code security) to be notified about vulnerable dependencies.",
}

EVIDENCE = {
    "dependency_scanning": [("f_has_lockfile", "has a dependency lockfile"), ("f_eco_javascript", "npm project"),
                            ("f_eco_python", "Python project"), ("f_eco_java", "Java project")],
    "container_scanning": [("f_has_dockerfile", "has a Dockerfile / compose file")],
    "iac_scanning": [("f_has_terraform", "has Terraform"), ("f_has_k8s_helm", "has Kubernetes/Helm config")],
    "workflow_hardening": [("f_trig_pull_request_target", "uses pull_request_target"),
                           ("f_secrets_refs", "workflows use secrets"), ("f_n_workflows", "has CI workflows")],
    "provenance_signing": [("f_publishes", "publishes packages or releases")],
    "secret_scanning": [("f_secrets_refs", "workflows handle secrets"), ("f_log_contributors", "many contributors")],
    "cloud_posture": [("f_deploys_cloud", "deploys to a cloud provider")],
}

ranked = [(c, p_) for c, p_ in sorted(zip(cats, probs), key=lambda t: -t[1]) if c not in covered]
when = f"as of {f.get('snapshot_date', '?')[:10]}, just before its first security action" if cutoff else "current state"
print(f"\nRecommendations for {args.repo}  ({when}; model: {args.model}, {bundle_path})")
if existing:
    print(f"Already uses: {', '.join(existing)}")
if covered:
    print(f"Categories already covered (skipped): {', '.join(sorted(covered))}")
if args.model == "knn":
    print(f"Most similar training repos: {', '.join(similar)}")
shown = [(c, p_) for c, p_ in ranked if p_ >= args.min_score][:args.k]
hidden = [c for c, p_ in ranked if p_ < args.min_score]
if not shown:
    print("\nNo category scored above --min-score; the repo looks well covered for what the model can predict.")
adopted = {}
if args.before_adoption and os.path.exists(paths.USAGE_EVENTS):
    ev = pd.read_csv(paths.USAGE_EVENTS)
    ev = ev[ev["repository"].str.lower() == args.repo.lower()]
    for r in ev.itertuples():
        for c in str(r.categories if isinstance(r.categories, str) else "").split(";"):
            if c in cats:
                adopted.setdefault(c, []).append(f"{r.slug} ({str(r.first_added_date)[:10]})")
for rank, (c, p_) in enumerate(shown, 1):
    mark = ("   <-- HIT: adopted later" if c in adopted else "   (not adopted)") if args.before_adoption else ""
    why = [txt for col, txt in EVIDENCE.get(c, []) if (f.get(col) or 0) > 0]
    print(f"\n{rank}. {c.replace('_', ' ')}   score {p_:.2f}"
          + (f"   (why: {'; '.join(why)})" if why else "") + mark)
    if c in TIPS:
        print(f"   tip: {TIPS[c]}")
    picks = best_actions(c)
    if not picks:
        print("   (no action in the catalog for this category)")
    for i, a in enumerate(picks):
        tag = "recommended" if i == 0 else "alternative"
        flags = [s for s, ok in [("verified", a.get("verified_creator")),
                                 ("needs API key", a.get("needs_external_secret")),
                                 ("may be paid", a.get("paid_hints"))] if ok]
        pop = "well-known" if a.get("well_known") else f"{a.get('stars', 0)} stars"
        print(f"   - [{tag}] {a['title']}  ({a['repo']}, {pop}"
              + (f", {', '.join(flags)}" if flags else "") + ")")
        print(f"     {a.get('url') or 'https://github.com/marketplace/actions/' + a['slug']}")
if args.before_adoption:
    print("\n=== What the repo actually adopted later ===")
    if not adopted:
        print("(none of the modelled categories; it only adopted categories outside the model)")
    top = {c for c, _ in shown}
    for c, items in adopted.items():
        mark = "recommended" if c in top else "MISSED"
        print(f"  {c:22s} {mark:12s} {', '.join(items)}")
    if adopted:
        hits = len(set(adopted) & top)
        print(f"Hits: {hits}/{len(adopted)} adopted categories were in the top {len(shown)} recommendations")
if hidden:
    print(f"\nLow confidence (score < {args.min_score}), not shown: {', '.join(c.replace('_', ' ') for c in hidden)}")