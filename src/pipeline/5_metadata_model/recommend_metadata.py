"""
recommend_metadata.py: recommend security actions for any public repo.

  1. fetch the repo's current snapshot and compute the same features as training
  2. the model scores every security category (calibrated probabilities when the model has them)
  3. skip categories the repo already covers
  4. inside each top category, pick the most trustworthy action from the catalogue
  5. explain each recommended category with SHAP: the features of THIS repo that pushed its score up
     (--explain also shows the features pushing it down)

Default model: the COMBINED model from train_combined_model.py (Cardoen + dependents data, trained on the
TF-IDF + keywords hybrid labels), models/combined/model_combined.joblib. Falls back to the
Cardoen-only model (train_cardoen_model.py) if train_combined_model.py has not been run.
Catalogue categories come from the same hybrid categorizer (interim/actions_setfit.csv, setfit_categorizer.py),
so the recommender and the action picker use one set of labels. --catalog-labels keyword restores
the old keyword categories.

Needs:  export GITHUB_TOKEN=github_pat_xxx   (not needed with --features-json)
Input:  model_combined.joblib (train_combined_model.py), actions_dataset.jsonl (build_actions_dataset.py), actions_setfit.csv (setfit_categorizer.py),
        listing_details.jsonl (scrape_listing_details.py)

Run:    python recommend_metadata.py owner/repo
        python recommend_metadata.py owner/repo --model knn --k 3
        python recommend_metadata.py owner/repo --before-adoption          (backtest on a past adoption)
        python recommend_metadata.py owner/repo --explain                  (full SHAP breakdown)
        python recommend_metadata.py owner/repo --bundle model.joblib --catalog-labels keyword   (old Cardoen demo)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, os
from recommender import Recommender, nice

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
               help="model file (default: model_combined.joblib; with --before-adoption: "
                    "model_combined_train_only.joblib). model.joblib = old Cardoen-only model")
p.add_argument("--catalog-labels", choices=["hybrid", "keyword"], default="hybrid",
               help="which categories to use for the action catalogue (default: TF-IDF + keywords hybrid)")
p.add_argument("--raw-scores", action="store_true",
               help="show raw GBM probabilities instead of the calibrated ones")
p.add_argument("--explain", action="store_true",
               help="show the SHAP breakdown per recommended category (features pushing up and down)")
args = p.parse_args()

rec = Recommender(args.bundle, args.catalog_labels, args.before_adoption)
cutoff = None
if args.before_adoption:
    cutoff = rec.adoption_cutoff(args.repo)
    if cutoff is None:
        exit(f"{args.repo} has no adoption cutoff in repos.csv (it never adopted a catalog security action).")
    if rec.in_test_split(args.repo) is False:
        print("NOTE: this repo was in the TRAINING split, so the result is optimistic. "
              f"Pick one from {os.path.basename(rec.test_file())} for a fair test.")

# ---------- 1. features ----------
if args.features_json:
    f = json.load(open(args.features_json))
else:
    token = os.environ.get("GITHUB_TOKEN") or exit("Set GITHUB_TOKEN first.")
    try:
        f = rec.fetch_features(args.repo, token, cutoff)
    except ValueError as e:
        exit(str(e))

# ---------- 2-4. score, skip covered, pick actions ----------
out = rec.recommend(f, args.model, args.raw_scores, args.k, args.min_score)
when = f"as of {f.get('snapshot_date', '?')[:10]}, just before its first security action" if cutoff else "current state"
print(f"\nRecommendations for {args.repo}  ({when})")
print(f"Model: {rec.kind} {args.model}{', calibrated' if out['calibrated'] else ''} - "
      f"{os.path.basename(rec.bundle_path)}; catalogue labels: {args.catalog_labels}")
if out["existing"]:
    print(f"Already uses: {', '.join(out['existing'])}")
if out["covered"]:
    print(f"Categories already covered (skipped): {', '.join(sorted(out['covered']))}")
if args.model == "knn":
    print(f"Most similar training repos: {', '.join(out['similar'])}")
if not out["shown"]:
    print("\nNo category scored above --min-score; the repo looks well covered for what the model can predict.")
adopted = rec.adopted_later(args.repo) if args.before_adoption and os.path.exists(paths.USAGE_EVENTS) else {}
for rank, r in enumerate(out["shown"], 1):
    c = r["category"]
    mark = ("   <-- HIT: adopted later" if c in adopted else "   (not adopted)") if args.before_adoption else ""
    print(f"\n{rank}. {nice(c)}   score {r['score']:.2f}" + mark)
    if r["why_source"] == "shap":
        ups = [s for s in r["shap"] if s["contribution"] > 0][:3]
        if ups:
            print("   why (SHAP): " + "; ".join(f"{s['text']} ({s['contribution']:+.2f})" for s in ups))
        if args.explain:
            downs = [s for s in r["shap"] if s["contribution"] < 0][:3]
            if downs:
                print("   against:    " + "; ".join(f"{s['text']} ({s['contribution']:+.2f})" for s in downs))
    elif r["why"]:
        print(f"   why: {'; '.join(r['why'])}")
    if r["tip"]:
        print(f"   tip: {r['tip']}")
    if not r["actions"]:
        print("   (no action in the catalog for this category)")
    for a in r["actions"]:
        flags = [s for s, ok in [("verified", a["verified"]), ("needs API key", a["needs_key"]),
                                 ("may be paid", a["paid"])] if ok]
        pop = "well-known" if a["well_known"] else f"{a['stars']} stars"
        print(f"   - [{a['tag']}] {a['title']}  ({a['repo']}, {pop}"
              + (f", {', '.join(flags)}" if flags else "") + ")")
        print(f"     {a['url']}")
if args.before_adoption:
    print("\n=== What the repo actually adopted later ===")
    if not adopted:
        print("(none of the modelled categories; it only adopted categories outside the model)")
    top = {r["category"] for r in out["shown"]}
    for c, items in adopted.items():
        mark = "recommended" if c in top else "MISSED"
        print(f"  {c:22s} {mark:12s} {', '.join(f'{s} ({d})' for s, d in items)}")
    if adopted:
        hits = len(set(adopted) & top)
        print(f"Hits: {hits}/{len(adopted)} adopted categories were in the top {len(out['shown'])} recommendations")
if out["hidden"]:
    print(f"\nLow confidence (score < {args.min_score}), not shown: {', '.join(nice(c) for c in out['hidden'])}")
if any(r["why_source"] == "shap" for r in out["shown"]):
    print("\nSHAP numbers are contributions in log-odds of the boosted trees behind the score: "
          "positive pushes the score up.")
