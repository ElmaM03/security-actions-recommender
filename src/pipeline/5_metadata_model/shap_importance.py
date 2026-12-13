#!/usr/bin/env python3
"""
shap_importance.py - which features drive the recommender? SHAP on the train_combined_model.py gradient-boosting model.

For every modelled category, explains the calibrated GBM score (the 3 cross-validated GBMs behind it,
SHAP values averaged; see src/lib/explain.py) on the HELD-OUT test repos of the owner split, so the
explanation describes how the model behaves on repos it never saw.

Outputs (results/shap/)
  shap_importance.csv       category, feature, name, mean |SHAP|, rank, share of the category's total,
                            direction (higher value -> more / less likely to be recommended)
  shap_top_features.csv     feature x category mean |SHAP|, top features overall
  shap_heatmap.png          the same as a heatmap
  shap_beeswarm_<cat>.png   per-category SHAP summary (beeswarm) plot
  shap_vs_rq3.csv           direction agreement with the RQ3 regression (significant effects only),
                            if results/rq3_associations/odds_ratios.csv exists

Run:    python src/pipeline/5_metadata_model/shap_importance.py
        python src/pipeline/5_metadata_model/shap_importance.py --bundle model_combined.joblib --sample 5000
        python src/pipeline/5_metadata_model/shap_importance.py --raw     (explain raw GBM instead of calibrated)
        python src/pipeline/5_metadata_model/shap_importance.py --bundle runs/x/models/model_combined_train_only.joblib --out-dir results/shap/x
Needs:  pip install shap
Input:  models/combined/model_combined_train_only.joblib, results/combined_model/latest/test_repos_combined.csv,
        interim/repo_features.jsonl, interim/deps_repo_features_strict.jsonl
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, explain.py)
import paths  # noqa: E402
import argparse
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import explain  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

p = argparse.ArgumentParser()
p.add_argument("--bundle", default=paths.MODEL_COMBINED_TRAIN_ONLY,
               help="model file (default: the train-only model, explained on its held-out test repos)")
p.add_argument("--test-repos", default=paths.TEST_REPOS_COMBINED,
               help="repos to explain; ignored with --all-repos")
p.add_argument("--all-repos", action="store_true", help="explain on all repos instead of the test split")
p.add_argument("--sample", type=int, default=0, help="explain a random sample of this many repos (0 = all)")
p.add_argument("--raw", action="store_true", help="explain the raw GBM instead of the calibrated one")
p.add_argument("--top", type=int, default=15, help="features shown in the heatmap and beeswarm plots")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out-dir", default=paths.RESULTS_SHAP_DIR, help="where to write the outputs")
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)


def out(name):
    return os.path.join(args.out_dir, name)

if not explain.AVAILABLE:
    raise SystemExit("shap is not installed: pip install shap")

bundle = joblib.load(paths.find(args.bundle))
ex = explain.GBMExplainer(bundle, calibrated=not args.raw)
cats, cols = ex.cats, ex.cols
print(f"Model: {os.path.basename(args.bundle)} ({'calibrated' if ex.calibrated else 'raw'} GBM), "
      f"{len(cats)} categories, {len(cols)} features")

# ---------------------------------------------------------------- data (same preparation as train_combined_model.py)
parts = []
for path in (paths.REPO_FEATURES, paths.DEPS_REPO_FEATURES_STRICT):
    if os.path.exists(path):
        f = pd.read_json(path, lines=True)
        if "error" in f:
            f = f[f["error"].isna()]
        parts.append(f)
df = pd.concat(parts, ignore_index=True, sort=False)
df["repository_l"] = df["repository"].str.lower()
df = df.drop_duplicates("repository_l", keep="first")          # Cardoen first, as in train_combined_model.py
if "f_age_days_at_snapshot" in df:
    df["f_age_days_at_snapshot"] = df["f_age_days_at_snapshot"].clip(lower=0)
if "f_is_fork" in df:
    df = df[df["f_is_fork"].fillna(0) != 1]
if not args.all_repos:
    test = set(pd.read_csv(paths.find(args.test_repos))["repository"].str.lower())
    df = df[df["repository_l"].isin(test)]
if args.sample and len(df) > args.sample:
    df = df.sample(args.sample, random_state=args.seed)
X = ex.matrix(df)
print(f"Explaining {len(df):,} repos ({'all repos' if args.all_repos else 'held-out test split'})")

# ---------------------------------------------------------------- SHAP per category
rows, store = [], {}
for c in cats:
    _, V = ex.shap_values(X, c)
    store[c] = V
    mabs = np.abs(V).mean(0)
    total = mabs.sum() or 1.0
    for j, col in enumerate(cols):
        x, v = X[:, j], V[:, j]
        corr = np.corrcoef(x, v)[0, 1] if x.std() > 0 and v.std() > 0 else np.nan
        rows.append({"category": c, "feature": col, "name": explain.feature_name(col),
                     "mean_abs_shap": mabs[j], "share": mabs[j] / total,
                     "direction": "" if np.isnan(corr) else ("higher -> more likely" if corr > 0
                                                             else "higher -> less likely"),
                     "value_shap_corr": corr})
imp = pd.DataFrame(rows)
imp["rank"] = imp.groupby("category")["mean_abs_shap"].rank(ascending=False, method="first").astype(int)
imp = imp.sort_values(["category", "rank"])
imp.to_csv(out("shap_importance.csv"), index=False, float_format="%.5g")

piv = imp.pivot(index="feature", columns="category", values="mean_abs_shap")[cats]
order = piv.div(piv.sum(0), axis=1).mean(1).sort_values(ascending=False).index   # by average share
top = piv.loc[order[:args.top]]
top.index = [explain.feature_name(c) for c in top.index]
top.to_csv(out("shap_top_features.csv"), float_format="%.5g")

# ---------------------------------------------------------------- plots
SPECIAL = {"sast": "SAST", "iac_scanning": "IaC", "sbom_license": "SBOM / licence"}
clab = [SPECIAL.get(c, c.replace("_", " ").capitalize()) for c in cats]
share = top.div(piv.sum(0), axis=1)                                     # share of each category's total
fig, ax = plt.subplots(figsize=(1.0 * len(cats) + 3.5, 0.42 * len(top) + 1.6))
im = ax.imshow(share.to_numpy(), cmap="Greens", aspect="auto", vmin=0)
ax.set_xticks(range(len(cats)), clab, rotation=35, ha="right")
ax.set_yticks(range(len(top)), top.index)
for i in range(share.shape[0]):
    for j in range(share.shape[1]):
        val = share.iat[i, j]
        ax.text(j, i, f"{val:.0%}", ha="center", va="center", fontsize=8,
                color="white" if val > share.to_numpy().max() * 0.6 else "black")
ax.set_title("What drives each category's score: share of mean |SHAP|", fontsize=12)
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
fig.tight_layout()
fig.savefig(out("shap_heatmap.png"), dpi=200)
plt.close(fig)

names = [explain.feature_name(c) for c in cols]
for c, lab in zip(cats, clab):
    explain.shap.summary_plot(store[c], X, feature_names=names, max_display=min(args.top, 12), show=False,
                              plot_size=(8, 5.5))
    plt.title(f"{lab}: SHAP values (log-odds)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out(f"shap_beeswarm_{c}.png"), dpi=160)
    plt.close("all")

# ---------------------------------------------------------------- summary
print("\nTop 3 features per category (share of mean |SHAP|, direction):")
for c in cats:
    t = imp[(imp.category == c) & (imp["rank"] <= 3)]
    print(f"  {c:22s} " + "; ".join(f"{r.name} {r.share:.0%} ({'+' if 'more' in r.direction else '-'})"
                                    for r in t.itertuples()))

# ---------------------------------------------------------------- agreement with RQ3
rq3 = paths.rq3_result("odds_ratios.csv")
if os.path.exists(rq3):
    o = pd.read_csv(rq3)
    o = o[(o["model"] == "mixed") & (o["feature"] != "const") & (o["q"] < 0.05) & o["models_agree"]]
    m = o.merge(imp, on=["category", "feature"], how="inner")
    m = m[m["direction"] != ""]
    m["rq3_direction"] = np.where(m["odds_ratio"] > 1, "more likely", "less likely")
    m["shap_direction"] = np.where(m["direction"].str.contains("more"), "more likely", "less likely")
    m["agree"] = m["rq3_direction"] == m["shap_direction"]
    m = m[["category", "feature", "name", "odds_ratio", "q", "rq3_direction", "shap_direction", "agree",
           "mean_abs_shap", "rank"]].sort_values(["category", "rank"])
    m.to_csv(out("shap_vs_rq3.csv"), index=False, float_format="%.4g")
    print(f"\nDirection agreement with RQ3 (significant effects in both regression models): "
          f"{m['agree'].mean():.0%} of {len(m)} category x feature effects")

print(f"\nOutputs in {args.out_dir}")
