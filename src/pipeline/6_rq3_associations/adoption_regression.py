#!/usr/bin/env python3
"""
adoption_regression.py - RQ3: which repository characteristics are associated with adopting
each category of security action?

One logistic regression per category (adopted category c: yes/no), on the pre-adoption snapshot
features from fetch_repo_features.py.

  main model        mixed-effects logistic regression, primary language as a random intercept
                    (statsmodels BinomialBayesMixedGLM, Laplace/MAP fit; flat-ish priors, so it behaves like ML)
  robustness model  ordinary logistic regression with language as fixed effects and standard
                    errors clustered by repository owner (repos of one org are not independent)

Continuous features are log-transformed where skewed and standardised, so an odds ratio is "per
1 SD". Binary features stay 0/1, so their odds ratio is "has it vs not". Language-share columns
(f_lang_*) are not fixed effects: language enters through the random intercept. Near-duplicate
features (|r| > --max-corr) are dropped, and VIFs are reported.
p-values get a Benjamini-Hochberg correction across all category x feature tests of a model.

Run:    python src/pipeline/6_rq3_associations/adoption_regression.py
        python src/pipeline/6_rq3_associations/adoption_regression.py --labels repo_category_matrix.csv
Input:  interim/repo_features.jsonl, interim/repo_category_matrix_setfit.csv (TF-IDF labels)
Output: results/rq3_associations/  odds_ratios.csv, model_summary.csv, features_used.csv,
        dropped_features.csv, odds_ratio_heatmap.png

Caveats (also printed):
  * non-adopters are a sample (~10k of 39k), so intercepts are biased; odds ratios are not
    (case-control sampling only shifts the intercept of a logistic model)
  * the snapshot is taken before the repo's FIRST security action, not before each category
  * associations, not causes
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.stats.multitest import multipletests

LOG1P = ["f_n_releases", "f_n_root_entries", "f_n_workflows", "f_n_action_refs", "f_secrets_refs"]
# order = priority when two features are near-duplicates (the earlier one is kept)
PRIORITY = ["f_log_stars", "f_log_contributors", "f_log_forks", "f_age_days_at_snapshot"]


def load(labels_path):
    f = pd.read_json(paths.REPO_FEATURES, lines=True)
    if "error" in f:
        f = f[f["error"].isna()]
    f = f.drop_duplicates("repository")
    y = pd.read_csv(labels_path)
    d = f.merge(y, on="repository", how="inner")
    cats = [c for c in y.columns if c != "repository"]
    return d, cats


def primary_language(d, min_repos):
    lang = [c for c in d.columns if c.startswith("f_lang_")]
    L = d[lang].astype(float)
    name = L.idxmax(axis=1).str.replace("f_lang_", "", regex=False)
    name[L.sum(axis=1) == 0] = "unknown"
    name = name.replace({"c_": "c#", "c__": "c++"})
    counts = name.value_counts()
    return name.where(name.map(counts) >= min_repos, "other"), lang


def build_X(d, lang_cols, min_prev, max_corr):
    fc = [c for c in d.columns if c.startswith("f_") and c not in lang_cols]
    X = d[fc].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    dropped = []
    binary = [c for c in fc if X[c].isin([0, 1]).all()]
    for c in fc:
        if X[c].std() == 0:
            dropped.append((c, "constant"))
        elif c in binary and min(X[c].mean(), 1 - X[c].mean()) < min_prev:
            dropped.append((c, f"rare (prevalence {X[c].mean():.3%})"))
    X = X.drop(columns=[c for c, _ in dropped])
    for c in LOG1P:
        if c in X:
            X[c] = np.log1p(X[c])
    X = X.rename(columns={c: c.replace("f_n_", "f_log_n_").replace("f_secrets", "f_log_secrets")
                          for c in LOG1P if c in X})
    binary = [c for c in X.columns if c in binary]
    cont = [c for c in X.columns if c not in binary]
    X[cont] = (X[cont] - X[cont].mean()) / X[cont].std()

    order = [c for c in PRIORITY if c in X] + [c for c in X.columns if c not in PRIORITY]
    corr = X[order].corr().abs()
    keep = []
    for c in order:
        hit = next((k for k in keep if corr.loc[c, k] > max_corr), None)
        if hit:
            dropped.append((c, f"|r|={corr.loc[c, hit]:.2f} with {hit}"))
        else:
            keep.append(c)
    X = X[keep]
    vif = pd.Series(np.diag(np.linalg.pinv(X.corr().values)), index=X.columns)
    info = pd.DataFrame({"feature": X.columns,
                         "type": ["binary" if c in binary else "continuous (z)" for c in X.columns],
                         "mean_raw_or_prevalence": [d[c].mean() if c in d else np.nan for c in X.columns],
                         "vif": vif.round(2).values})
    return X, info, pd.DataFrame(dropped, columns=["feature", "reason"])


def fit_mixed(y, X, lang):
    exog = sm.add_constant(X)
    Z = pd.get_dummies(lang, dtype=float)                       # one random intercept per language
    m = BinomialBayesMixedGLM(y.values, exog.values, Z.values, np.zeros(Z.shape[1], dtype=int),
                              vcp_p=1.0, fe_p=2.0, fep_names=list(exog.columns),
                              vcp_names=["lang"], vc_names=list(Z.columns))
    r = m.fit_map()                                              # Laplace: full-Hessian SEs (VB underestimates them)
    mean, sd = r.fe_mean, r.fe_sd
    z = mean / sd
    lang_sd = float(np.exp(r.vcp_mean[0]))
    out = pd.DataFrame({"feature": exog.columns, "coef": mean, "se": sd, "z": z,
                        "p": 2 * stats.norm.sf(np.abs(z))})
    re = pd.Series(r.vc_mean, index=Z.columns)
    return out, lang_sd, re


def fit_glm_clustered(y, X, lang, owner):
    dummies = pd.get_dummies(lang, prefix="lang", drop_first=True, dtype=float)
    exog = sm.add_constant(pd.concat([X, dummies.set_index(X.index)], axis=1))
    groups = pd.factorize(owner)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(y.values, exog, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
    out = pd.DataFrame({"feature": exog.columns, "coef": r.params.values, "se": r.bse.values,
                        "z": r.tvalues.values, "p": r.pvalues.values})
    out = out[~out["feature"].str.startswith("lang_")]
    p = r.predict(exog)
    auc = _auc(y.values, p)
    return out, auc


def _auc(y, s):
    r = stats.rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def heatmap(t, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping heatmap")
        return
    t = t[(t["model"] == "mixed") & (t["feature"] != "const")]
    lor = t.pivot(index="feature", columns="category", values="coef")
    q = t.pivot(index="feature", columns="category", values="q")
    lor = lor.loc[lor.abs().max(axis=1).sort_values(ascending=False).index]
    q = q.loc[lor.index, lor.columns]
    lim = min(2.0, float(np.nanmax(np.abs(lor.values))))
    fig, ax = plt.subplots(figsize=(1.0 * lor.shape[1] + 4, 0.32 * lor.shape[0] + 2))
    im = ax.imshow(lor.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(lor.shape[0]):
        for j in range(lor.shape[1]):
            v, qq = lor.values[i, j], q.values[i, j]
            if np.isnan(v):
                continue
            star = "***" if qq < 0.001 else "**" if qq < 0.01 else "*" if qq < 0.05 else ""
            ax.text(j, i, f"{np.exp(v):.2f}{star}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > lim * 0.6 else "black")
    ax.set_xticks(range(lor.shape[1]), lor.columns, rotation=45, ha="right")
    ax.set_yticks(range(lor.shape[0]), [f.removeprefix("f_") for f in lor.index], fontsize=8)
    fig.colorbar(im, ax=ax, label="log odds ratio (cell text = odds ratio)", shrink=0.6)
    ax.set_title("RQ3: adoption odds ratios (mixed model; * q<.05, ** q<.01, *** q<.001)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT,
                    help="repo x category 0/1 matrix (default: TF-IDF labels)")
    ap.add_argument("--min-adopters", type=int, default=100)
    ap.add_argument("--min-prev", type=float, default=0.01, help="drop binary features rarer than this")
    ap.add_argument("--max-corr", type=float, default=0.8)
    ap.add_argument("--min-lang-repos", type=int, default=200,
                    help="languages with fewer repos are pooled into 'other'")
    ap.add_argument("--categories", default="", help="comma list; default = all with enough adopters")
    a = ap.parse_args()

    d, cats = load(paths.find(a.labels))
    lang, lang_cols = primary_language(d, a.min_lang_repos)
    owner = d["repository"].str.split("/").str[0]
    X, info, dropped = build_X(d, lang_cols, a.min_prev, a.max_corr)
    n_any = int((d[cats].sum(axis=1) > 0).sum())
    print(f"{len(d):,} repos ({n_any:,} with any security action), {X.shape[1]} features, "
          f"{lang.nunique()} language groups, {owner.nunique():,} owners")
    if len(dropped):
        print("dropped:\n" + dropped.to_string(index=False))
    if info["vif"].max() > 5:
        print("VIF > 5:\n" + info[info["vif"] > 5].to_string(index=False))

    if a.categories:
        cats = [c.strip() for c in a.categories.split(",")]
    rows, summ, res = [], [], {}
    for c in cats:
        y = d[c].astype(int)
        if y.sum() < a.min_adopters:
            print(f"skip {c}: {y.sum()} adopters < {a.min_adopters}")
            continue
        print(f"fitting {c} ({y.sum():,} adopters) ...", flush=True)
        mixed, lang_sd, re = fit_mixed(y, X, lang)
        glm, auc = fit_glm_clustered(y, X, lang, owner)
        res[c] = re
        for name, t in (("mixed", mixed), ("glm_owner_cluster", glm)):
            rows.append(t.assign(category=c, model=name))
        icc = lang_sd ** 2 / (lang_sd ** 2 + np.pi ** 2 / 3)
        summ.append({"category": c, "n": len(y), "adopters": int(y.sum()),
                     "lang_random_sd": round(lang_sd, 3), "lang_icc": round(icc, 3),
                     "glm_auc_in_sample": round(auc, 3)})

    t = pd.concat(rows, ignore_index=True)
    t["odds_ratio"] = np.exp(t["coef"])
    t["ci_low"] = np.exp(t["coef"] - 1.96 * t["se"])
    t["ci_high"] = np.exp(t["coef"] + 1.96 * t["se"])
    t["q"] = np.nan
    for m in t["model"].unique():
        k = (t["model"] == m) & (t["feature"] != "const")
        t.loc[k, "q"] = multipletests(t.loc[k, "p"], method="fdr_bh")[1]
    # do the two models agree? (same sign and both q<.05, or both not significant)
    w = t.pivot_table(index=["category", "feature"], columns="model", values=["coef", "q"])
    agree = ((np.sign(w["coef"]["mixed"]) == np.sign(w["coef"]["glm_owner_cluster"])) &
             ((w["q"]["mixed"] < .05) == (w["q"]["glm_owner_cluster"] < .05)))
    t = t.merge(agree.rename("models_agree").reset_index(), on=["category", "feature"], how="left")
    cols = ["category", "model", "feature", "odds_ratio", "ci_low", "ci_high", "coef", "se", "z",
            "p", "q", "models_agree"]
    t = t[cols].sort_values(["category", "model", "p"])
    t.to_csv(paths.rq3_result("odds_ratios.csv"), index=False, float_format="%.4g")
    s = pd.DataFrame(summ)
    s.to_csv(paths.rq3_result("model_summary.csv"), index=False)
    info.to_csv(paths.rq3_result("features_used.csv"), index=False, float_format="%.4g")
    dropped.to_csv(paths.rq3_result("dropped_features.csv"), index=False)
    pd.DataFrame(res).round(3).to_csv(paths.rq3_result("language_random_effects.csv"))
    heatmap(t, paths.rq3_result("odds_ratio_heatmap.png"))

    print("\n" + s.to_string(index=False))
    m = t[(t["model"] == "mixed") & (t["feature"] != "const") & (t["q"] < .05)]
    print("\nStrongest associations per category (mixed model, q<.05, top 5 by |log OR|):")
    for c, g in m.groupby("category"):
        g = g.reindex(g["coef"].abs().sort_values(ascending=False).index).head(5)
        print(f"  {c:20s} " + ", ".join(f"{r.feature[2:]} {r.odds_ratio:.2f}" for r in g.itertuples()))
    agree_rate = t.loc[(t["model"] == "mixed") & (t["feature"] != "const"), "models_agree"].mean()
    print(f"\nmixed vs owner-clustered GLM agree on {agree_rate:.0%} of category x feature tests")
    print("\nCaveats: non-adopters are subsampled (intercepts biased, odds ratios not); snapshot is "
          "before the first security action of any kind; associations, not causes.")
    print(f"outputs in {paths.RESULTS_RQ3_DIR}")


if __name__ == "__main__":
    main()
