#!/usr/bin/env python3
"""
train_combined_model.py - Stage 1 training on Cardoen + dependents, with the planned additions.

Task (same as train_cardoen_model.py): given a repo's features at its pre-adoption snapshot, rank security
CATEGORIES by how likely the repo is to adopt them.

Data
  cardoen : repo_features.jsonl + repo_category_matrix.csv              (adopters + non-adopters)
  deps    : deps_repo_features_strict.jsonl + deps_usage_events.csv     (adopters only, option A)
  -> one table, a `source` column, duplicates resolved in favour of Cardoen

Splits (--split)
  owner   (default) all repos of one owner on the same side -> no template leakage (11notes/docker-*)
  random  plain 80/20, comparable with train_cardoen_model.py
  time    oldest 80% of snapshots train, newest 20% test

Models
  popularity   same ranking for everyone
  knn          CrossRec-style: labels of the 50 most similar repos
  logreg       logistic regression per category                    (addition 1)
  gbm          gradient boosting per category (train_cardoen_model.py model)
  gbm_chain    classifier chain over categories -> co-occurrence    (addition 3)
  lambdamart   one LightGBM ranker over (repo, category) pairs      (addition 2, needs lightgbm)
  gbm_cal      gbm + isotonic calibration                           (addition 5)

Outputs
  results_overall_combined.csv       model x eval set (all / cardoen / deps)
  results_per_category_combined.csv  per-category AUC / AP
  results_calibration.csv            Brier score + reliability bins, gbm vs gbm_cal
  results_significance.csv           Wilcoxon signed-rank on per-repo reciprocal rank
  model_combined_train_only.joblib, test_repos_combined.csv  (fair backtests)
  model_combined.joblib              refit on all data (same keys as model.joblib + calibrators)

Run
  python -m pip install lightgbm scipy          # once; lambdamart is skipped without lightgbm
  python train_combined_model.py                   # owner split, both sources
  python train_combined_model.py --split random
  python train_combined_model.py --split time
  python train_combined_model.py --sources cardoen # Cardoen only, for comparison with train_cardoen_model.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, warnings
import numpy as np, pandas as pd, joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.multioutput import ClassifierChain
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
# macOS Accelerate prints harmless matmul warnings (same as train_cardoen_model.py); hide them
warnings.filterwarnings("ignore", message=".*encountered in matmul")
p = argparse.ArgumentParser()
p.add_argument("--sources", default="cardoen,deps")
p.add_argument("--split", choices=["owner", "random", "time"], default="owner")
p.add_argument("--min-pos", type=int, default=100)
p.add_argument("--k-neighbors", type=int, default=50)
p.add_argument("--exclude", default="credential_auth")
p.add_argument("--no-lambdamart", action="store_true")
p.add_argument("--no-calibration", action="store_true")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--drop-features", default="",
               help="comma-separated f_ features to leave out, e.g. f_log_stars,f_log_forks,f_log_contributors "
                    "(popularity features that also reveal the data source: dependents repos are much smaller)")
p.add_argument("--cardoen-labels", default=paths.REPO_CATEGORY_MATRIX,
               help="Cardoen repo x category labels (use repo_category_matrix_setfit.csv after setfit_categorizer.py)")
p.add_argument("--deps-events", default=paths.DEPS_USAGE_EVENTS,
               help="dependents labels (use deps_usage_events_setfit.csv after setfit_categorizer.py)")
p.add_argument("--pu-level", type=int, default=0,
               help="PU correction: a non-adopter at this need level or higher (need_scores.py) is "
                    "treated as UNLABELED (weight 0) for that category, not as a negative. 3 = scanner-confirmed")
p.add_argument("--pu-score", type=float, default=0.0,
               help="PU correction by need score instead: non-adopters with need_<c> >= this are unlabeled")
args = p.parse_args()
args.cardoen_labels, args.deps_events = paths.find(args.cardoen_labels), paths.find(args.deps_events)
SRC = {s.strip() for s in args.sources.split(",")}
excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}


# =============================================================== data
def load_cardoen():
    f = pd.read_json(paths.REPO_FEATURES, lines=True)
    if "error" in f:
        f = f[f["error"].isna()]
    lab = pd.read_csv(args.cardoen_labels)
    d = f.merge(lab, on="repository", how="inner")
    d["source"] = "cardoen"
    return d, [c for c in lab.columns if c != "repository"]


def load_deps(all_cats):
    f = pd.read_json(paths.DEPS_REPO_FEATURES_STRICT, lines=True)
    ev = pd.read_csv(args.deps_events)
    ev = ev[ev["repository"].isin(f["repository"])]
    lab = pd.DataFrame(0, index=sorted(f["repository"]), columns=all_cats)
    for repo, cs in zip(ev["repository"], ev["categories"].fillna("")):
        for c in str(cs).split(";"):
            if c in lab.columns:
                lab.at[repo, c] = 1
    lab = lab.rename_axis("repository").reset_index()
    d = f.merge(lab, on="repository", how="inner")
    d["source"] = "deps"
    return d


parts, label_cols = [], None
card, label_cols = load_cardoen()
if "cardoen" in SRC:
    parts.append(card)
if "deps" in SRC:
    parts.append(load_deps(label_cols))
df = pd.concat(parts, ignore_index=True, sort=False)
df["repository_l"] = df["repository"].str.lower()
df = df.drop_duplicates("repository_l", keep="first").reset_index(drop=True)   # Cardoen first
df["owner"] = df["repository_l"].str.split("/").str[0]
if "f_age_days_at_snapshot" in df:
    df["f_age_days_at_snapshot"] = df["f_age_days_at_snapshot"].clip(lower=0)
if "f_is_fork" in df:
    df = df[df["f_is_fork"].fillna(0) != 1].reset_index(drop=True)

dropped_f = {c.strip() for c in args.drop_features.split(",") if c.strip()}
fcols = sorted(c for c in df.columns if c.startswith("f_") and c not in dropped_f)
if dropped_f:
    print(f"left out features: {sorted(dropped_f)}")
df[label_cols] = df[label_cols].fillna(0).astype(int)
cats = [c for c in label_cols if c not in excluded and df[c].sum() >= args.min_pos]
rare = [c for c in label_cols if c not in excluded and c not in cats]
X = df[fcols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
Y = df[cats].to_numpy(int)
src = df["source"].to_numpy()
print(f"{len(df):,} repos ({(src == 'cardoen').sum():,} cardoen, {(src == 'deps').sum():,} deps), "
      f"{len(fcols)} features, {len(cats)} categories")
print(f"categories: {cats}")
if rare:
    print(f"too rare to model (< {args.min_pos}), use rules: {rare}")

# =============================================================== split
idx = np.arange(len(df))
if args.split == "owner":
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    tr_idx, te_idx = next(gss.split(idx, groups=df["owner"]))
elif args.split == "time":
    order = pd.to_datetime(df["snapshot_date"], utc=True).rank(method="first").to_numpy()
    test = order > np.quantile(order, 0.8)
    tr_idx, te_idx = np.where(~test)[0], np.where(test)[0]
else:
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=args.seed)
Xtr, Xte, Ytr, Yte = X[tr_idx], X[te_idx], Y[tr_idx], Y[te_idx]

# ---- PU correction: per-category sample weights (1 = use, 0 = unlabeled) ----
W = np.ones(Ytr.shape)
if args.pu_level or args.pu_score:
    ns = pd.read_csv(paths.NEED_SCORES).set_index("repository")
    repos_tr = df["repository"].iloc[tr_idx].to_numpy()
    for j, c in enumerate(cats):
        if f"level_{c}" not in ns:
            continue
        lv = ns[f"level_{c}"].reindex(repos_tr).fillna(0).to_numpy()
        sc = ns[f"need_{c}"].reindex(repos_tr).fillna(0).to_numpy()
        flag = np.zeros(len(repos_tr), bool)
        if args.pu_level:
            flag |= lv >= args.pu_level
        if args.pu_score:
            flag |= sc >= args.pu_score
        W[(Ytr[:, j] == 0) & flag, j] = 0
    print(f"PU correction: {int((W == 0).sum()):,} (repo, category) negatives treated as unlabeled "
          + str({c: int((W[:, j] == 0).sum()) for j, c in enumerate(cats) if (W[:, j] == 0).any()}))
print(f"split={args.split}: train {len(tr_idx):,} / test {len(te_idx):,} "
      f"(test adopters: {int((Yte.sum(1) > 0).sum()):,}; "
      f"owners shared train/test: {len(set(df.owner.iloc[tr_idx]) & set(df.owner.iloc[te_idx]))})")


def logspace(A):
    return np.sign(A) * np.log1p(np.abs(A))


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          early_stopping=True, random_state=args.seed)


# =============================================================== models
scores = {}
prev = Ytr.mean(0)
scores["popularity"] = np.tile(prev, (len(te_idx), 1))

scaler = StandardScaler().fit(logspace(Xtr))
Z = lambda A: np.clip(np.nan_to_num(scaler.transform(logspace(A))), -5, 5)
knn = NearestNeighbors(n_neighbors=args.k_neighbors, metric="cosine").fit(Z(Xtr))
_, nb = knn.kneighbors(Z(Xte))
scores["knn"] = Ytr[nb].mean(1)
print("trained: popularity, knn")

lr = np.zeros(Yte.shape)
for j in range(len(cats)):
    m = LogisticRegression(max_iter=3000, C=1.0)
    m.fit(Z(Xtr), Ytr[:, j], sample_weight=W[:, j])
    lr[:, j] = m.predict_proba(Z(Xte))[:, 1]
scores["logreg"] = lr
print("trained: logreg")

gbms, g = {}, np.zeros(Yte.shape)
for j, c in enumerate(cats):
    gbms[c] = gbm().fit(Xtr, Ytr[:, j], sample_weight=W[:, j])
    g[:, j] = gbms[c].predict_proba(Xte)[:, 1]
scores["gbm"] = g
print("trained: gbm")

order = list(np.argsort(-prev))          # most common category first in the chain
chain = ClassifierChain(gbm(), order=order, random_state=args.seed).fit(Xtr, Ytr)
scores["gbm_chain"] = chain.predict_proba(Xte)
print("trained: gbm_chain")


def pair_matrix(A):
    """(repo, category) rows: repo features + one-hot category + category prevalence"""
    n, k = len(A), len(cats)
    rep = np.repeat(A, k, axis=0)
    onehot = np.tile(np.eye(k), (n, 1))
    pv = np.tile(prev, n)[:, None]
    return np.hstack([rep, onehot, pv])


if not args.no_lambdamart:
    try:
        from lightgbm import LGBMRanker
        q = Ytr.sum(1) > 0                   # queries with no positive teach a ranker nothing
        ranker = LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05,
                            num_leaves=31, random_state=args.seed, verbose=-1)
        ranker.fit(pair_matrix(Xtr[q]), Ytr[q].reshape(-1), group=[len(cats)] * int(q.sum()))
        scores["lambdamart"] = ranker.predict(pair_matrix(Xte)).reshape(len(te_idx), len(cats))
        print("trained: lambdamart")
    except (ImportError, OSError) as e:
        print("skipped lambdamart: LightGBM could not load "
              f"({type(e).__name__}). On macOS run:  brew install libomp")

calib = {}
if not args.no_calibration:
    gc = np.zeros(Yte.shape)
    for j, c in enumerate(cats):
        calib[c] = CalibratedClassifierCV(gbm(), method="isotonic", cv=3).fit(
            Xtr, Ytr[:, j], sample_weight=W[:, j])
        gc[:, j] = calib[c].predict_proba(Xte)[:, 1]
    scores["gbm_cal"] = gc
    print("trained: gbm_cal")


# =============================================================== evaluation
def per_repo(S, Yv):
    order = np.argsort(-S, axis=1)
    rel = np.take_along_axis(Yv, order, axis=1)
    return rel


def ranking_metrics(S, Yv, ks=(1, 3, 5)):
    keep = Yv.sum(1) > 0
    S, Yv = S[keep], Yv[keep]
    if len(Yv) == 0:
        return {"n_eval_repos": 0}
    rel = per_repo(S, Yv)
    out = {"n_eval_repos": int(keep.sum())}
    disc = 1 / np.log2(np.arange(2, rel.shape[1] + 2))
    for k in ks:
        top = rel[:, :k]
        out[f"precision@{k}"] = top.sum(1).mean() / k
        out[f"recall@{k}"] = (top.sum(1) / Yv.sum(1)).mean()
        out[f"hit@{k}"] = (top.sum(1) > 0).mean()
        ideal = np.array([disc[:min(int(n), k)].sum() for n in Yv.sum(1)])
        out[f"nDCG@{k}"] = ((top * disc[:k]).sum(1) / ideal).mean()
    out["MRR"] = (1 / (np.argmax(rel, 1) + 1)).mean()
    return out


def rr(S, Yv):
    keep = Yv.sum(1) > 0
    return 1 / (np.argmax(per_repo(S[keep], Yv[keep]), 1) + 1)


src_te = src[te_idx]
rows = []
for name, S in scores.items():
    for ev in ["all", "cardoen", "deps"]:
        m = np.ones(len(te_idx), bool) if ev == "all" else src_te == ev
        if m.sum() == 0:
            continue
        rows.append({"model": name, "eval_set": ev, **ranking_metrics(S[m], Yte[m])})
overall = pd.DataFrame(rows)

per_cat = []
for j, c in enumerate(cats):
    row = {"category": c, "train_prevalence": round(prev[j], 3), "test_positives": int(Yte[:, j].sum())}
    if 0 < Yte[:, j].sum() < len(Yte):
        for name, S in scores.items():
            if name == "popularity":
                continue
            row[f"{name}_auc"] = round(roc_auc_score(Yte[:, j], S[:, j]), 3)
            row[f"{name}_ap"] = round(average_precision_score(Yte[:, j], S[:, j]), 3)
    per_cat.append(row)
per_cat = pd.DataFrame(per_cat)

sig = []
try:
    from scipy.stats import wilcoxon
    base = rr(scores["gbm"], Yte)
    for name in scores:
        if name == "gbm":
            continue
        other = rr(scores[name], Yte)
        diff = base - other
        pval = wilcoxon(base, other).pvalue if np.any(diff != 0) else 1.0
        sig.append({"comparison": f"gbm vs {name}", "mean_rr_gbm": base.mean(),
                    "mean_rr_other": other.mean(), "p_value": pval})
except ImportError:
    print("skipped significance tests (pip install scipy)")
sig = pd.DataFrame(sig)

cal_rows = []
for name in ["gbm", "gbm_cal"]:
    if name not in scores:
        continue
    S = scores[name]
    cal_rows.append({"model": name, "bin": "ALL", "brier": brier_score_loss(Yte.ravel(), S.ravel())})
    bins = np.clip((S.ravel() * 10).astype(int), 0, 9)
    for b in range(10):
        m = bins == b
        if m.sum():
            cal_rows.append({"model": name, "bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": int(m.sum()),
                             "mean_predicted": S.ravel()[m].mean(), "observed_rate": Yte.ravel()[m].mean()})
cal = pd.DataFrame(cal_rows)

pd.set_option("display.width", 200)
show = ["model", "eval_set", "n_eval_repos", "hit@1", "recall@3", "nDCG@3", "MRR"]
print("\n=== Ranking quality (higher is better) ===")
print(overall[show].round(3).to_string(index=False))
print("\n=== Per category ===")
print(per_cat[[c for c in per_cat.columns if c.endswith("_auc") or c in
               ("category", "train_prevalence", "test_positives")]].to_string(index=False))
if len(sig):
    print("\n=== Wilcoxon signed-rank on per-repo reciprocal rank ===")
    print(sig.round(4).to_string(index=False))
if len(cal):
    print("\n=== Calibration (Brier, lower is better) ===")
    print(cal[cal.bin == "ALL"][["model", "brier"]].round(4).to_string(index=False))

overall.round(4).to_csv(paths.RESULTS_OVERALL_COMBINED, index=False)
per_cat.to_csv(paths.RESULTS_PER_CATEGORY_COMBINED, index=False)
cal.to_csv(paths.RESULTS_CALIBRATION, index=False)
sig.to_csv(paths.RESULTS_SIGNIFICANCE, index=False)

# =============================================================== save
common = {"feature_cols": fcols, "categories": cats, "knn_log_transform": True}
joblib.dump({**common, "prevalence": prev, "gbm": gbms, "calibrators": calib, "scaler": scaler,
             "knn": knn, "knn_labels": Ytr, "knn_repos": df["repository"].iloc[tr_idx].tolist(),
             "split": args.split}, paths.MODEL_COMBINED_TRAIN_ONLY)
t = df.iloc[te_idx][["repository", "source"] + cats].copy()
t["adopted_categories"] = [";".join(c for c in cats if r[c]) for _, r in t.iterrows()]
t[["repository", "source", "adopted_categories"]].to_csv(paths.TEST_REPOS_COMBINED, index=False)

scaler_all = StandardScaler().fit(logspace(X))
Zall = np.clip(np.nan_to_num(scaler_all.transform(logspace(X))), -5, 5)
bundle = {**common, "prevalence": Y.mean(0),
          "gbm": {c: gbm().fit(X, Y[:, j]) for j, c in enumerate(cats)},
          "calibrators": ({} if args.no_calibration else
                          {c: CalibratedClassifierCV(gbm(), method="isotonic", cv=3).fit(X, Y[:, j])
                           for j, c in enumerate(cats)}),
          "scaler": scaler_all,
          "knn": NearestNeighbors(n_neighbors=args.k_neighbors, metric="cosine").fit(Zall),
          "knn_labels": Y, "knn_repos": df["repository"].tolist()}
joblib.dump(bundle, paths.MODEL_COMBINED)
print("\nSaved model_combined.joblib, model_combined_train_only.joblib, test_repos_combined.csv\n"
      "      results_overall_combined.csv, results_per_category_combined.csv,\n"
      "      results_calibration.csv, results_significance.csv")