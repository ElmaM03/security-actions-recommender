"""
train_cardoen_model.py: train and evaluate the recommender.

Task: given a repo's features, rank security CATEGORIES (secret scanning, SAST, dependency
scanning, ...) by how likely the repo is to need/use them. recommend_metadata.py then picks the best
concrete action inside each category.

Models compared (the comparison answers "are tailored recommendations better than generic?"):
  popularity  - same ranking for every repo (generic baseline)
  knn         - "repos like yours use X": average labels of the 50 most similar repos
  gbm         - gradient-boosted trees, one classifier per category

Metrics (on test repos that use at least one category): precision@k, recall@k, hit@k, MRR,
plus per-category ROC-AUC and average precision.

Input:  repo_features.jsonl (fetch_repo_features.py), repo_category_matrix.csv (build_usage_table.py)
Output: model.joblib, results_overall.csv, results_per_category.csv

Run:    python -m pip install pandas scikit-learn joblib
        python train_cardoen_model.py            (random 80/20 split)
        python train_cardoen_model.py --time-split   (train on older snapshots, test on newer)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument("--features", default=paths.REPO_FEATURES)
p.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX)
p.add_argument("--min-pos", type=int, default=100,
               help="drop categories with fewer positive repos (too rare to learn; handle them with rules)")
p.add_argument("--time-split", action="store_true")
p.add_argument("--k-neighbors", type=int, default=50)
p.add_argument("--exclude", default="credential_auth",
               help="comma-separated categories not to recommend (default: credential_auth = deployment plumbing)")
args = p.parse_args()

feat = pd.read_json(args.features, lines=True)
if "error" in feat:
    feat = feat[feat["error"].isna()]
labels = pd.read_csv(args.labels)
df = feat.merge(labels, on="repository", how="inner")
excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
cats = [c for c in labels.columns
        if c != "repository" and c not in excluded and df[c].sum() >= args.min_pos]
fcols = sorted(c for c in feat.columns if c.startswith("f_"))
print(f"{len(df):,} repos, {len(fcols)} features, {len(cats)} categories: {cats}")

dropped = [c for c in labels.columns if c != "repository" and c not in excluded and c not in cats]
if dropped:
    print(f"Too rare to model (< {args.min_pos} repos), use rules instead: {dropped}")

# sanity check: adopters and non-adopters should be observed at similar points in time
snap = pd.to_datetime(df["snapshot_date"], utc=True)
pos_any = df[cats].sum(axis=1) > 0
print(f"Median snapshot date: adopters {snap[pos_any].median().date()}, "
      f"non-adopters {snap[~pos_any].median().date()}")
if "used_cutoff" in df and (~df.loc[~pos_any, "used_cutoff"].astype(bool)).mean() > 0.5:
    print("WARNING: most non-adopters were profiled at today's HEAD, not at a historical snapshot.\n"
          "         Run pick_negative_cutoffs.py and re-fetch them (see instructions).")

X = df[fcols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
Y = df[cats].to_numpy(int)

if args.time_split:
    order = pd.to_datetime(df["snapshot_date"], utc=True).rank(method="first").to_numpy()
    test = order > np.quantile(order, 0.8)
    tr_idx, te_idx = np.where(~test)[0], np.where(test)[0]
else:
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
Xtr, Xte, Ytr, Yte = X[tr_idx], X[te_idx], Y[tr_idx], Y[te_idx]
print(f"train {len(tr_idx):,} / test {len(te_idx):,} "
      f"(test repos using >=1 category: {int((Yte.sum(axis=1) > 0).sum()):,})")
if (Yte.sum(axis=1) > 0).sum() == 0:
    raise SystemExit("The test set has no repos that use a security category, so nothing can be evaluated.\n"
                     "With --time-split this means adopters and non-adopters were snapshotted at different times:\n"
                     "run pick_negative_cutoffs.py and re-fetch the non-adopters first.")

# ---------------- models ----------------
scores = {}
prev = Ytr.mean(axis=0)
scores["popularity"] = np.tile(prev, (len(te_idx), 1))

def knn_space(A, scaler):
    """log-compress big counts, standardise, clip outliers -> stable distances"""
    Z = scaler.transform(np.sign(A) * np.log1p(np.abs(A)))
    return np.clip(np.nan_to_num(Z), -5, 5)

scaler = StandardScaler().fit(np.sign(Xtr) * np.log1p(np.abs(Xtr)))
knn = NearestNeighbors(n_neighbors=args.k_neighbors, metric="cosine").fit(knn_space(Xtr, scaler))
_, nb = knn.kneighbors(knn_space(Xte, scaler))
scores["knn"] = Ytr[nb].mean(axis=1)

gbms, gbm_scores = {}, np.zeros(Yte.shape)
for j, c in enumerate(cats):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                       early_stopping=True, random_state=42)
    m.fit(Xtr, Ytr[:, j])
    gbms[c] = m
    gbm_scores[:, j] = m.predict_proba(Xte)[:, 1]
scores["gbm"] = gbm_scores

# ---------------- evaluation ----------------
def ranking_metrics(S, Y, ks=(1, 3, 5)):
    rows = Y.sum(axis=1) > 0                 # only repos that use at least one category
    S, Y = S[rows], Y[rows]
    if len(Y) == 0:
        return {"n_eval_repos": 0}
    order = np.argsort(-S, axis=1)
    rel = np.take_along_axis(Y, order, axis=1)
    out = {"n_eval_repos": int(rows.sum())}
    for k in ks:
        top = rel[:, :k]
        out[f"precision@{k}"] = top.sum(1).mean() / k
        out[f"recall@{k}"] = (top.sum(1) / Y.sum(1)).mean()
        out[f"hit@{k}"] = (top.sum(1) > 0).mean()
    first = np.argmax(rel, axis=1)
    out["MRR"] = (1.0 / (first + 1)).mean()
    return out

overall = pd.DataFrame({name: ranking_metrics(S, Yte) for name, S in scores.items()}).T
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

pd.set_option("display.width", 160)
print("\n=== Ranking quality (higher is better) ===")
print(overall.round(3).to_string())
print("\n=== Per category (AUC 0.5 = random; AP compare against train_prevalence) ===")
print(per_cat.to_string(index=False))
overall.round(4).to_csv(paths.RESULTS_OVERALL)
per_cat.to_csv(paths.RESULTS_PER_CATEGORY, index=False)

# ---------------- save the train-split model + the held-out test repos ----------------
# (for fair backtests in recommend_metadata.py --before-adoption: these repos were never seen in training)
joblib.dump({
    "feature_cols": fcols, "categories": cats, "prevalence": prev, "gbm": gbms,
    "scaler": scaler, "knn": knn, "knn_labels": Ytr,
    "knn_repos": df["repository"].iloc[tr_idx].tolist(), "knn_log_transform": True,
}, paths.MODEL_TRAIN_ONLY)
test_df = df.iloc[te_idx][["repository"] + cats].copy()
test_df["adopted_categories"] = [";".join(c for c in cats if r[c]) for _, r in test_df.iterrows()]
test_df[["repository", "adopted_categories"]].to_csv(paths.TEST_REPOS, index=False)

# ---------------- refit on all data and save ----------------
scaler_all = StandardScaler().fit(np.sign(X) * np.log1p(np.abs(X)))
bundle = {
    "feature_cols": fcols, "categories": cats, "prevalence": Y.mean(axis=0),
    "gbm": {c: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              early_stopping=True, random_state=42).fit(X, Y[:, j])
            for j, c in enumerate(cats)},
    "scaler": scaler_all,
    "knn": NearestNeighbors(n_neighbors=args.k_neighbors, metric="cosine").fit(knn_space(X, scaler_all)),
    "knn_log_transform": True,
    "knn_labels": Y, "knn_repos": df["repository"].tolist(),
}
joblib.dump(bundle, paths.MODEL)
print("\nSaved model.joblib (all data), model_train_only.joblib + test_repos.csv (for backtests),\n"
      "      results_overall.csv, results_per_category.csv")