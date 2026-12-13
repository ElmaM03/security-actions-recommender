"""
train_cardoen_without.py: train a model that has NEVER seen one (or more) specific repos, for a fair backtest
of exactly those repos (leave-one-out). Same features, categories and settings as train_cardoen_model.py.

Run:    python train_cardoen_without.py python-attrs/attrs
        python recommend_metadata.py python-attrs/attrs --before-adoption --bundle model_without.joblib 2>/dev/null

Several repos at once:  python train_cardoen_without.py python-attrs/attrs reconurge/flowsint
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument("repos", nargs="+", help="repos to leave out of training (owner/name)")
p.add_argument("--features", default=paths.REPO_FEATURES)
p.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX)
p.add_argument("--min-pos", type=int, default=100)
p.add_argument("--exclude", default="credential_auth")
p.add_argument("--k-neighbors", type=int, default=50)
p.add_argument("--out", default=paths.MODEL_WITHOUT)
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

leave_out = {r.lower() for r in args.repos}
mask = df["repository"].str.lower().isin(leave_out)
found = set(df.loc[mask, "repository"].str.lower())
for r in sorted(leave_out - found):
    print(f"Note: {r} is not in the training data anyway (nothing to leave out).")
train = df[~mask]
print(f"Training on {len(train):,} repos, leaving out {int(mask.sum())}: {', '.join(sorted(found)) or '-'}")

X = train[fcols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(float)
Y = train[cats].to_numpy(int)
logx = np.sign(X) * np.log1p(np.abs(X))
scaler = StandardScaler().fit(logx)
Z = np.clip(np.nan_to_num(scaler.transform(logx)), -5, 5)

joblib.dump({
    "feature_cols": fcols, "categories": cats, "prevalence": Y.mean(axis=0),
    "gbm": {c: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                              early_stopping=True, random_state=42).fit(X, Y[:, j])
            for j, c in enumerate(cats)},
    "scaler": scaler, "knn_log_transform": True,
    "knn": NearestNeighbors(n_neighbors=args.k_neighbors, metric="cosine").fit(Z),
    "knn_labels": Y, "knn_repos": train["repository"].tolist(),
    "left_out": sorted(found),
}, args.out)
print(f"Saved {args.out}. Fair backtest:\n  python recommend_metadata.py {args.repos[0]} --before-adoption --bundle {args.out} 2>/dev/null")
