"""
baselines.py: baselines for the code model. How far do simple methods get with the run_detectors.py findings and
the embed_files.py file vectors, before we build the transformer?

Rows    : use_main from 17c (Cardoen adopters = 1, non-adopters = 0, snapshot = parent of the cutoff).
Targets : "adopts anything" (adoption) and one 0/1 target per security category (multi-label):
            core      sast, dependency_scanning, provenance_signing, workflow_hardening,
                      dependency_updates, container_scanning
            low-data  secret_scanning, sbom_license        (reported, but n is small)
          iac_scanning is rule-based (checkov), credential_auth / malware / dast are dropped.
          Labels: repo_category_matrix_setfit.csv (TF-IDF + keywords categoriser).

Inputs per snapshot
  emb   embed_files.py file vectors, mean-pooled: all files, tier-0 files (structure), tier-1 files (source)
  tab   structure (file counts / lines per kind, languages, depth; from fetch_snapshots.py's file list)
        + detectors (findings per tool and severity, distinct rules, top zizmor rules, top semgrep
        CWEs, vulnerable packages; a tool that failed is NaN, a tool with nothing to scan is 0)
  No stars, forks or dates (date_only is a control that should stay near AUC 0.5).
  meta  the metadata model's 58 features (fetch_repo_features.py / fetch_deps_features.py), fetched at the
        same snapshot commit. Only used by gbm_meta and gbm_meta_snap, to compare the two models fairly.

Models
  popularity      same ranking for every repo (how often each category is adopted in training)
  date_only       GBM on the snapshot date (control for the date shortcut)
  rules           detectors -> categories by hand (semgrep->sast, osv->dependency_*, sbom,
                  hadolint->container, zizmor->workflow_hardening, gitleaks->secret)
  likeness_train  mean cosine to the 10 most similar TRAINING repos that adopted the category
  likeness_ref    the same against the reference dependents (use_reference; other owners only)
  lr_emb          logistic regression on the pooled vectors
  gbm_tab         gradient boosting on structure + detectors
  gbm_emb         gradient boosting on the pooled vectors (PCA to 64 dims, fitted per fold)
  gbm_all         gradient boosting on both
  lr_all          logistic regression on both
  gbm_meta        gradient boosting on the metadata model's 58 features (the earlier recommender, retrained
                  on these rows and folds). Stars, forks, contributors, releases, topics and languages are
                  values from the fetch date, not the snapshot date, so they can leak the future.
  gbm_meta_snap   the same without those current-value features: only what the snapshot itself shows
                  (root files, ecosystems, workflows and their triggers, pinning, age at snapshot, fork)

Splits (no owner is ever in both train and test)
  owner     5-fold cross-validation grouped by owner, stratified by adoption
  temporal  newest 20% of snapshots = test, older = train (test owners removed from train)
Settings
  main            train on Cardoen rows only
  main+deps       also train on the date-matched dependents (use_ablation, weighted by date_weight), for the
                  category targets only: they are all adopters, so the adoption target stays Cardoen-only
                  (as in train_transformer.py --with-deps); none dated in the backtest/temporal test period;
                  evaluation is always on Cardoen rows only, so both settings are comparable

Metrics
  adoption        ROC-AUC, PR-AUC
  per category    ROC-AUC, PR-AUC over all test rows (positive = adopted that category)
  ranking         over test adopters with >= 1 head category: MRR, hit@1, hit@3, recall@3
  95% CIs: bootstrap over test rows (owner split only)

Output (results/code_model/baselines/):
  overall.csv         setting, split, model, metric, value, ci_low, ci_high
  per_category.csv    setting, split, model, target, n_pos, roc_auc, pr_auc
  oof.csv.gz          owner-split out-of-fold scores (setting, model, target, score) for later steps
  features.csv        tab features per snapshot (main, ablation and reference rows)
  pooled.npz          pooled vectors per snapshot (keys + [n, 3*dim])

Run:  python src/pipeline/7_code_model/baselines.py                 # everything (~10-20 min on a laptop)
      python src/pipeline/7_code_model/baselines.py --quick         # owner split, main setting only
      python src/pipeline/7_code_model/baselines.py --learning-curve
          # GBM/LR trained on 1,000 / 2,782 / 5,000 / 10,000 / all training rows (3 random owner-grouped
          # subsets each), all scored on the same holdout test and backtest rows
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, code_embed.py, detectors.py)
import paths  # noqa: E402
import code_embed  # noqa: E402
import detectors  # noqa: E402
import argparse
import json
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from code_features import (CORE, HEADS, HOLDOUT_SPLITS, KINDS, LC_SIZES, LOW, RULE_TOOL, SEED,  # noqa: E402,F401
                           TARGETS, _auc, bootstrap, build_features, detector_features, holdout_splits,
                           lc_rows, lc_subsets, load_pooled, load_rows, overall, owner, plot_learning_curve,
                           print_learning_curve, ranking, structure_features, tab_matrix)

MODELS = ["popularity", "date_only", "rules", "likeness_train", "likeness_ref",
          "lr_emb", "gbm_tab", "gbm_emb", "gbm_all", "lr_all", "gbm_meta", "gbm_meta_snap"]

# metadata features measured when they were fetched, not at the snapshot (see repo_features.py)
META_CURRENT = ("f_log_stars", "f_log_forks", "f_log_contributors", "f_n_releases", "f_has_topics", "f_lang_")


def meta_matrix(cs):
    """The metadata model's f_ features for each row, matched on (repository, snapshot_commit).
    Returns (all features, snapshot-time features only, column names of each)."""
    rows = {}
    for f in (paths.REPO_FEATURES, paths.DEPS_REPO_FEATURES_STRICT):
        for line in open(paths.find(f)):
            r = json.loads(line)
            if "error" not in r:
                rows.setdefault((r["repository"], r.get("snapshot_commit")), r)
    keys = list(zip(cs.repository, cs.snapshot_commit.astype(str)))
    df = pd.DataFrame([rows.get(k, {}) for k in keys])
    cols = sorted(c for c in df.columns if c.startswith("f_"))
    snap = [c for c in cols if not c.startswith(META_CURRENT)]
    missing = sum(k not in rows for k in keys)
    if missing:
        print(f"metadata features missing for {missing:,} of {len(keys):,} rows (left as NaN)")
    M = df.reindex(columns=cols).astype(float).values
    return M, M[:, [cols.index(c) for c in snap]], cols, snap


# --------------------------------------------------------------------------- models
def _gbm():
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)


def _lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def fit_score(kind, Xtr, ytr, wtr, Xte):
    if ytr.min() == ytr.max():                       # one class only in training
        return np.full(len(Xte), float(ytr.mean()))
    m = _gbm() if kind == "gbm" else _lr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "gbm":
            m.fit(Xtr, ytr, sample_weight=wtr)
        else:
            m.fit(np.nan_to_num(Xtr), ytr, logisticregression__sample_weight=wtr)
        return m.predict_proba(Xte if kind == "gbm" else np.nan_to_num(Xte))[:, 1]


def likeness(Ete, Epool, pos, same_owner, k=10):
    """Mean cosine of each test repo to its k most similar pool repos with pos == 1."""
    P = Epool[pos]
    if len(P) == 0:
        return np.zeros(len(Ete))
    with np.errstate(all="ignore"):      # numpy 2.0 + macOS Accelerate prints false matmul warnings
        S = Ete @ P.T
    S[same_owner[:, pos]] = -np.inf
    k = min(k, P.shape[0])
    top = -np.partition(-S, k - 1, axis=1)[:, :k]
    top[~np.isfinite(top)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nan_to_num(np.nanmean(top, axis=1))


def rule_scores(raw_te, pop):
    """Hand mapping detector -> category; popularity breaks ties (and is the only signal for
    provenance_signing, which no detector covers)."""
    out = np.zeros((len(raw_te), len(HEADS)))
    for j, h in enumerate(HEADS):
        t = RULE_TOOL.get(h)
        if t:
            ev = raw_te[f"{t}_high"].fillna(0) + 0.5 * raw_te[f"{t}_medium"].fillna(0) \
                + 0.1 * raw_te[f"{t}_n"].fillna(0)
            out[:, j] = np.log1p(ev.values)
            if h == "container_scanning":
                out[:, j] += (raw_te["n_container"].values > 0)
        out[:, j] += 1e-3 * pop[j]
    return out


def run_fold(ctx, tr, te):
    """Scores [len(te), len(TARGETS)] for every model, trained on rows tr, scored on rows te."""
    E, X, Y, W, raw, cs, dim = ctx["E"], ctx["X"], ctx["Y"], ctx["W"], ctx["raw"], ctx["cs"], ctx["dim"]
    ref = ctx["ref_idx"]
    own = cs.owner.values
    want = set(ctx.get("models") or MODELS)            # learning curve: only the learned models
    out = {m: np.zeros((len(te), len(TARGETS))) for m in MODELS}

    tra = adopt_rows(ctx, tr)
    pop = np.array([np.average(Y[tr, 1 + j], weights=W[tr]) for j in range(len(HEADS))])
    pop_adopt = np.average(Y[tra, 0], weights=W[tra])
    out["popularity"][:, 0] = pop_adopt
    out["popularity"][:, 1:] = pop

    if not want & {"likeness_train", "likeness_ref", "rules"}:
        return _learned(ctx, tr, te, out, want)
    Ea = E[:, :dim]                                     # mean of all files: used for likeness
    so_tr = own[te][:, None] == own[tr][None, :]
    so_ref = own[te][:, None] == own[ref][None, :]
    ad = Y[tra, 0] == 1
    so_tra = own[te][:, None] == own[tra][None, :]
    out["likeness_train"][:, 0] = likeness(Ea[te], Ea[tra], ad, so_tra) - likeness(Ea[te], Ea[tra], ~ad, so_tra)
    for j in range(len(HEADS)):
        out["likeness_train"][:, 1 + j] = likeness(Ea[te], Ea[tr], Y[tr, 1 + j] == 1, so_tr)
        out["likeness_ref"][:, 1 + j] = likeness(Ea[te], Ea[ref], Y[ref, 1 + j] == 1, so_ref)
    out["likeness_ref"][:, 0] = out["likeness_ref"][:, 1:].max(1)
    out["rules"][:, 1:] = rule_scores(raw.iloc[te], pop)
    out["rules"][:, 0] = out["rules"][:, 1:].max(1)
    return _learned(ctx, tr, te, out, want)


def _learned(ctx, tr, te, out, want):
    """The fitted models (date_only, lr_*, gbm_*) of run_fold, restricted to `want`."""
    E, X, Y, W = ctx["E"], ctx["X"], ctx["Y"], ctx["W"]
    pca = PCA(64, random_state=SEED).fit(E[tr])
    Ep = pca.transform(E)
    date = ctx["date"][:, None]
    feats = {"date_only": ("gbm", date), "lr_emb": ("lr", E), "gbm_tab": ("gbm", X),
             "gbm_emb": ("gbm", Ep), "gbm_all": ("gbm", np.hstack([Ep, X])),
             "lr_all": ("lr", np.hstack([E, X])),
             "gbm_meta": ("gbm", ctx["M"]), "gbm_meta_snap": ("gbm", ctx["M_snap"])}
    for name, (kind, F) in feats.items():
        if name not in want:
            continue
        for j in range(len(TARGETS)):
            rows = adopt_rows(ctx, tr) if j == 0 else tr
            out[name][:, j] = fit_score(kind, F[rows], Y[rows, j], W[rows], F[te])
    return out


def adopt_rows(ctx, tr):
    """Training rows for the adoption target: Cardoen rows only. The dependents are all adopters, so they
    train the category targets only (as in the transformer's --with-deps); in the main setting tr has none."""
    return tr[ctx["cs"].role.values[tr] != "dep"]


# --------------------------------------------------------------------------- learning curve
LC_MODELS = ["gbm_tab", "gbm_all", "lr_all", "gbm_meta", "gbm_meta_snap"]


def learning_curve(ctx, hs, sizes, repeats, out_dir):
    """Train on owner-grouped random subsets of the holdout training rows; score every subset on the
    same test and backtest rows. Writes learning_curve.csv (+ .png) and prints the mean per size."""
    Y, own = ctx["Y"], ctx["cs"].owner.values
    tr, te = hs["test"][0]
    bt = hs["backtest"][0][1]
    both = np.concatenate([te, bt])
    pop = Y[tr, 1:].mean(0)
    rows, t0 = [], time.time()
    for size, r, sub in lc_subsets(tr, own, sizes, repeats):
        scores = run_fold(ctx, sub, both)
        for split, idx, yt in (("test", slice(0, len(te)), Y[te]), ("backtest", slice(len(te), None), Y[bt])):
            for m in LC_MODELS:
                rows += lc_rows(scores[m][idx], yt, pop, {"size": size, "repeat": r, "n_train": len(sub),
                                                          "n_adopters": int(Y[sub, 0].sum()),
                                                          "split": split, "model": m})
        print(f"  size {size:,} repeat {r + 1}: trained on {len(sub):,} rows "
              f"({int(Y[sub, 0].sum()):,} adopters)  ({time.time() - t0:.0f}s)", flush=True)
    lc = pd.DataFrame(rows)
    lc.to_csv(out_dir / "learning_curve.csv", index=False)
    print_learning_curve(lc, LC_MODELS)
    plot_learning_curve(lc, out_dir / "learning_curve.png", LC_MODELS)
    return lc


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None, help="embed_files.py output (default data/embeddings/codet5p_256)")
    ap.add_argument("--out-dir", default=None, help="default results/code_model/baselines[_holdout]/")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--splits", default="owner,temporal",
                    help="comma list of owner, temporal, holdout (holdout = 70/20/10 train/test/backtest; "
                         "written to results/code_model/bigger_set_take2/baselines/ unless --out-dir is given)")
    ap.add_argument("--quick", action="store_true", help="owner split, main setting only, no CIs")
    ap.add_argument("--learning-curve", action="store_true",
                    help="holdout split only: train the learned models on owner-grouped subsets of the training "
                         "rows (--lc-sizes) and score each on the same test and backtest rows; writes "
                         "results/code_model/bigger_set_take2/learning_curve/")
    ap.add_argument("--lc-sizes", default=LC_SIZES,
                    help="training sizes (rows); the full training set is always added")
    ap.add_argument("--lc-repeats", type=int, default=3, help="random subsets per size (the full size runs once)")
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--min-main", type=int, default=1000, help="stop if fewer main snapshots have vectors")
    args = ap.parse_args()
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    if args.learning_curve:
        args.splits = "holdout"
    out_dir = Path(args.out_dir or paths.code_result(
        "bigger_set_take2/learning_curve" if args.learning_curve else
        "bigger_set_take2/baselines" if "holdout" in args.splits else "baselines"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cs, Y = load_rows(args)
    cs, have, E, dim, raw = build_features(cs, emb_dir)
    Y = Y[have]
    if (cs.role == "main").sum() < args.min_main:
        raise SystemExit(f"Only {(cs.role == 'main').sum()} main snapshots have vectors: let embed_files.py finish first.")
    X = tab_matrix(raw, cs).values.astype(np.float32)
    W = np.where(cs.role == "dep", cs.date_weight.fillna(1.0), 1.0).astype(float)
    date = pd.to_datetime(cs.snapshot_date, utc=True)
    date_num = (date.dt.year + date.dt.dayofyear / 366).values.astype(float)
    M, M_snap, meta_cols, snap_cols = meta_matrix(cs)

    if not args.learning_curve:
        pd.concat([cs[["repository", "cutoff_commit", "role"]], raw], axis=1).to_csv(out_dir / "features.csv",
                                                                                   index=False)
        np.savez_compressed(out_dir / "pooled.npz", repository=cs.repository.values,
                            cutoff_commit=cs.cutoff_commit.values, vectors=E.astype(np.float16))

    main_idx = np.flatnonzero(cs.role == "main")
    dep_idx = np.flatnonzero(cs.role == "dep")
    # every use_reference dependent is a likeness reference, also those that are ablation rows too
    # (same-owner pairs are blocked inside likeness(), so a repo is never compared with itself)
    ref_idx = np.flatnonzero(cs.use_reference == 1)
    Ym = Y[main_idx]
    print(f"rows: main {len(main_idx):,} (adopters {Ym[:, 0].sum():,}), ablation dependents "
          f"{len(dep_idx):,}, reference dependents {len(ref_idx):,}; vectors {E.shape[1]} dims, "
          f"tab {X.shape[1]} cols, metadata {len(meta_cols)} cols ({len(snap_cols)} from the snapshot)")
    print("positives in main:", {h: int(Ym[:, 1 + j].sum()) for j, h in enumerate(HEADS)})

    ctx = {"E": E, "X": X, "Y": Y, "W": W, "raw": raw, "cs": cs, "dim": dim, "ref_idx": ref_idx,
           "date": date_num, "M": M, "M_snap": M_snap}

    # splits as (train, test) index arrays into the full table; train never includes test owners
    own = cs.owner.values
    splits = {}
    wanted = [w.strip() for w in args.splits.split(",")]
    if "owner" in wanted:
        sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
        splits["owner"] = [(main_idx[a], main_idx[b]) for a, b in sgk.split(main_idx, Ym[:, 0], own[main_idx])]
    if "holdout" in wanted:
        hs, thr = holdout_splits(main_idx, Y, own, date_num)
        bt_start = date_num[hs["backtest"][0][1]].min()     # main+deps: no dependent from the backtest period
        splits.update(hs)
        tr, te = hs["test"][0]
        print(f"holdout split: train {len(tr):,}, test {len(te):,}, backtest {len(hs['backtest'][0][1]):,} "
              f"(snapshots from {thr:.2f} on)")
        if args.learning_curve:
            ctx["models"] = LC_MODELS
            learning_curve(ctx, hs, [int(x) for x in args.lc_sizes.split(",")], args.lc_repeats, out_dir)
            print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")
            return
    if "temporal" in wanted and not args.quick:
        thr = np.quantile(date_num[main_idx], 0.8)
        te = main_idx[date_num[main_idx] >= thr]
        tr = main_idx[(date_num[main_idx] < thr) & ~np.isin(own[main_idx], own[te])]
        splits["temporal"] = [(tr, te)]
        print(f"temporal split: test = snapshots from {thr:.2f} on ({len(te):,} rows, "
              f"{Y[te, 0].mean():.0%} adopters), train {len(tr):,}")
    settings = ["main"] if args.quick else ["main", "main+deps"]

    rows_all, rows_cat, oof_rows = [], [], []
    for setting in settings:
        for split, folds in splits.items():
            t0 = time.time()
            S = {m: np.full((len(cs), len(TARGETS)), np.nan) for m in MODELS}
            test_all = []
            for f, (tr, te) in enumerate(folds, 1):
                if setting == "main+deps":
                    d = dep_idx[~np.isin(own[dep_idx], own[te])]
                    if split == "temporal":
                        d = d[date_num[d] < date_num[te].min()]
                    elif split in HOLDOUT_SPLITS:      # the Cardoen training rows all predate the backtest
                        d = d[date_num[d] < bt_start]
                    tr = np.concatenate([tr, d])
                scores = run_fold(ctx, tr, te)
                for m in MODELS:
                    S[m][te] = scores[m]
                test_all.append(te)
                print(f"  [{setting} / {split}] fold {f}/{len(folds)} done ({time.time() - t0:.0f}s)", flush=True)
            te = np.concatenate(test_all)
            pop = Y[main_idx, 1:].mean(0)
            for m in MODELS:
                res = overall(S[m][te], Y[te], pop)
                if m == "popularity":     # constant within a fold: pooled AUC across folds is meaningless
                    res.update(adopt_roc_auc=0.5, adopt_pr_auc=Y[te, 0].mean(), core_macro_roc_auc=0.5)
                ci = (bootstrap(S[m][te], Y[te], pop) if (split in ("owner",) + HOLDOUT_SPLITS
                                                           and not (args.quick or args.no_ci)) else {})
                if m == "popularity":     # no CI for the fixed 0.5 values set above
                    ci = {k: v for k, v in ci.items()
                          if k not in ("adopt_roc_auc", "adopt_pr_auc", "core_macro_roc_auc")}
                for k, v in res.items():
                    lo, hi = ci.get(k, (np.nan, np.nan))
                    rows_all.append({"setting": setting, "split": split, "model": m, "metric": k,
                                     "value": v, "ci_low": lo, "ci_high": hi})
                for j, t in enumerate(TARGETS):
                    y = Y[te, j]
                    const = m == "popularity"
                    rows_cat.append({"setting": setting, "split": split, "model": m, "target": t,
                                     "n_pos": int(y.sum()),
                                     "roc_auc": 0.5 if const else _auc(y, S[m][te, j], roc_auc_score),
                                     "pr_auc": y.mean() if const else
                                     _auc(y, S[m][te, j], average_precision_score)})
                if split in ("owner",) + HOLDOUT_SPLITS:
                    for j, t in enumerate(TARGETS):
                        oof_rows.append(pd.DataFrame({"repository": cs.repository.values[te],
                                                      "cutoff_commit": cs.cutoff_commit.values[te],
                                                      "setting": setting, "model": m, "target": t,
                                                      "y": Y[te, j], "score": S[m][te, j], "split": split}))

    ov = pd.DataFrame(rows_all)
    ov.to_csv(out_dir / "overall.csv", index=False)
    pd.DataFrame(rows_cat).to_csv(out_dir / "per_category.csv", index=False)
    pd.concat(oof_rows).to_csv(out_dir / "oof.csv.gz", index=False)

    pd.set_option("display.width", 160)
    for setting in settings:
        for split in splits:
            t = ov[(ov.setting == setting) & (ov.split == split)].pivot(index="model", columns="metric",
                                                                         values="value")
            cols = ["adopt_roc_auc", "core_macro_roc_auc", "mrr", "hit@1", "hit@3", "recall@3"]
            print(f"\n== {setting} / {split}  (ranking over {int(t['n_ranked'].iloc[0])} adopters)")
            print(t.reindex(MODELS)[cols].round(3).to_string())
    pc = pd.DataFrame(rows_cat)
    first = next(iter(splits))
    pc = pc[(pc.setting == "main") & (pc.split == first)].pivot(index="model", columns="target", values="roc_auc")
    print(f"\n== per-category ROC-AUC (main / {first})")
    print(pc.reindex(MODELS)[TARGETS].round(3).to_string())
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
