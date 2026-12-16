"""
train_transformer.py: hierarchical transformer over the files of a snapshot.

baselines.py showed that averaging all file vectors into one loses detail: gbm_all was barely better than
gbm_tab (findings + structure only). This model keeps every file separate and lets attention decide
which files matter for which category.

Input per snapshot (the same rows, labels and folds as baselines.py, so the numbers compare directly):
  one token per selected file (<= 256, embed_files.py):
      CodeT5+ vector (256)  +  kind, tier, language (one-hot)  +  log lines, depth, chunks
      +  run_detectors.py findings IN THAT FILE (count and severity per tool)
  [TAB]  token: baselines.py's repo-level table (structure + all findings), standardised   (--no-tab drops it)
  [REPO] token: learned; its final state feeds the heads
Model : file MLP -> 2 pre-norm transformer blocks (d=128, 4 heads) -> heads on [REPO]
          adoption + 8 categories (multi-label, BCE with sqrt pos_weight)
          intent (optional, --intent-labels CSV with repository,intent; unlabeled rows are ignored)
Train : AdamW (lr 1e-4, weight decay 0.05, dropout 0.2), file dropout (20% of files hidden per step), early stopping on an owner-grouped 10%
        validation part of the training fold. --seeds N averages N models per fold.
        Defaults were picked on that validation loss (fold 1), never on test scores: with lr 3e-4 and
        dropout 0.1 the model overfit after 2 epochs (best val 0.556); these settings reach 0.548.
Splits: baselines.py's owner 5-fold and temporal split (identical folds), Cardoen rows only (baselines.py
        showed the dependents do not help).
        --with-deps tests that for the transformer: the date-matched dependents (use_ablation) are added to
        training, the same rows baselines.py's main+deps setting adds (other owners than the test fold; on the
        temporal split only snapshots older than the test set). They are all adopters, so they train the
        8 category heads only (weighted by date_weight) and never the adoption head. Early stopping and all
        scores stay on Cardoen rows, so the results compare directly with the Cardoen-only run.

Output (results/code_model/transformer[_<tag>]/):
  overall.csv          split, model, metric, value, ci_low, ci_high     (same format as baselines.py)
  per_category.csv     split, model, target, n_pos, roc_auc, pr_auc
  oof.csv.gz           owner-split out-of-fold scores
  vs_baselines.csv     paired bootstrap: transformer minus gbm_all / gbm_tab / gbm_meta / gbm_meta_snap
                       (owner split, same repos)
  vs_cardoen_only.csv  (--with-deps) paired bootstrap: this run minus the Cardoen-only transformer
                       (results/code_model/transformer/oof.csv.gz), adoption, core macro and every category
  top_files.csv.gz     per test snapshot: the 5 files the [REPO] token attended to most
                       (a first explanation; explanations.py checks them by removing the file)

Run:  python src/pipeline/7_code_model/train_transformer.py --max-folds 1 --epochs 3     # quick test
      python src/pipeline/7_code_model/train_transformer.py --with-deps --seeds 3   # -> transformer_with_deps/
      python src/pipeline/7_code_model/train_transformer.py --with-deps --splits holdout --seeds 3
          # -> bigger_set_take2/transformer_with_deps/ (+ vs_cardoen_only.csv against bigger_set_take2/transformer/;
          #    dependents dated in the backtest period are left out of training, as in baselines.py)
      python src/pipeline/7_code_model/train_transformer.py --compare-only   # redo vs_baselines.csv from the
                                                                                # saved oof.csv.gz, no training
      python src/pipeline/7_code_model/train_transformer.py                              # owner + temporal
      python src/pipeline/7_code_model/train_transformer.py --no-tab --tag files_only    # ablation
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import code_embed  # noqa: E402
import code_features as B  # noqa: E402   rows, labels, the [TAB] table, folds and metrics (shared with baselines.py)
from file_transformer import (TOOLS, FileTransformer, build_file_inputs, file_findings,  # noqa: E402,F401
                              filter_files, load_files, make_batch, predict, tab_group, train_one)
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------------------------------- comparison with baselines.py
PAIRED = ["gbm_all", "gbm_tab", "gbm_meta", "gbm_meta_snap"]
OOF_SPLITS = ("owner",) + B.HOLDOUT_SPLITS      # splits whose scores are saved and bootstrapped
HOLDOUT_DIR = "bigger_set_take2"                # full-sample 70/20/10 results live in results/code_model/<this>/


def paired_vs_baselines(oof_t, n_boot=300, split=None):
    """split=None: the owner-CV baselines (results/code_model/baselines/);
    split="test"/"backtest": the holdout baselines (results/code_model/bigger_set_take2/baselines/)."""
    f = Path(paths.code_result("baselines" if split is None else HOLDOUT_DIR + "/baselines")) / "oof.csv.gz"
    if not f.exists():
        return pd.DataFrame()
    b = pd.read_csv(f, dtype={"cutoff_commit": str})
    b = b[(b.setting == "main") & b.model.isin(PAIRED)]
    if split is not None:
        b = b[b.split == split]
    oof_t = oof_t.drop(columns=["split"], errors="ignore")
    others = [m for m in PAIRED if m in set(b.model)]          # older baseline runs lack the gbm_meta models
    b = b.pivot_table(index=["repository", "cutoff_commit", "target"], columns="model", values="score")
    t = oof_t.set_index(["repository", "cutoff_commit", "target"])[["y", "score"]].rename(columns={"score": "transformer"})
    w = t.join(b, how="inner").reset_index()
    keys = w[["repository", "cutoff_commit"]].drop_duplicates().reset_index(drop=True)
    w = w.set_index(["repository", "cutoff_commit"])
    rng = np.random.default_rng(B.SEED)

    def stats(df):
        res = {}
        for m in ["transformer"] + others:
            a = df[df.target == "adoption"]
            res[("adopt_roc_auc", m)] = roc_auc_score(a.y, a[m])
            aucs = [roc_auc_score(g.y, g[m]) for _, g in df[df.target.isin(B.CORE)].groupby("target")
                    if 0 < g.y.sum() < len(g)]
            res[("core_macro_roc_auc", m)] = np.mean(aucs)
        return res

    full = stats(w.reset_index())
    draws = defaultdict(list)
    for _ in range(n_boot):
        s = keys.iloc[rng.integers(0, len(keys), len(keys))]
        st = stats(w.loc[pd.MultiIndex.from_frame(s)].reset_index())
        for metric in ("adopt_roc_auc", "core_macro_roc_auc"):
            for m in others:
                draws[(metric, m)].append(st[(metric, "transformer")] - st[(metric, m)])
    rows = []
    for (metric, m), v in draws.items():
        rows.append({"metric": metric, "vs": m, "transformer": full[(metric, "transformer")],
                     "baseline": full[(metric, m)], "diff": full[(metric, "transformer")] - full[(metric, m)],
                     "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
    return pd.DataFrame(rows)


def learning_curve(args, hs, cs, X, Y, data, own, intent, n_intent, device, log):
    """The transformer on baselines.py's learning-curve subsets (same owners per size and repeat), each
    scored on the same holdout test and backtest rows. The full-size point reuses the saved holdout run
    (bigger_set_take2/transformer/oof.csv.gz) when it exists, so it is not trained twice."""
    lc_dir = Path(paths.code_result(HOLDOUT_DIR + "/learning_curve"))
    lc_dir.mkdir(parents=True, exist_ok=True)
    tr, te = hs["test"][0]
    bt = hs["backtest"][0][1]
    both = np.concatenate([te, bt])
    pop = Y[tr, 1:].mean(0)
    saved = Path(paths.code_result(HOLDOUT_DIR + "/transformer")) / "oof.csv.gz"
    rows, t0 = [], time.time()
    for size, r, sub in B.lc_subsets(tr, own, [int(x) for x in args.lc_sizes.split(",")], args.lc_repeats):
        if len(sub) == len(tr) and saved.exists():
            o = pd.read_csv(saved, dtype={"cutoff_commit": str})
            o = o.pivot_table(index=["repository", "cutoff_commit"], columns="target", values="score")
            keys = pd.MultiIndex.from_arrays([cs.repository.values[both], cs.cutoff_commit.values[both]])
            S = o.reindex(keys)[B.TARGETS].values
            print(f"  size {size:,}: reusing the saved full holdout run ({saved})")
        else:
            mu, sd = np.nanmean(X[sub], 0), np.nanstd(X[sub], 0)
            tab = None if args.no_tab else np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
            ctx = {"Y": Y, "data": data, "tab": tab, "own": own, "intent": intent, "n_intent": n_intent}
            S = 0
            for s in range(args.seeds):     # same seeds as the holdout run (fold 1)
                log(f"  size {size:,} repeat {r + 1}  seed {s + 1}/{args.seeds}  (train {len(sub):,})")
                model = train_one(ctx, sub, B.SEED + 100 + s, args, device, log)
                S = S + predict(model, both, ctx, device)[0] / args.seeds
        for split, idx, yt in (("test", slice(0, len(te)), Y[te]), ("backtest", slice(len(te), None), Y[bt])):
            rows += B.lc_rows(S[idx], yt, pop, {"size": size, "repeat": r, "n_train": len(sub),
                                               "n_adopters": int(Y[sub, 0].sum()), "split": split,
                                               "model": "transformer"})
        lc = pd.DataFrame(rows)
        lc.to_csv(lc_dir / "learning_curve_transformer.csv", index=False)     # after every point: resumable view
        print(f"  size {size:,} repeat {r + 1} done: core AUC test "
              f"{lc[(lc.split == 'test') & (lc.metric == 'core_macro_roc_auc')].value.iloc[-1]:.3f}  "
              f"({(time.time() - t0) / 60:.0f} min)", flush=True)
    base = lc_dir / "learning_curve.csv"
    allc = pd.concat([pd.read_csv(base), lc]) if base.exists() else lc
    models = [m for m in ["transformer", "gbm_all", "gbm_tab", "lr_all", "gbm_meta", "gbm_meta_snap"]
              if m in set(allc.model)]
    B.print_learning_curve(allc, models)
    B.plot_learning_curve(allc, lc_dir / "learning_curve_all.png", models)
    if not base.exists():
        print("(baselines.py --learning-curve has not been run yet: the plot shows the transformer only)")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {lc_dir}")


def paired_vs_cardoen_only(oof_new, n_boot=300, split=None):
    """This run minus the Cardoen-only transformer, same repositories: adoption, core macro and every target.
    split=None: the owner-CV run (results/code_model/transformer/); split="test"/"backtest": the holdout run
    (results/code_model/bigger_set_take2/transformer/), that split only."""
    f = Path(paths.code_result("transformer" if split is None else HOLDOUT_DIR + "/transformer")) / "oof.csv.gz"
    if not f.exists():
        return pd.DataFrame()
    old = pd.read_csv(f, dtype={"cutoff_commit": str})
    if split is not None:
        old = old[old.split == split]
        oof_new = oof_new[oof_new.split == split]
    old = old.set_index(["repository", "cutoff_commit", "target"])
    new = oof_new.set_index(["repository", "cutoff_commit", "target"])
    w = new[["y", "score"]].rename(columns={"score": "new"}).join(old[["score"]].rename(columns={"score": "old"}),
                                                                   how="inner").reset_index()
    keys = w[["repository", "cutoff_commit"]].drop_duplicates().reset_index(drop=True)
    w = w.set_index(["repository", "cutoff_commit"])
    rng = np.random.default_rng(B.SEED)

    def stats(df):
        res = {}
        for m in ("new", "old"):
            per = {t: roc_auc_score(g.y, g[m]) for t, g in df.groupby("target") if 0 < g.y.sum() < len(g)}
            res.update({(t, m): v for t, v in per.items()})
            res[("core_macro", m)] = np.mean([per[t] for t in B.CORE if t in per])
        return res

    full = stats(w.reset_index())
    metrics = sorted({k for k, _ in full})
    draws = defaultdict(list)
    for _ in range(n_boot):
        s = keys.iloc[rng.integers(0, len(keys), len(keys))]
        st = stats(w.loc[pd.MultiIndex.from_frame(s)].reset_index())
        for k in metrics:
            if (k, "new") in st and (k, "old") in st:
                draws[k].append(st[(k, "new")] - st[(k, "old")])
    order = ["adoption", "core_macro"] + [t for t in B.HEADS]
    rows = [{"target": k, "with_deps": full[(k, "new")], "cardoen_only": full[(k, "old")],
             "diff": full[(k, "new")] - full[(k, "old")],
             "ci_low": np.percentile(draws[k], 2.5), "ci_high": np.percentile(draws[k], 97.5)}
            for k in order if (k, "new") in full and (k, "old") in full]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. files_only")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-tab", action="store_true", help="files only, without the [TAB] token")
    ap.add_argument("--kinds", default=None,
                    help="feature ablation: keep only file tokens of these kinds, e.g. readme or readme,manifest")
    ap.add_argument("--content-kinds", default=None,
                    help="feature ablation: keep the CodeT5+ vector only for these kinds; other files keep their "
                         "name-level inputs (kind, language, size, depth) but no content")
    ap.add_argument("--tab-groups", default=None,
                    help="feature ablation: [TAB] columns to keep, any of structure,lang,scanners (default all)")
    ap.add_argument("--drop-early-days", type=int, default=None,
                    help="sensitivity: drop adopters whose snapshot is 0..N days after the repo was created")
    ap.add_argument("--max-files", type=int, default=None,
                    help="use only the first N files per repo (tests smaller caps than embed_files.py's 256)")
    ap.add_argument("--no-file-findings", action="store_true", help="drop per-file findings from file tokens")
    ap.add_argument("--intent-labels", default=None, help="CSV with repository,intent (optional)")
    ap.add_argument("--with-deps", action="store_true",
                    help="also train the category heads on the date-matched dependents (output: transformer_with_deps)")
    ap.add_argument("--splits", default="owner,temporal",
                    help="comma list of owner, temporal, holdout (holdout = 70/20/10 train/test/backtest)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=None, help="only the first N owner folds (testing)")
    ap.add_argument("--seeds", type=int, default=1, help="models per fold, averaged")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--file-drop", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--intent-weight", type=float, default=0.5)
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--compare-only", action="store_true",
                    help="only redo vs_baselines.csv from this output folder's oof.csv.gz (after re-running baselines.py)")
    ap.add_argument("--quiet", action="store_true", help="don't print every epoch")
    ap.add_argument("--learning-curve", action="store_true",
                    help="holdout split only: train on the same owner-grouped subsets as baselines.py "
                         "--learning-curve and score each on the same test and backtest rows; writes "
                         "results/code_model/bigger_set_take2/learning_curve/learning_curve_transformer.csv "
                         "and learning_curve_all.png (with the baselines, if their curve exists)")
    ap.add_argument("--lc-sizes", default=B.LC_SIZES, help="training sizes (rows); the full set is always added")
    ap.add_argument("--lc-repeats", type=int, default=3, help="random subsets per size (the full size runs once)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    if args.with_deps and not args.tag and not args.out_dir:
        if "holdout" in args.splits:           # full-sample run: next to the Cardoen-only holdout run
            args.out_dir = paths.code_result(HOLDOUT_DIR + "/transformer_with_deps")
        else:
            args.tag = "with_deps"             # never overwrite the Cardoen-only results
    if args.learning_curve:
        args.splits = "holdout"
    if "holdout" in args.splits and not args.tag and not args.out_dir:
        # full-sample 70/20/10 run: its own folder, never overwriting the owner-CV results
        args.out_dir = paths.code_result(HOLDOUT_DIR + "/transformer")
    out_dir = Path(args.out_dir or paths.code_result("transformer" + (f"_{args.tag}" if args.tag else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.compare_only:
        oof = pd.read_csv(out_dir / "oof.csv.gz", dtype={"cutoff_commit": str})
        if "split" in oof and oof.split.isin(B.HOLDOUT_SPLITS).any():
            # holdout run: compare each split with the holdout baselines, never the owner-CV ones
            vs = pd.concat([paired_vs_baselines(oof[oof.split == s], split=s).assign(split=s)
                            for s in B.HOLDOUT_SPLITS if (oof.split == s).any()])
            label = "holdout splits"
        else:
            vs, label = paired_vs_baselines(oof), "owner split"
        vs.to_csv(out_dir / "vs_baselines.csv", index=False)
        print(f"== transformer minus baseline ({label}, same repos; 95% CI)")
        print(vs.round(3).to_string(index=False))
        return
    log = (lambda s: None) if args.quiet else (lambda s: print(s, flush=True))
    t_start = time.time()

    # rows, labels and the tab table exactly as in baselines.py (so the folds are identical)
    cs, Y = B.load_rows(args)
    cs, have, _E, _dim, raw = B.build_features(cs, emb_dir)
    Y = Y[have]
    Xdf = B.tab_matrix(raw, cs)
    if args.tab_groups:
        want_g = {g.strip() for g in args.tab_groups.split(",")}
        Xdf = Xdf[[c for c in Xdf.columns if tab_group(c) in want_g]]
        print(f"[TAB] groups {sorted(want_g)}: {Xdf.shape[1]} columns")
    X = Xdf.values.astype(np.float32)
    main_idx = np.flatnonzero(cs.role == "main")
    if args.drop_early_days is not None:
        age = {}
        with open(paths.REPO_FEATURES) as fh:
            for line in fh:
                d = json.loads(line)
                age[d["repository"]] = d.get("f_age_days_at_snapshot")
        a = pd.to_numeric(cs.repository.map(age), errors="coerce").values
        early = (Y[:, 0] == 1) & (a >= 0) & (a <= args.drop_early_days)
        print(f"dropping {int(early[main_idx].sum())} adopters snapshotted 0-{args.drop_early_days} days after creation")
        main_idx = main_idx[~early[main_idx]]
    keys = list(zip(cs.repository, cs.cutoff_commit))
    own = cs.owner.values
    date = pd.to_datetime(cs.snapshot_date, utc=True)
    date_num = (date.dt.year + date.dt.dayofyear / 366).values.astype(float)

    dep_idx = np.flatnonzero(cs.role == "dep") if args.with_deps else np.array([], dtype=int)

    # per-file tokens for the main rows, and the dependents with --with-deps (other rows stay empty; never used)
    t0 = time.time()
    tok_idx = np.concatenate([main_idx, dep_idx])
    mkeys = [keys[i] for i in tok_idx]
    files = load_files(emb_dir, mkeys)
    if args.max_files:          # files are stored in priority order, so the first k = what a cap of k keeps
        files = {k: (V[:args.max_files], meta[:args.max_files]) for k, (V, meta) in files.items()}
    if args.kinds or args.content_kinds:
        files = filter_files(files, args.kinds, args.content_kinds)
    finds = {} if args.no_file_findings else file_findings(mkeys)
    lang_count = pd.Series([f.get("lang") or "" for k in mkeys[:len(main_idx)]  # main rows only: same inputs
                            for f in files[k][1]]).value_counts()                  # with or without --with-deps
    langs = [l for l in lang_count.index if l][:20]
    mdata, n_meta = build_file_inputs(mkeys, files, finds, langs)
    del files
    data = [None] * len(cs)
    for i, d in zip(tok_idx, mdata):
        data[i] = d
    print(f"file tokens: {len(tok_idx):,} snapshots, {sum(len(d[0]) for d in mdata):,} files, "
          f"{mdata[0][0].shape[1]} + {n_meta} inputs per file ({time.time() - t0:.0f}s); device {device}")

    intent = np.full(len(cs), -1)
    classes = []
    if args.intent_labels:
        il = pd.read_csv(args.intent_labels).dropna(subset=["intent"]).drop_duplicates("repository")
        classes = sorted(il.intent.unique())
        m = dict(zip(il.repository, il.intent.map({c: i for i, c in enumerate(classes)})))
        intent = np.array([m.get(r, -1) for r in cs.repository])
        print(f"intent labels: {int((intent[main_idx] >= 0).sum())} main rows, classes {classes}")

    # same folds as baselines.py
    sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=B.SEED)
    splits = {}
    wanted = [s.strip() for s in args.splits.split(",")]
    if "owner" in wanted:
        folds = [(main_idx[a], main_idx[b]) for a, b in sgk.split(main_idx, Y[main_idx, 0], own[main_idx])]
        splits["owner"] = folds[:args.max_folds] if args.max_folds else folds
    if "temporal" in wanted and not args.max_folds:
        thr = np.quantile(date_num[main_idx], 0.8)
        te = main_idx[date_num[main_idx] >= thr]
        tr = main_idx[(date_num[main_idx] < thr) & ~np.isin(own[main_idx], own[te])]
        splits["temporal"] = [(tr, te)]
    if "holdout" in wanted:
        hs, thr = B.holdout_splits(main_idx, Y, own, date_num)
        bt_start = date_num[hs["backtest"][0][1]].min()     # --with-deps: no dependent from the backtest period
        splits.update(hs)
        tr, te = hs["test"][0]
        bt = hs["backtest"][0][1]
        print(f"holdout split: train {len(tr):,}, test {len(te):,}, backtest {len(bt):,} "
              f"(snapshots from {thr:.2f} on); rows dropped as backtest owners: "
              f"{len(main_idx) - len(tr) - len(te) - len(bt):,}")

    # --with-deps: dependents never count for adoption (they are all adopters); categories by date_weight
    weights = None
    if args.with_deps:
        weights = np.ones(Y.shape, np.float32)
        weights[dep_idx, 0] = 0.0
        weights[dep_idx, 1:] = cs.date_weight.fillna(1.0).values[dep_idx, None]
        print(f"--with-deps: {len(dep_idx):,} dependents available for training (category heads only); "
              f"category positives among them: {dict(zip(B.HEADS, Y[dep_idx, 1:].sum(0).astype(int)))}")

    if args.learning_curve:
        learning_curve(args, hs, cs, X, Y, data, own, intent, len(classes), device, log)
        return

    rows_all, rows_cat, oof_rows, top_rows = [], [], [], []
    trained = {}                               # (training rows, seed) -> model, see the holdout splits
    for split, folds in splits.items():
        S = np.full((len(cs), Y.shape[1]), np.nan)
        test_all = []
        for f, (tr, te) in enumerate(folds, 1):
            t0 = time.time()
            # standardise the tab table on the training rows only
            if args.no_tab:
                tab = None
            else:
                mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
                tab = np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
            ctx = {"Y": Y, "data": data, "tab": tab, "own": own, "intent": intent, "n_intent": len(classes)}
            if args.with_deps:                 # same rule as baselines.py's main+deps setting
                extra = dep_idx[~np.isin(own[dep_idx], own[te])]
                if split == "temporal":
                    extra = extra[date_num[extra] < date_num[te].min()]
                elif split in B.HOLDOUT_SPLITS:        # the Cardoen training rows all predate the backtest
                    extra = extra[date_num[extra] < bt_start]
                ctx.update(extra=extra, weights=weights)
                log(f"  [{split}] fold {f}: + {len(extra):,} dependents in training")
            probs, att = 0, None
            for s in range(args.seeds):
                log(f"  [{split}] fold {f}/{len(folds)}  seed {s + 1}/{args.seeds}  (train {len(tr):,}, test {len(te):,})")
                # holdout test and backtest share their training rows: train each seed once, score both
                key = (hash(tr.tobytes()), B.SEED + 100 * f + s)
                if key in trained and not args.with_deps:
                    model = trained[key]
                    log("    (same training rows and seed as an earlier split: reusing that model)")
                else:
                    model = trained[key] = train_one(ctx, tr, B.SEED + 100 * f + s, args, device, log)
                p, a = predict(model, te, ctx, device)
                probs = probs + p / args.seeds
                att = a if att is None else [x + y for x, y in zip(att, a)]
            S[te] = probs
            test_all.append(te)
            for i, a in zip(te, att):
                paths_i = data[i][2]
                top = np.argsort(-a)[:5]
                top_rows.append({"split": split, "repository": cs.repository[i], "cutoff_commit": cs.cutoff_commit[i],
                                 "top_files": json.dumps([[paths_i[j], round(float(a[j] / args.seeds), 4)] for j in top])})
            fold_auc = B._auc(Y[te, 0], S[te, 0], roc_auc_score)
            print(f"  [{split}] fold {f}/{len(folds)} done in {time.time() - t0:.0f}s  "
                  f"(adoption AUC this fold {fold_auc:.3f})", flush=True)

        te = np.concatenate(test_all)
        pop = Y[main_idx, 1:].mean(0)
        res = B.overall(S[te], Y[te], pop)
        ci = B.bootstrap(S[te], Y[te], pop) if (split in OOF_SPLITS and not args.no_ci) else {}
        for k, v in res.items():
            lo, hi = ci.get(k, (np.nan, np.nan))
            rows_all.append({"split": split, "model": "transformer", "metric": k, "value": v,
                             "ci_low": lo, "ci_high": hi})
        for j, t in enumerate(B.TARGETS):
            y = Y[te, j]
            rows_cat.append({"split": split, "model": "transformer", "target": t, "n_pos": int(y.sum()),
                             "roc_auc": B._auc(y, S[te, j], roc_auc_score),
                             "pr_auc": B._auc(y, S[te, j], B.average_precision_score)})
            if split in OOF_SPLITS:
                oof_rows.append(pd.DataFrame({"repository": cs.repository.values[te],
                                              "cutoff_commit": cs.cutoff_commit.values[te], "model": "transformer",
                                              "target": t, "y": Y[te, j], "score": S[te, j], "split": split}))

    ov = pd.DataFrame(rows_all)
    ov.to_csv(out_dir / "overall.csv", index=False)
    pc = pd.DataFrame(rows_cat)
    pc.to_csv(out_dir / "per_category.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out_dir / "top_files.csv.gz", index=False)
    with open(out_dir / "run_config.json", "w") as fh:
        json.dump({**vars(args), "device": device, "langs": langs, "intent_classes": classes}, fh, indent=1)

    # side by side with baselines.py (same rows and folds)
    cols = ["adopt_roc_auc", "core_macro_roc_auc", "mrr", "hit@1", "hit@3", "recall@3"]
    for split in splits:
        base = Path(paths.code_result(HOLDOUT_DIR + "/baselines" if split in B.HOLDOUT_SPLITS
                                      else "baselines")) / "overall.csv"
        t = ov[ov.split == split].pivot(index="model", columns="metric", values="value")
        if base.exists() and not args.max_folds:
            b = pd.read_csv(base)
            b = b[(b.setting == "main") & (b.split == split) & b.model.isin(["popularity", "gbm_tab", "gbm_all"])]
            t = pd.concat([b.pivot(index="model", columns="metric", values="value"), t])
        print(f"\n== {split}" + ("  (partial: only some folds)" if args.max_folds else ""))
        print(t[cols].round(3).to_string())
    print("\n== per-category ROC-AUC (transformer)")
    print(pc.pivot(index="split", columns="target", values="roc_auc")[B.TARGETS].round(3).to_string())

    if any(s in splits for s in B.HOLDOUT_SPLITS):
        oof = pd.concat(oof_rows)
        oof.to_csv(out_dir / "oof.csv.gz", index=False)
        vs = pd.concat([paired_vs_baselines(oof[oof.split == s], split=s).assign(split=s)
                        for s in B.HOLDOUT_SPLITS if s in splits])
        if len(vs):
            vs.to_csv(out_dir / "vs_baselines.csv", index=False)
            print("\n== transformer minus baseline (holdout splits, same repos; 95% CI)")
            print(vs.round(3).to_string(index=False))
        if args.with_deps:
            vc = [paired_vs_cardoen_only(oof, split=s).assign(split=s) for s in B.HOLDOUT_SPLITS if s in splits]
            vc = pd.concat([v for v in vc if "target" in v]) if any("target" in v for v in vc) else pd.DataFrame()
            if len(vc):
                vc.to_csv(out_dir / "vs_cardoen_only.csv", index=False)
                print("\n== with dependents minus Cardoen only (holdout splits, same repos; ROC-AUC, 95% CI)")
                print(vc.round(3).to_string(index=False))
            else:
                print("\n(no Cardoen-only holdout run in bigger_set_take2/transformer/: vs_cardoen_only.csv skipped)")
    elif "owner" in splits and not args.max_folds:
        oof = pd.concat(oof_rows)
        oof.to_csv(out_dir / "oof.csv.gz", index=False)
        vs = paired_vs_baselines(oof)
        if args.with_deps:
            vc = paired_vs_cardoen_only(oof)
            if len(vc):
                vc.to_csv(out_dir / "vs_cardoen_only.csv", index=False)
                print("\n== with dependents minus Cardoen only (owner split, same repos; ROC-AUC, 95% CI)")
                print(vc.round(3).to_string(index=False))
        if len(vs):
            vs.to_csv(out_dir / "vs_baselines.csv", index=False)
            print("\n== transformer minus baseline (owner split, same repos; 95% CI)")
            print(vs.round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
