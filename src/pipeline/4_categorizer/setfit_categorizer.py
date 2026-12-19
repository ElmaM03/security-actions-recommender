#!/usr/bin/env python3
"""
setfit_categorizer.py - Stage 2: categorise security actions from their README (RQ1).

Models (all evaluated on the SAME gold set with 5-fold cross-validation):
  keywords   the current regex categories from build_actions_dataset.py      (baseline)
  tfidf      TF-IDF + one-vs-rest logistic regression                   (classic ML baseline)
  setfit     SetFit few-shot fine-tuning of a sentence transformer      (Gavel-style, main model)
             default all-MiniLM-L6-v2; try --model allenai/scibert_scivocab_uncased style
             sentence-transformers models if you want (slower)

Commands
  evaluate   5-fold CV on gold_labels.csv -> per-category P/R/F1/AP, micro/macro F1
  predict    train on ALL gold labels, label all ~3,100 actions -> actions_setfit.csv
  relabel    rebuild the Stage 1 label files with the new categories:
               repo_category_matrix_setfit.csv  (from usage_events.csv)
               deps_usage_events_setfit.csv     (from deps_usage_events.csv)
             then: python src/pipeline/5_metadata_model/train_combined_model.py --cardoen-labels repo_category_matrix_setfit.csv
                                               --deps-events deps_usage_events_setfit.csv

Run
  python -m pip install setfit datasets          (once; downloads ~100 MB model on first run)
  python setfit_categorizer.py evaluate
  python setfit_categorizer.py predict
  python setfit_categorizer.py relabel
  add --models keywords,tfidf to skip SetFit (fast check)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, average_precision_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
LABELS = ["sast", "dependency_scanning", "dependency_updates", "secret_scanning", "container_scanning",
          "iac_scanning", "cloud_posture", "dast", "sbom_license", "provenance_signing",
          "workflow_hardening", "malware", "credential_auth", "ai_agent", "not_security"]


# ------------------------------------------------------------------ text
def clean(t, n=1200):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"[#>*_`|]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()[:n]


def load_readmes():
    p, out = Path(paths.REPO_METADATA), {}
    if not p.exists():
        return out
    for line in p.open():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = next((j[k] for k in ("repo", "repository", "name_with_owner", "nameWithOwner", "full_name")
                    if isinstance(j.get(k), str)), None)
        txt = next((v for k, v in j.items() if "readme" in k.lower() and isinstance(v, str)), None)
        if txt is None:
            for v in j.values():
                if isinstance(v, dict):
                    txt = next((vv for kk, vv in v.items() if "readme" in kk.lower() and isinstance(vv, str)), None)
                    if txt:
                        break
        if key and txt:
            out[key.lower()] = txt
    return out


def build_text(df, readmes):
    return [f"{r.get('title', '')}. {r.get('action_description', '') or ''}. "
            f"{clean(readmes.get(str(r.get('repo', '')).lower(), ''))}".strip()
            for _, r in df.iterrows()]


def keyword_matrix(df):
    Y = np.zeros((len(df), len(LABELS)), int)
    for i, cs in enumerate(df["categories"].fillna("")):
        s = {c.strip() for c in str(cs).split(";") if c.strip()}
        s = {"not_security" if c in ("other", "general_security") else c for c in s} or {"not_security"}
        for c in s:
            if c in LABELS:
                Y[i, LABELS.index(c)] = 1
    return Y


# ------------------------------------------------------------------ models
def at_least_one(P, thr=0.5):
    Yh = (P >= thr).astype(int)
    empty = Yh.sum(axis=1) == 0
    Yh[empty, P[empty].argmax(axis=1)] = 1          # every action has at least one category
    return Yh


def fit_predict_tfidf(Xtr, Ytr, Xte):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
    A, B = vec.fit_transform(Xtr), vec.transform(Xte)
    P = np.zeros((len(Xte), Ytr.shape[1]))
    for j in range(Ytr.shape[1]):
        if Ytr[:, j].min() == Ytr[:, j].max():
            P[:, j] = Ytr[0, j]; continue
        m = LogisticRegression(max_iter=3000, class_weight="balanced", C=5.0).fit(A, Ytr[:, j])
        P[:, j] = m.predict_proba(B)[:, 1]
    return P


def fit_predict_setfit(Xtr, Ytr, Xte, args):
    """Fine-tune SetFit for up to args.epochs epochs, with early stopping on validation loss.
    A validation slice (args.val_frac) of the TRAINING rows is held out to watch the contrastive loss;
    the test rows are never touched. Training stops when the validation loss has not improved for
    args.patience consecutive epochs, and the best epoch's weights are restored."""
    import copy, inspect
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments
    from transformers import TrainerCallback

    keep = [j for j in range(Ytr.shape[1]) if 0 < Ytr[:, j].sum() < len(Ytr)]   # learnable labels
    model = SetFitModel.from_pretrained(args.model, multi_target_strategy="one-vs-rest",
                                        head_params={"class_weight": "balanced", "max_iter": 3000})
    print(f"    training on: {model.model_body.device}")

    if args.lora:                                       # LoRA: freeze BERT, train small low-rank adapters
        from peft import LoraConfig, TaskType
        model.model_body.add_adapter(LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=0.1, target_modules=args.lora_targets.split(",")))
        n_train = sum(p.numel() for p in model.model_body.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.model_body.parameters())
        print(f"    LoRA r={args.lora_r}: training {n_train:,} of {n_all:,} body parameters "
              f"({n_train / n_all:.2%})")

    def to_ds(X, Y):
        return Dataset.from_dict({"text": list(X), "label": [list(map(int, r)) for r in Y[:, keep]]})

    use_es = args.patience > 0 and args.val_frac > 0
    if use_es:                                          # split training rows into fit / validation
        rng = np.random.default_rng(args.seed)
        val = np.zeros(len(Xtr), bool)
        val[rng.choice(len(Xtr), max(2, int(round(args.val_frac * len(Xtr)))), replace=False)] = True
        train_ds, eval_ds = to_ds(Xtr[~val], Ytr[~val]), to_ds(Xtr[val], Ytr[val])
    else:
        train_ds, eval_ds = to_ds(Xtr, Ytr), None

    kw = dict(batch_size=args.batch_size, num_epochs=args.epochs,
              num_iterations=args.iterations, seed=args.seed,
              save_strategy="no")                       # never write checkpoints/ (~270 MB each)
    if args.lr is not None or args.lora:               # LoRA usually needs a higher learning rate
        kw["body_learning_rate"] = (args.lr if args.lr is not None else 1e-4, 1e-5)
    if use_es:
        params = inspect.signature(TrainingArguments).parameters
        strat = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"   # older setfit
        kw[strat] = "epoch"                             # evaluate once per epoch
    targs = TrainingArguments(**kw)

    history, best = [], {"loss": float("inf"), "epoch": 0, "state": None, "wait": 0}

    class EarlyStop(TrainerCallback):
        """After each epoch: if validation loss improved, remember these weights; otherwise count.
        After `patience` epochs in a row without improvement, stop training."""
        def on_evaluate(self, a, state, control, metrics=None, **k):
            loss = (metrics or {}).get("eval_embedding_loss")
            if loss is None:
                return control
            loss = float(loss)
            history.append(round(loss, 4))
            if loss < best["loss"] - 1e-4:              # improved
                best.update(loss=loss, epoch=len(history), wait=0,
                            state={n: t.detach().cpu().clone() for n, t in
                                   model.model_body.state_dict().items() if not args.lora or "lora_" in n})
                note = "improved"
            else:
                best["wait"] += 1
                note = f"no improvement ({best['wait']}/{args.patience})"
            print(f"    epoch {len(history)}: validation loss {loss:.4f}  {note}")
            if best["wait"] >= args.patience:
                print(f"    early stopping: restoring epoch {best['epoch']}")
                control.should_training_stop = True
            return control

    Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
            callbacks=[EarlyStop()] if use_es else None).train()

    if use_es:
        if best["state"] is not None:                   # go back to the best epoch's weights
            model.model_body.load_state_dict(best["state"], strict=not args.lora)
        stopped = len(history) < args.epochs
        print(f"    {'stopped early' if stopped else 'ran all epochs'} after {len(history)} epoch(s); "
              f"best epoch {best['epoch']} (validation loss {best['loss']:.4f})")
        TRAIN_LOG.append({"epochs_run": len(history), "best_epoch": best["epoch"], "stopped_early": stopped,
                          "val_losses": history})
        # refit the head on ALL training rows using the best body
        try:
            emb = np.asarray(model.encode(list(Xtr)))
            model.model_head.fit(emb, Ytr[:, keep])
        except Exception as e:                          # keep the head from .train() if this fails
            print(f"    (head refit on all rows skipped: {e})")

    p = model.predict_proba(list(Xte), as_numpy=True)
    p = np.asarray(p, dtype=float)
    if p.ndim == 3:                                     # (labels, n, 2) style
        p = p[:, :, 1].T
    P = np.zeros((len(Xte), Ytr.shape[1]))
    P[:, keep] = p
    for j in range(Ytr.shape[1]):
        if j not in keep:
            P[:, j] = Ytr[0, j]
    return P, model, keep


TRAIN_LOG = []        # one entry per SetFit training run (epochs run, best epoch, validation losses)


# ------------------------------------------------------------------ metrics
def metrics(Y, Yh, P=None):
    rows = []
    for j, c in enumerate(LABELS):
        if Y[:, j].sum() == 0:
            continue
        p, r, f, _ = precision_recall_fscore_support(Y[:, j], Yh[:, j], average="binary", zero_division=0)
        row = {"category": c, "support": int(Y[:, j].sum()), "precision": p, "recall": r, "f1": f}
        if P is not None and 0 < Y[:, j].sum() < len(Y):
            row["ap"] = average_precision_score(Y[:, j], P[:, j])
        rows.append(row)
    per = pd.DataFrame(rows)
    mask = Y.sum(axis=0) > 0
    mi = precision_recall_fscore_support(Y[:, mask], Yh[:, mask], average="micro", zero_division=0)
    ma = precision_recall_fscore_support(Y[:, mask], Yh[:, mask], average="macro", zero_division=0)
    summ = {"micro_precision": mi[0], "micro_recall": mi[1], "micro_f1": mi[2],
            "macro_precision": ma[0], "macro_recall": ma[1], "macro_f1": ma[2],
            "exact_match": float((Y == Yh).all(axis=1).mean())}
    return per, summ


def load_gold():
    gold = pd.read_csv(paths.GOLD_LABELS)
    acts = pd.read_csv(paths.ACTIONS_DATASET_CSV).drop_duplicates("slug")
    d = gold[["slug"] + [c for c in LABELS if c in gold]].merge(
        acts[["slug", "title", "repo", "action_description", "categories"]], on="slug", how="left")
    for c in LABELS:
        if c not in d:
            d[c] = 0
    return d


# ------------------------------------------------------------------ commands
def cmd_evaluate(args):
    d = load_gold()
    readmes = load_readmes()
    X = np.array(build_text(d, readmes), dtype=object)
    Y = d[LABELS].to_numpy(int)
    print(f"gold set: {len(d)} actions, READMEs for {sum(str(r).lower() in readmes for r in d.repo)}")
    models = [m.strip() for m in args.models.split(",")]
    results, per_all = [], []
    if "keywords" in models:
        per, summ = metrics(Y, keyword_matrix(d))
        results.append({"model": "keywords", **summ}); per_all.append(per.assign(model="keywords"))
    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    if args.only_fold is not None:                      # one fold only (used to run folds in parallel on Modal)
        splits = list(kf.split(X))
        tr, te = splits[args.only_fold]
        for name in [m for m in models if m in ("tfidf", "setfit")]:
            P = fit_predict_tfidf(X[tr], Y[tr], X[te]) if name == "tfidf" else \
                fit_predict_setfit(X[tr], Y[tr], X[te], args)[0]
            part = pd.DataFrame(P, columns=LABELS).assign(slug=d["slug"].values[te], fold=args.only_fold)
            part.to_csv(paths.categorizer_result(f"oofpart_{name}{args.tag}_{args.only_fold}.csv"), index=False)
            print(f"  saved oofpart_{name}{args.tag}_{args.only_fold}.csv")
            if name == "setfit" and TRAIN_LOG:
                pd.DataFrame(TRAIN_LOG).assign(fold=args.only_fold + 1).to_csv(
                    paths.categorizer_result(f"trainlogpart{args.tag}_{args.only_fold}.csv"), index=False)
        return
    for name in [m for m in models if m in ("tfidf", "setfit")]:
        P = np.zeros(Y.shape)
        for k, (tr, te) in enumerate(kf.split(X), 1):
            if name == "tfidf":
                P[te] = fit_predict_tfidf(X[tr], Y[tr], X[te])
            else:
                P[te] = fit_predict_setfit(X[tr], Y[tr], X[te], args)[0]
            print(f"  {name}: fold {k}/{args.folds} done")
        per, summ = metrics(Y, at_least_one(P, args.threshold), P)
        results.append({"model": name, **summ}); per_all.append(per.assign(model=name))
        # save out-of-fold probabilities so thresholds can be tuned later without retraining
        fold = np.zeros(len(Y), int)
        for k, (_, te) in enumerate(kf.split(X)):
            fold[te] = k
        oof = pd.DataFrame(P, columns=LABELS).assign(slug=d["slug"].values, fold=fold)
        oof.to_csv(paths.categorizer_result(f"oof_{name}{args.tag}.csv"), index=False)
        print(f"  saved oof_{name}{args.tag}.csv")
        if name == "setfit" and TRAIN_LOG:
            pd.DataFrame(TRAIN_LOG).assign(fold=range(1, len(TRAIN_LOG) + 1)).to_csv(
                paths.categorizer_result(f"setfit_training_log{args.tag}.csv"), index=False)
            print(f"  saved setfit_training_log{args.tag}.csv (epochs run and validation loss per fold)")
    res = pd.DataFrame(results)
    per_all = pd.concat(per_all)
    pd.set_option("display.width", 200)
    print("\n=== Overall (5-fold cross-validated; keywords need no training) ===")
    print(res.round(3).to_string(index=False))
    wide = per_all.pivot_table(index="category", columns="model", values="f1").round(3)
    wide.insert(0, "support", per_all.groupby("category")["support"].first())
    print("\n=== F1 per category ===")
    print(wide.sort_values("support", ascending=False).to_string())
    res.round(4).to_csv(paths.categorizer_result(f"categorizer_overall{args.tag}.csv"), index=False)
    per_all.round(4).to_csv(paths.categorizer_result(f"categorizer_per_category{args.tag}.csv"), index=False)
    print("\nWrote categorizer_overall.csv, categorizer_per_category.csv")


def cmd_merge(args):
    """Combine per-fold parts (from evaluate --only-fold) into oof_<model><tag>.csv and report metrics."""
    d = load_gold()
    Y = d[LABELS].to_numpy(int)
    results, per_all = [], []
    for name in [m.strip() for m in args.models.split(",") if m.strip() in ("tfidf", "setfit")]:
        parts = sorted(Path(paths.RESULTS_CATEGORIZER_DIR).glob(f"oofpart_{name}{args.tag}_*.csv"))
        if len(parts) != args.folds:
            raise SystemExit(f"expected {args.folds} parts for {name}{args.tag}, found {len(parts)}")
        oof = pd.concat([pd.read_csv(f) for f in parts]).set_index("slug").loc[d["slug"]].reset_index()
        oof[LABELS + ["slug", "fold"]].to_csv(paths.categorizer_result(f"oof_{name}{args.tag}.csv"), index=False)
        P = oof[LABELS].to_numpy(float)
        per, summ = metrics(Y, at_least_one(P, args.threshold), P)
        results.append({"model": f"{name}{args.tag}", **summ}); per_all.append(per.assign(model=f"{name}{args.tag}"))
        print(f"  wrote oof_{name}{args.tag}.csv")
        logs = sorted(Path(paths.RESULTS_CATEGORIZER_DIR).glob(f"trainlogpart{args.tag}_*.csv"))
        if name == "setfit" and logs:
            pd.concat([pd.read_csv(f) for f in logs]).sort_values("fold").to_csv(
                paths.categorizer_result(f"setfit_training_log{args.tag}.csv"), index=False)
            print(f"  wrote setfit_training_log{args.tag}.csv")
    if results:
        pd.set_option("display.width", 200)
        print(f"\n=== Overall at threshold {args.threshold} ({args.folds}-fold cross-validated) ===")
        print(pd.DataFrame(results).round(3).to_string(index=False))
        pd.DataFrame(results).round(4).to_csv(paths.categorizer_result(f"categorizer_overall{args.tag}.csv"), index=False)
        pd.concat(per_all).round(4).to_csv(paths.categorizer_result(f"categorizer_per_category{args.tag}.csv"), index=False)


GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
KW_WEIGHTS = (0.0, 0.15, 0.3, 0.5)
MIX_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)       # ensemble: weight on the first model, per category


def _best_wt(p, y, k=None, grid=GRID, weights=KW_WEIGHTS):
    """Best (keyword weight, threshold, F1) for one category column. Same F1 as sklearn's binary F1."""
    bw, bt, bf = 0.0, 0.5, -1.0
    y = y.astype(bool)
    for w in (weights if k is not None else (0.0,)):
        s = p + (w * k if k is not None else 0)
        pred = s[:, None] >= grid[None, :]                      # rows x thresholds
        tp = (pred & y[:, None]).sum(axis=0)
        denom = pred.sum(axis=0) + y.sum()
        f = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
        i = int(np.argmax(f))                                   # first (lowest) threshold on ties
        if f[i] > bf + 1e-9:
            bw, bt, bf = w, float(grid[i]), float(f[i])
    return bw, bt, bf


def pick_thresholds(P, Y, K=None, grid=GRID, weights=KW_WEIGHTS):
    """For each category, pick the (keyword weight, threshold) with the best F1 on the given rows."""
    return [_best_wt(P[:, j], Y[:, j], None if K is None else K[:, j], grid, weights)[:2]
            for j in range(Y.shape[1])]


def pick_mix(P1, P2, Y, K=None, mixes=MIX_WEIGHTS):
    """Ensemble: for each category pick (mix weight a, keyword weight, threshold) with the best F1,
    scoring a * P1 + (1 - a) * P2 (+ keyword bonus). Returns [(a, w, t), ...]."""
    best = []
    for j in range(Y.shape[1]):
        cand = [(a, *_best_wt(a * P1[:, j] + (1 - a) * P2[:, j], Y[:, j], None if K is None else K[:, j]))
                for a in mixes]
        a, w, t, _ = max(cand, key=lambda c: c[3] + 1e-9 * (c[0] == 0.5))   # ties -> prefer an even blend
        best.append((a, w, t))
    return best


def mix(P1, P2, best):
    return np.column_stack([a * P1[:, j] + (1 - a) * P2[:, j] for j, (a, _, _) in enumerate(best)])


def apply_thresholds(P, best, K=None):
    S = np.column_stack([P[:, j] + (w * K[:, j] if K is not None else 0) for j, (w, _) in enumerate(best)])
    T = np.array([t for _, t in best])
    Yh = (S >= T).astype(int)
    empty = Yh.sum(axis=1) == 0
    Yh[empty, (S - T)[empty].argmax(axis=1)] = 1
    return Yh


def bootstrap_compare(Y, preds, seed=42, B=2000):
    """Resample actions with replacement; how often / by how much does model A beat model B on macro F1?"""
    cols = Y.sum(axis=0) > 0
    def mf1(y, yh):
        return precision_recall_fscore_support(y[:, cols], yh[:, cols], average="macro", zero_division=0)[2]
    cand = [("tfidf+keywords_tuned", "keywords"), ("setfit+keywords_tuned", "keywords"),
            ("setfit+keywords_tuned", "tfidf+keywords_tuned"), ("setfit_tuned", "tfidf_tuned"),
            ("setfit_tuned", "keywords"), ("tfidf_tuned", "keywords"),
            ("setfit_lora_tuned", "setfit_tuned"), ("setfit_lora+keywords_tuned", "setfit+keywords_tuned"),
            ("setfit_lora+keywords_tuned", "keywords"),
            ("ensemble+keywords_tuned", "tfidf+keywords_tuned"), ("ensemble+keywords_tuned", "keywords"),
            ("ensemble+keywords_tuned", "setfit+keywords_tuned"), ("ensemble_tuned", "tfidf_tuned")]
    pairs = [(a, b) for a, b in cand if a in preds and b in preds]
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(Y), len(Y)) for _ in range(B)]
    rows = []
    for a, b in pairs:
        diffs = np.array([mf1(Y[i], preds[a][i]) - mf1(Y[i], preds[b][i]) for i in idx])
        rows.append({"A": a, "B": b, "diff": mf1(Y, preds[a]) - mf1(Y, preds[b]),
                     "ci_low": np.percentile(diffs, 2.5), "ci_high": np.percentile(diffs, 97.5),
                     "p_A_better": (diffs > 0).mean()})
    return pd.DataFrame(rows)


def tune_ensemble(args, d, Y, K, results, per_all, preds):
    """Blend two models' out-of-fold probabilities (default tfidf + setfit), nested like the rest of tune:
    for each fold k the per-category mix weight, keyword weight and threshold are chosen on the OTHER folds."""
    m1, m2 = [m.strip() for m in args.ensemble_of.split(",")]
    oofs = []
    for m in (m1, m2):
        f = Path(paths.categorizer_result(f"oof_{m}.csv"))
        if not f.exists():
            print(f"  {f} missing - ensemble needs both: evaluate --models {m}")
            return
        oofs.append(pd.read_csv(f).set_index("slug").loc[d["slug"]])
    if not (oofs[0]["fold"].to_numpy() == oofs[1]["fold"].to_numpy()).all():
        raise SystemExit(f"oof_{m1}.csv and oof_{m2}.csv use different folds; re-run evaluate with the same --seed")
    P1, P2 = (o[LABELS].to_numpy(float) for o in oofs)
    fold = oofs[0]["fold"].to_numpy()
    mixes = tuple(float(x) for x in args.mix_weights.split(","))
    print(f"  ensemble = a * {m1} + (1 - a) * {m2}, a per category from {mixes}")
    _, s = metrics(Y, at_least_one(0.5 * P1 + 0.5 * P2, 0.5), 0.5 * P1 + 0.5 * P2)
    results.append({"model": "ensemble_even@0.5", **s})
    for variant, KK in (("ensemble_tuned", None), ("ensemble+keywords_tuned", K)):
        Yh, Pm, chosen = np.zeros_like(Y), np.zeros(Y.shape), []
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            best = pick_mix(P1[tr], P2[tr], Y[tr], None if KK is None else KK[tr], mixes)
            chosen.append(best)
            Pm[te] = mix(P1[te], P2[te], best)
            Yh[te] = apply_thresholds(Pm[te], [(w, t) for _, w, t in best], None if KK is None else KK[te])
        per, s = metrics(Y, Yh, Pm)
        results.append({"model": variant, **s}); per_all.append(per.assign(model=variant))
        preds[variant] = Yh
        pd.DataFrame([{"category": c, f"weight_{m1}": np.median([b[j][0] for b in chosen]),
                       "keyword_weight": np.median([b[j][1] for b in chosen]),
                       "threshold": np.median([b[j][2] for b in chosen])} for j, c in enumerate(LABELS)]
                     ).to_csv(paths.categorizer_result(f"thresholds_{variant}.csv"), index=False)


def cmd_tune(args):
    """Nested threshold tuning on saved out-of-fold probabilities (no retraining).
    For each fold k: choose per-category thresholds on the OTHER folds, apply them to fold k.
    'hybrid' also lets each category add a keyword bonus (model prob + w * keyword hit)."""
    d = load_gold()
    Y = d[LABELS].to_numpy(int)
    K = keyword_matrix(d)
    results, per_all, preds = [], [], {"keywords": K}
    per, summ = metrics(Y, K)
    results.append({"model": "keywords", **summ}); per_all.append(per.assign(model="keywords"))
    for name in [m.strip() for m in args.models.split(",") if m.strip() and m.strip() != "keywords"]:
        if name == "ensemble":
            tune_ensemble(args, d, Y, K, results, per_all, preds)
            continue
        f = Path(paths.categorizer_result(f"oof_{name}.csv"))
        if not f.exists():
            print(f"  {f} missing - run: python setfit_categorizer.py evaluate --models {name}")
            continue
        oof = pd.read_csv(f).set_index("slug").loc[d["slug"]]
        P, fold = oof[LABELS].to_numpy(float), oof["fold"].to_numpy()
        for t in (0.5, 0.6, 0.7, 0.8):
            _, s = metrics(Y, at_least_one(P, t), P)
            results.append({"model": f"{name}@{t}", **s})
        for variant, KK in ((f"{name}_tuned", None), (f"{name}+keywords_tuned", K)):
            Yh = np.zeros_like(Y)
            chosen = []
            for k in np.unique(fold):
                tr, te = fold != k, fold == k
                best = pick_thresholds(P[tr], Y[tr], None if KK is None else KK[tr])
                chosen.append(best)
                Yh[te] = apply_thresholds(P[te], best, None if KK is None else KK[te])
            per, s = metrics(Y, Yh, P)
            results.append({"model": variant, **s}); per_all.append(per.assign(model=variant))
            preds[variant] = Yh
            # thresholds actually used (median over folds) - report these in the paper
            pd.DataFrame([{"category": c, "keyword_weight": np.median([b[j][0] for b in chosen]),
                           "threshold": np.median([b[j][1] for b in chosen])} for j, c in enumerate(LABELS)]
                         ).to_csv(paths.categorizer_result(f"thresholds_{variant}.csv"), index=False)
    res = pd.DataFrame(results)
    per_all = pd.concat(per_all)
    pd.set_option("display.width", 200)
    print("\n=== Overall (thresholds tuned on other folds only) ===")
    print(res.round(3).to_string(index=False))
    wide = per_all.pivot_table(index="category", columns="model", values="f1").round(3)
    wide.insert(0, "support", per_all.groupby("category")["support"].first())
    print("\n=== F1 per category ===")
    print(wide.sort_values("support", ascending=False).to_string())
    if "ap" in per_all:
        ap = per_all.dropna(subset=["ap"]).pivot_table(index="category", columns="model", values="ap").round(3)
        print("\n=== Average precision per category (ranking quality, threshold-free) ===")
        print(ap.to_string())
        print("\nmean AP:", ap.mean().round(3).to_dict())
    boot = bootstrap_compare(Y, preds, args.seed)
    if len(boot):
        print("\n=== Paired bootstrap: macro-F1 difference (A - B), 2000 resamples of the 300 actions ===")
        print(boot.round(3).to_string(index=False))
        print("A CI that includes 0 means the difference is not clearly real on this gold set.")
        boot.round(4).to_csv(paths.categorizer_result("categorizer_bootstrap.csv"), index=False)
    res.round(4).to_csv(paths.categorizer_result("categorizer_tuned_overall.csv"), index=False)
    per_all.round(4).to_csv(paths.categorizer_result("categorizer_tuned_per_category.csv"), index=False)
    print("\nWrote categorizer_tuned_overall.csv, categorizer_tuned_per_category.csv, thresholds_*.csv")


def cmd_predict(args):
    d = load_gold()
    readmes = load_readmes()
    acts = pd.read_csv(paths.ACTIONS_DATASET_CSV).drop_duplicates("slug").reset_index(drop=True)
    Xg = np.array(build_text(d, readmes), dtype=object)
    Xa = np.array(build_text(acts, readmes), dtype=object)
    Y = d[LABELS].to_numpy(int)
    model = "setfit" if "setfit" in args.models else "tfidf"
    print(f"training {model} on {len(d)} gold actions, labelling {len(acts):,} actions")
    if model == "setfit":
        P, m, _ = fit_predict_setfit(Xg, Y, Xa, args)
        m.save_pretrained(paths.SETFIT_MODEL)
    else:
        P = fit_predict_tfidf(Xg, Y, Xa)
    source = model
    if args.hybrid:
        f = Path(paths.categorizer_result(f"oof_{model}.csv"))
        if not f.exists():
            raise SystemExit(f"{f} missing - run evaluate first")
        oof = pd.read_csv(f).set_index("slug").loc[d["slug"]]
        best = pick_thresholds(oof[LABELS].to_numpy(float), Y, keyword_matrix(d))   # chosen on all 300 oof rows
        pd.DataFrame([{"category": c, "keyword_weight": w, "threshold": t} for c, (w, t) in zip(LABELS, best)]
                     ).to_csv(paths.categorizer_result(f"thresholds_final_{model}+keywords.csv"), index=False)
        Yh = apply_thresholds(P, best, keyword_matrix(acts))
        source = f"{model}+keywords"
    else:
        Yh = at_least_one(P, args.threshold)
    gold_idx = acts["slug"].isin(d["slug"])
    gmap = d.set_index("slug")[LABELS]
    for i in np.where(gold_idx)[0]:                     # gold labels override predictions
        Yh[i] = gmap.loc[acts.at[i, "slug"]].to_numpy(int)
    out = acts[["slug", "repo", "title"]].copy()
    out["keyword_categories"] = acts["categories"]
    out["setfit_categories"] = [";".join(c for j, c in enumerate(LABELS) if Yh[i, j]) for i in range(len(acts))]
    out["source"] = np.where(gold_idx, "gold", source)
    for j, c in enumerate(LABELS):
        out[f"p_{c}"] = P[:, j].round(3)
    out.to_csv(paths.ACTIONS_SETFIT, index=False)
    kw, nw = keyword_matrix(acts), Yh
    changed = (kw != nw).any(axis=1).mean()
    print(f"\nWrote actions_setfit.csv; categories differ from keywords for {changed:.1%} of actions")
    print(pd.DataFrame({"keywords": kw.sum(0), "new": nw.sum(0)}, index=LABELS).to_string())


def cmd_relabel(args):
    new = pd.read_csv(paths.ACTIONS_SETFIT).set_index("slug")["setfit_categories"].fillna("").to_dict()
    by_repo = pd.read_csv(paths.ACTIONS_SETFIT).assign(k=lambda x: x.repo.str.lower()) \
        .set_index("k")["setfit_categories"].fillna("").to_dict()
    if Path(paths.EXTRA_ACTIONS).exists():               # well-known extras keep their curated labels
        for repo, meta in json.loads(Path(paths.EXTRA_ACTIONS).read_text()).items():
            cats = meta.get("categories") or []
            cats = ";".join("provenance_signing" if c == "provenance" else c for c in cats)
            new.setdefault(meta.get("slug", ""), cats)
            by_repo.setdefault(repo.lower(), cats)
    cats_model = [c for c in LABELS if c != "not_security"]
    if Path(paths.USAGE_EVENTS).exists():
        ue = pd.read_csv(paths.USAGE_EVENTS)
        rcol = next(c for c in ue.columns if c in ("repository", "repo"))
        scol = next((c for c in ue.columns if c in ("slug", "action_slug")), None)
        if scol is None:
            raise SystemExit(f"usage_events.csv has no slug column: {list(ue.columns)}")
        old = pd.read_csv(paths.REPO_CATEGORY_MATRIX)
        mat = pd.DataFrame(0, index=old["repository"], columns=cats_model)
        for repo, slug in zip(ue[rcol], ue[scol]):
            for c in str(new.get(slug, "")).split(";"):
                if c in mat.columns and repo in mat.index:
                    mat.at[repo, c] = 1
        mat.rename_axis("repository").reset_index().to_csv(paths.REPO_CATEGORY_MATRIX_SETFIT, index=False)
        print(f"Wrote repo_category_matrix_setfit.csv ({len(mat):,} repos)")
        print(mat.sum().sort_values(ascending=False).to_string())
    if Path(paths.DEPS_USAGE_EVENTS).exists():
        de = pd.read_csv(paths.DEPS_USAGE_EVENTS)
        de["categories"] = de["action_repo"].str.lower().map(by_repo).fillna(de["categories"])
        de.to_csv(paths.DEPS_USAGE_EVENTS_SETFIT, index=False)
        print("Wrote deps_usage_events_setfit.csv")
    print("\nRetrain:  python src/pipeline/5_metadata_model/train_combined_model.py --cardoen-labels repo_category_matrix_setfit.csv "
          "--deps-events deps_usage_events_setfit.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "merge", "tune", "predict", "relabel"])
    ap.add_argument("--models", default="keywords,tfidf,setfit")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--iterations", type=int, default=20, help="SetFit contrastive pairs per example")
    ap.add_argument("--epochs", type=int, default=20, help="maximum SetFit epochs (early stopping may end sooner)")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop when validation loss has not improved for this many epochs (0 = no early stopping)")
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="share of the training rows held out to watch the loss for early stopping")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora", action="store_true", help="fine-tune with LoRA adapters instead of all weights")
    ap.add_argument("--lora-r", type=int, default=8, help="LoRA rank")
    ap.add_argument("--lora-alpha", type=int, default=16, help="LoRA scaling (alpha)")
    ap.add_argument("--lora-targets", default="query,value", help="BERT layers that get adapters")
    ap.add_argument("--lr", type=float, default=None,
                    help="body learning rate (default: SetFit's 2e-5 for full fine-tuning, 1e-4 with --lora)")
    ap.add_argument("--only-fold", type=int, default=None, help="evaluate: run just this fold (0-based)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _lora, so runs don't overwrite")
    ap.add_argument("--mix-weights", default="0,0.25,0.5,0.75,1",
                    help="ensemble: candidate weights on the first model ('0.5' = fixed even blend)")
    ap.add_argument("--ensemble-of", default="tfidf,setfit",
                    help="tune --models ...,ensemble: the two models whose out-of-fold probabilities are blended")
    ap.add_argument("--hybrid", action="store_true",
                    help="predict: model probability + keyword bonus with per-category thresholds from oof_<model>.csv")
    a = ap.parse_args()
    {"evaluate": cmd_evaluate, "merge": cmd_merge, "tune": cmd_tune, "predict": cmd_predict, "relabel": cmd_relabel}[a.cmd](a)