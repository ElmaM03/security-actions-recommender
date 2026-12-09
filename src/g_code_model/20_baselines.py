"""
Step 20: baselines for the code model. How far do simple methods get with the step 18 findings and
the step 19 file vectors, before we build the transformer?

Rows    : use_main from 17c (Cardoen adopters = 1, non-adopters = 0, snapshot = parent of the cutoff).
Targets : "adopts anything" (adoption) and one 0/1 target per security category (multi-label):
            core      sast, dependency_scanning, provenance_signing, workflow_hardening,
                      dependency_updates, container_scanning
            low-data  secret_scanning, sbom_license        (reported, but n is small)
          iac_scanning is rule-based (checkov), credential_auth / malware / dast are dropped.
          Labels: repo_category_matrix_setfit.csv (TF-IDF + keywords categoriser).

Inputs per snapshot
  emb   step 19 file vectors, mean-pooled: all files, tier-0 files (structure), tier-1 files (source)
  tab   structure (file counts / lines per kind, languages, depth; from step 17's file list)
        + detectors (findings per tool and severity, distinct rules, top zizmor rules, top semgrep
        CWEs, vulnerable packages; a tool that failed is NaN, a tool with nothing to scan is 0)
  No stars, forks or dates (date_only is a control that should stay near AUC 0.5).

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

Splits (no owner is ever in both train and test)
  owner     5-fold cross-validation grouped by owner, stratified by adoption
  temporal  newest 20% of snapshots = test, older = train (test owners removed from train)
Settings
  main            train on Cardoen rows only
  main+deps       also train on the date-matched dependents (use_ablation, weighted by date_weight);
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

Run:  python src/g_code_model/20_baselines.py                 # everything (~10-20 min on a laptop)
      python src/g_code_model/20_baselines.py --quick         # owner split, main setting only
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, code_embed.py, detectors.py)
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

CORE = ["sast", "dependency_scanning", "provenance_signing", "workflow_hardening",
        "dependency_updates", "container_scanning"]
LOW = ["secret_scanning", "sbom_license"]
HEADS = CORE + LOW
TARGETS = ["adoption"] + HEADS
KINDS = ["workflow", "other_ci", "manifest", "lockfile", "container", "iac", "security_config", "build",
         "readme", "docs", "source", "test", "config", "other"]
RULE_TOOL = {"sast": "semgrep", "dependency_scanning": "osv_scanner", "dependency_updates": "osv_scanner",
             "sbom_license": "osv_scanner", "container_scanning": "hadolint",
             "workflow_hardening": "zizmor", "secret_scanning": "gitleaks"}      # provenance: no detector
MODELS = ["popularity", "date_only", "rules", "likeness_train", "likeness_ref",
          "lr_emb", "gbm_tab", "gbm_emb", "gbm_all", "lr_all"]
SEED = 42
# numpy 2.0 with Apple's Accelerate prints false "encountered in matmul" warnings (results are finite)
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


# --------------------------------------------------------------------------- data
def owner(repo):
    return repo.split("/")[0].lower()


def load_rows(args):
    """Main, ablation-dependent and reference rows, each snapshot once, with labels."""
    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    cs = cs[(cs.use_main == 1) | (cs.use_ablation == 1) | (cs.use_reference == 1)]
    cs = cs.drop_duplicates(["repository", "cutoff_commit"]).reset_index(drop=True)
    cs["role"] = np.where(cs.use_main == 1, "main", np.where(cs.use_ablation == 1, "dep", "ref"))
    cs["owner"] = cs.repository.map(owner)

    mat = pd.read_csv(paths.find(args.labels)).drop_duplicates("repository").set_index("repository")
    mat = mat.reindex(columns=HEADS).fillna(0).astype(int)

    ev = pd.read_csv(paths.DEPS_USAGE_EVENTS_SETFIT, dtype=str)
    ev = ev[ev.status == "ok"]
    ev = ev.assign(cat=ev.categories.fillna("").str.split(r"[;|,]")).explode("cat")
    ev["cat"] = ev.cat.str.strip()
    ev = ev[ev.cat.isin(HEADS)]
    at_commit = ev.groupby(["repository", "adopt_commit"]).cat.agg(set).to_dict()
    any_commit = ev.groupby("repository").cat.agg(set).to_dict()

    Y = np.zeros((len(cs), len(TARGETS)), dtype=int)
    for i, r in enumerate(cs.itertuples()):
        groups = str(r.group).split("+")
        if "adopters" in groups and r.repository in mat.index:
            Y[i, 1:] = mat.loc[r.repository].values
        elif "dependents" in groups:
            cats = at_commit.get((r.repository, r.cutoff_commit)) or any_commit.get(r.repository, set())
            Y[i, 1:] = [int(h in cats) for h in HEADS]
        Y[i, 0] = int(r.label == 1)
    return cs, Y


def _unit_mean(v, dim):
    if len(v) == 0:
        return np.zeros(dim, np.float32)
    m = v.mean(0)
    n = np.linalg.norm(m)
    return m / n if n > 0 else m


def load_pooled(emb_dir, keys):
    """{(repo, cutoff): [mean all files | mean tier 0 | mean tier 1]} from the step 19 shards."""
    want, out, dim = set(keys), {}, None
    for j in sorted(Path(emb_dir).glob("shard_*.json")):
        npz = j.with_suffix(".npz")
        if not npz.exists():
            continue
        V = None
        for e in json.loads(j.read_text()):
            k = (e["repository"], e["cutoff_commit"])
            if k not in want or k in out:
                continue
            if V is None:
                V = np.load(npz)["vectors"].astype(np.float32)
                dim = V.shape[1]
            v = V[e["start"]:e["end"]]
            tier = np.array([f["tier"] for f in e["files"]])
            out[k] = np.concatenate([_unit_mean(v, dim), _unit_mean(v[tier == 0], dim),
                                     _unit_mean(v[tier == 1], dim)])
    return out, dim


def structure_features(keys):
    want, rows = set(keys), {}
    with open(paths.SNAPSHOT_FILES) as fh:
        for line in fh:
            r = json.loads(line)
            k = (r["repository"], r["cutoff_commit"])
            if k not in want or k in rows or not r.get("files"):
                continue
            files = r["files"]
            cnt = Counter(f["kind"] for f in files)
            lines = defaultdict(int)
            for f in files:
                lines[f["kind"]] += f.get("lines") or 0
            langs = Counter(f["lang"] for f in files if f["kind"] == "source" and f["lang"])
            d = {"n_files": len(files), "max_depth": max(f["path"].count("/") for f in files),
                 "n_langs": len(langs), "top_lang": langs.most_common(1)[0][0] if langs else ""}
            d.update({f"n_{kd}": cnt.get(kd, 0) for kd in KINDS})
            d.update({f"lines_{kd}": lines.get(kd, 0) for kd in ("source", "test", "config", "docs")})
            rows[k] = d
    return rows


def detector_features(keys, top_rules=15):
    """Counts per tool / severity / rule; failed tool -> NaN, nothing to scan -> 0."""
    want = set(keys)
    runs = pd.read_csv(paths.DETECTOR_RUNS, dtype=str).drop_duplicates(
        ["repository", "cutoff_commit"], keep="last").set_index(["repository", "cutoff_commit"])
    per, df_z, df_c = {}, Counter(), Counter()
    with open(paths.DETECTOR_FINDINGS) as fh:
        for line in fh:
            r = json.loads(line)
            k = (r["repository"], r["cutoff_commit"])
            if k not in want:
                continue
            c, rules, pkgs = Counter(), defaultdict(set), set()
            for f in r["findings"]:
                t = f["tool"].replace("-", "_")
                c[f"{t}_n"] += 1
                if f["severity"] in ("high", "medium"):
                    c[f"{t}_{f['severity']}"] += 1
                rules[t].add(f["rule"])
                if t == "zizmor":
                    c["z:" + f["rule"]] += 1
                elif t == "semgrep":
                    for w in f.get("cwe") or []:
                        c["cwe:" + str(w).split(":")[0].strip()] += 1
                elif t == "osv_scanner":
                    pkgs.add((f.get("ecosystem"), f.get("package")))
            for t, s in rules.items():
                c[f"{t}_rules"] = len(s)
            c["osv_scanner_pkgs"] = len(pkgs)
            df_z.update({x for x in c if x.startswith("z:")})
            df_c.update({x for x in c if x.startswith("cwe:")})
            per[k] = c                                              # last line wins (reruns)
    extra = [x for x, _ in df_z.most_common(top_rules)] + [x for x, _ in df_c.most_common(top_rules)]
    base = []
    for t in detectors.ALL_TOOLS:
        t = t.replace("-", "_")
        base += [f"{t}_n", f"{t}_high", f"{t}_medium", f"{t}_rules"]
    base.append("osv_scanner_pkgs")
    rows = {}
    for k in keys:
        if k not in per or k not in runs.index:
            continue
        c, run = per[k], runs.loc[k]
        d = {col: float(c.get(col, 0)) for col in base + extra}
        for t in detectors.ALL_TOOLS:
            t = t.replace("-", "_")
            st = run.get(f"{t}_status")
            d[f"{t}_ran"] = 1.0 if st == "ok" else 0.0
            d[f"{t}_failed"] = 1.0 if st in ("error", "timeout") else 0.0
            if d[f"{t}_failed"]:
                for col in d:
                    if col.startswith(t + "_") and col not in (f"{t}_ran", f"{t}_failed"):
                        d[col] = np.nan
                if t == "zizmor":
                    d.update({x: np.nan for x in extra if x.startswith("z:")})
                if t == "semgrep":
                    d.update({x: np.nan for x in extra if x.startswith("cwe:")})
        rows[k] = d
    return rows


def build_features(cs, emb_dir):
    keys = list(zip(cs.repository, cs.cutoff_commit))
    t0 = time.time()
    pooled, dim = load_pooled(emb_dir, keys)
    struct = structure_features(keys)
    det = detector_features(keys)
    have = [k in pooled and k in struct and k in det for k in keys]
    print(f"features: {sum(have):,}/{len(keys):,} snapshots have vectors + file list + findings "
          f"({time.time() - t0:.0f}s)")
    lost = cs.loc[~np.array(have)].groupby("role").size().to_dict()
    if lost:
        print("  missing (dropped):", lost)
    cs = cs.loc[have].reset_index(drop=True)
    keys = list(zip(cs.repository, cs.cutoff_commit))
    E = np.stack([pooled[k] for k in keys]).astype(np.float32)
    raw = pd.DataFrame([{**struct[k], **det[k]} for k in keys])
    return cs, np.array(have), E, dim, raw


def tab_matrix(raw, cs):
    """Numeric table: log1p counts, top-language one-hot (top 12 languages of the main rows)."""
    top = cs.loc[cs.role == "main"].pipe(lambda d: raw.loc[d.index, "top_lang"]).replace("", np.nan) \
        .value_counts().index[:12]
    X = raw.drop(columns=["top_lang"]).copy()
    for col in X.columns:
        if not (col.endswith("_ran") or col.endswith("_failed")):
            X[col] = np.log1p(X[col])
    for lang in top:
        X[f"lang_{lang}"] = (raw.top_lang == lang).astype(float)
    return X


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
    out = {m: np.zeros((len(te), len(TARGETS))) for m in MODELS}

    pop = np.array([np.average(Y[tr, 1 + j], weights=W[tr]) for j in range(len(HEADS))])
    pop_adopt = np.average(Y[tr, 0], weights=W[tr])
    out["popularity"][:, 0] = pop_adopt
    out["popularity"][:, 1:] = pop

    Ea = E[:, :dim]                                     # mean of all files: used for likeness
    so_tr = own[te][:, None] == own[tr][None, :]
    so_ref = own[te][:, None] == own[ref][None, :]
    ad = Y[tr, 0] == 1
    out["likeness_train"][:, 0] = likeness(Ea[te], Ea[tr], ad, so_tr) - likeness(Ea[te], Ea[tr], ~ad, so_tr)
    for j in range(len(HEADS)):
        out["likeness_train"][:, 1 + j] = likeness(Ea[te], Ea[tr], Y[tr, 1 + j] == 1, so_tr)
        out["likeness_ref"][:, 1 + j] = likeness(Ea[te], Ea[ref], Y[ref, 1 + j] == 1, so_ref)
    out["likeness_ref"][:, 0] = out["likeness_ref"][:, 1:].max(1)
    out["rules"][:, 1:] = rule_scores(raw.iloc[te], pop)
    out["rules"][:, 0] = out["rules"][:, 1:].max(1)

    pca = PCA(64, random_state=SEED).fit(E[tr])
    Ep = pca.transform(E)
    date = ctx["date"][:, None]
    feats = {"date_only": ("gbm", date), "lr_emb": ("lr", E), "gbm_tab": ("gbm", X),
             "gbm_emb": ("gbm", Ep), "gbm_all": ("gbm", np.hstack([Ep, X])),
             "lr_all": ("lr", np.hstack([E, X]))}
    for name, (kind, F) in feats.items():
        for j in range(len(TARGETS)):
            out[name][:, j] = fit_score(kind, F[tr], Y[tr, j], W[tr], F[te])
    return out


# --------------------------------------------------------------------------- metrics
def _auc(y, s, fn):
    return fn(y, s) if 0 < y.sum() < len(y) else np.nan


def ranking(S, Ytrue, pop):
    keep = (Ytrue[:, 0] == 1) & (Ytrue[:, 1:].sum(1) > 0)
    S, Yh = S[keep, 1:] + 1e-9 * pop, Ytrue[keep, 1:]           # popularity breaks exact ties
    order = np.argsort(-S, axis=1, kind="stable")
    r = np.take_along_axis(Yh, order, 1)
    return {"mrr": (1.0 / (r.argmax(1) + 1)).mean(), "hit@1": r[:, 0].mean(),
            "hit@3": r[:, :3].max(1).mean(), "recall@3": (r[:, :3].sum(1) / Yh.sum(1)).mean(),
            "n_ranked": int(keep.sum())}


def overall(S, Ytrue, pop):
    m = {"adopt_roc_auc": _auc(Ytrue[:, 0], S[:, 0], roc_auc_score),
         "adopt_pr_auc": _auc(Ytrue[:, 0], S[:, 0], average_precision_score)}
    aucs = [_auc(Ytrue[:, 1 + HEADS.index(h)], S[:, 1 + HEADS.index(h)], roc_auc_score) for h in CORE]
    m["core_macro_roc_auc"] = np.nanmean(aucs)
    m.update(ranking(S, Ytrue, pop))
    return m


def bootstrap(S, Ytrue, pop, n=300):
    rng = np.random.default_rng(SEED)
    draws = defaultdict(list)
    for _ in range(n):
        i = rng.integers(0, len(S), len(S))
        for k, v in overall(S[i], Ytrue[i], pop).items():
            draws[k].append(v)
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in draws.items()}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None, help="step 19 output (default data/embeddings/codet5p_256)")
    ap.add_argument("--out-dir", default=paths.code_result("baselines"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="owner split, main setting only, no CIs")
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--min-main", type=int, default=1000, help="stop if fewer main snapshots have vectors")
    args = ap.parse_args()
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cs, Y = load_rows(args)
    cs, have, E, dim, raw = build_features(cs, emb_dir)
    Y = Y[have]
    if (cs.role == "main").sum() < args.min_main:
        raise SystemExit(f"Only {(cs.role == 'main').sum()} main snapshots have vectors: let step 19 finish first.")
    X = tab_matrix(raw, cs).values.astype(np.float32)
    W = np.where(cs.role == "dep", cs.date_weight.fillna(1.0), 1.0).astype(float)
    date = pd.to_datetime(cs.snapshot_date, utc=True)
    date_num = (date.dt.year + date.dt.dayofyear / 366).values.astype(float)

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
          f"tab {X.shape[1]} cols")
    print("positives in main:", {h: int(Ym[:, 1 + j].sum()) for j, h in enumerate(HEADS)})

    ctx = {"E": E, "X": X, "Y": Y, "W": W, "raw": raw, "cs": cs, "dim": dim, "ref_idx": ref_idx,
           "date": date_num}

    # splits as (train, test) index arrays into the full table; train never includes test owners
    own = cs.owner.values
    splits = {}
    sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    splits["owner"] = [(main_idx[a], main_idx[b]) for a, b in sgk.split(main_idx, Ym[:, 0], own[main_idx])]
    if not args.quick:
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
                ci = bootstrap(S[m][te], Y[te], pop) if (split == "owner" and not (args.quick or args.no_ci)) else {}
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
                if split == "owner":
                    for j, t in enumerate(TARGETS):
                        oof_rows.append(pd.DataFrame({"repository": cs.repository.values[te],
                                                      "cutoff_commit": cs.cutoff_commit.values[te],
                                                      "setting": setting, "model": m, "target": t,
                                                      "y": Y[te, j], "score": S[m][te, j]}))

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
    pc = pc[(pc.setting == "main") & (pc.split == "owner")].pivot(index="model", columns="target", values="roc_auc")
    print("\n== per-category ROC-AUC (main / owner)")
    print(pc.reindex(MODELS)[TARGETS].round(3).to_string())
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
