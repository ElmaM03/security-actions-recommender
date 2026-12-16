"""Shared data loading, features and metrics of the code model (src/pipeline/7_code_model/).

Rows, labels, the repo-level [TAB] table and the evaluation metrics, all exactly as the baselines
(baselines.py) use them. The transformer (train_transformer.py, src/lib/file_transformer.py), the explanations,
the final model and the live recommender import them from here, so every step works on identical
rows, folds and metrics.
"""
import json
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import detectors
import paths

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
SEED = 42
# numpy 2.0 with Apple's Accelerate prints false "encountered in matmul" warnings (results are finite)
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


# --------------------------------------------------------------------------- data
def owner(repo):
    return repo.split("/")[0].lower()


# --------------------------------------------------------------------------- splits
HOLDOUT_SPLITS = ("test", "backtest")


def holdout_splits(main_idx, Y, own, date_num, test_frac=0.2, backtest_frac=0.1, seed=SEED):
    """The 70/20/10 design for the full sample, as {"test": [(train, test)], "backtest": [(train, backtest)]}.

    backtest  the newest `backtest_frac` of rows by snapshot date: a model trained on the past, checked on
              repos just before they adopted later (the prof's backtest). Its owners are removed from the
              rest, so no owner is in both.
    test      `test_frac` of all rows, drawn from the older rows by owner (StratifiedGroupKFold), stratified
              on the rarest category each repo adopted (0 = non-adopter), so rare categories land in both.
    train     everything else. Both splits share the same training rows; early stopping takes its own
              validation part from them (file_transformer.train_one).
    """
    thr = np.quantile(date_num[main_idx], 1 - backtest_frac)
    bt = main_idx[date_num[main_idx] >= thr]
    rest = main_idx[(date_num[main_idx] < thr) & ~np.isin(own[main_idx], own[bt])]
    # stratum = rarest adopted category (by count in `rest`), 0 for non-adopters
    pos = Y[rest, 1:].sum(0)
    order = np.argsort(pos)                                  # rarest first
    strat = np.zeros(len(rest), int)
    for rank, j in enumerate(order[::-1], 1):                # common first, so rarer ones overwrite
        strat[Y[rest, 1 + j] == 1] = len(order) + 1 - rank
    strat[(Y[rest, 0] == 1) & (strat == 0)] = len(order) + 1  # adopter of an unlisted category
    # k folds with 2 of them as test gives test_frac of ALL rows: 2/k = test_frac * n_main / n_rest
    k = max(3, int(round(2 * len(rest) / (test_frac * len(main_idx)))))
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = [b for _, b in sgk.split(rest, strat, own[rest])]
    te = rest[np.concatenate(folds[:2])]
    tr = rest[np.concatenate(folds[2:])]
    return {"test": [(tr, te)], "backtest": [(tr, bt)]}, thr


# learning curve (baselines.py and train_transformer.py --learning-curve use the same subsets)
LC_SIZES = "1000,2782,5000,10000"


def owner_subset(tr, own, n, rng):
    """Whole owners from tr, in random order, until at least n rows (no owner is split)."""
    owners = rng.permutation(np.unique(own[tr]))
    by_owner = pd.Series(np.arange(len(tr))).groupby(own[tr]).apply(list)
    take, total = [], 0
    for o in owners:
        if total >= n:
            break
        take.extend(by_owner[o])
        total += len(by_owner[o])
    return tr[np.sort(take)]


def lc_subsets(tr, own, sizes, repeats):
    """(size, repeat, training rows) for every learning-curve point; the full training set runs once."""
    full = len(tr)
    for size in sorted({min(s, full) for s in sizes} | {full}):
        for r in range(1 if size == full else repeats):
            yield size, r, (tr if size == full else owner_subset(tr, own, size, np.random.default_rng(SEED + r)))


def lc_rows(S, Ytrue, pop, base):
    """Learning-curve rows (adoption, core macro, ranking and per-category AUC) for one model and split."""
    res = overall(S, Ytrue, pop)
    out = [{**base, "metric": k, "value": res[k]} for k in ("adopt_roc_auc", "core_macro_roc_auc", "mrr", "recall@3")]
    out += [{**base, "metric": f"roc_auc_{t}", "value": _auc(Ytrue[:, j], S[:, j], roc_auc_score)}
            for j, t in enumerate(TARGETS[1:], 1)]
    return out


def plot_learning_curve(lc, path, models):
    """Core macro ROC-AUC against training size, test and backtest side by side (mean +- sd over repeats)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ("test", "backtest")):
        t = lc[(lc.split == split) & (lc.metric == "core_macro_roc_auc")]
        for m in models:
            g = t[t.model == m].groupby("size").value
            if len(g.mean()):
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, marker="o",
                            capsize=3, label=m, lw=2.5 if m == "transformer" else 1.5)
        ax.set_xscale("log")
        ax.set_title(f"{split}: core macro ROC-AUC")
        ax.set_xlabel("training repositories (log scale)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ROC-AUC")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_learning_curve(lc, models):
    import pandas as pd
    pd.set_option("display.width", 160)
    for split in ("test", "backtest"):
        for metric in ("core_macro_roc_auc", "adopt_roc_auc"):
            t = lc[(lc.split == split) & (lc.metric == metric)]
            g = t.groupby(["size", "model"]).value
            mean, sd = g.mean().unstack(), g.std().unstack()
            cols = [m for m in models if m in mean.columns]
            print(f"\n== {split} / {metric}: mean over repeats (sd in brackets)")
            print(mean[cols].round(3).astype(str).add(" (").add(sd[cols].round(3).fillna(0).astype(str))
                  .add(")").to_string())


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
    """{(repo, cutoff): [mean all files | mean tier 0 | mean tier 1]} from the embed_files.py shards."""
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
