"""
explanations.py: explanations, and a check of whether the transformer's attention can be trusted.

For every test snapshot of train_transformer.py's owner folds (same folds, same training seed) it:
  1. retrains the train_transformer.py transformer on the fold's training rows (1 seed by default),
  2. scores the repo, and records the [REPO] token's attention over the files,
  3. removes each file in turn and scores again ("leave one out"). The drop in a category's
     probability is that file's real importance for that category. All removals of a repo run as
     one batch, so this costs one forward pass per file.
  4. also blanks the [TAB] token (sets it to the average repo) to see how much the repo table matters,
  5. writes an explanation for the top 3 recommended categories:
       - the files whose removal lowers the score most, with the scanner findings in them
       - the 3 most similar training repos (other owners) that adopted that category

Then it asks whether attention is a faithful explanation, per category:
  top1_agree      how often the most-attended file is also the file whose removal hurts most
  chance          the same if a file were picked at random (mean of 1/n_files)
  drop_top_att    mean drop when removing the most-attended file
  drop_random     mean drop when removing a random file
  drop_top_loo    mean drop when removing the most important file (upper bound)
  spearman        median rank correlation between attention and removal drop, per repo
and which kind of file is most important for repos that really adopted each category
(e.g. is it a Dockerfile for container_scanning?).

Output (results/code_model/explanations/):
  explanations.jsonl.gz   one line per test snapshot: probabilities, top 3 categories, files, findings,
                          similar repos, how much the repo table mattered
  faithfulness.csv        per category: the numbers above
  kind_importance.csv     per category: mean drop when all files of one kind are removed
  per_repo.csv.gz         per (snapshot, target): agreement, drops, Spearman (for later analysis)

Holdout mode (--holdout): the full-sample 70/20/10 design of train_transformer.py --splits holdout. One model is
trained on the shared training rows (the same seed as that run's first model) and explains every test and backtest
snapshot; the "fold" column then says test or backtest. Output: results/code_model/bigger_set_take2/explanations/.

Run:  python src/pipeline/7_code_model/explanations.py --max-folds 1 --limit 30      # quick test
      python src/pipeline/7_code_model/explanations.py --holdout                     # full sample (~1-1.5 h)
      python src/pipeline/7_code_model/explanations.py                               # all 5 folds (~25 min)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import code_embed  # noqa: E402
import argparse
import gzip
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

# train_transformer.py (model, training, per-file inputs) and through it baselines.py (rows, labels, folds, table)
import code_features as B  # noqa: E402   rows, labels, [TAB] table, metrics (src/lib/code_features.py)
import file_transformer as T  # noqa: E402   the train_transformer.py model and its inputs (src/lib/file_transformer.py)

SEV = {"high": 0, "medium": 1, "low": 2, "info": 3}


def findings_detail(keys, per_file=5):
    """{key: {path: [{tool, rule, line, severity}, ...]}} (most severe first, at most per_file)."""
    want, out = set(keys), {}
    with open(paths.DETECTOR_FINDINGS) as fh:
        for line in fh:
            r = json.loads(line)
            k = (r["repository"], r["cutoff_commit"])
            if k not in want:
                continue
            d = defaultdict(list)
            for f in r["findings"]:
                d[f["path"]].append({"tool": f["tool"], "rule": f["rule"], "line": f.get("line"),
                                     "severity": f["severity"]})
            out[k] = {p: sorted(v, key=lambda x: SEV.get(x["severity"], 9))[:per_file] for p, v in d.items()}
    return out


@torch.no_grad()
def explain_repo(model, i, ctx, device, chunk=96):
    """Probabilities, attention over files, leave-one-out drops [n_files, n_targets], [TAB] drop."""
    V, M, _ = ctx["data"][i]
    n = len(V)
    emb = torch.from_numpy(V.astype(np.float32)).to(device)
    meta = torch.from_numpy(M).to(device)
    tab = ctx["tab"]
    t = torch.from_numpy(tab[i:i + 1]).to(device) if tab is not None else None

    def run(e, m, tt, need=False):
        pad = torch.zeros(e.shape[0], e.shape[1], dtype=torch.bool, device=device)
        out, _, w = model(e, m, pad, tt, need_weights=need)
        return torch.sigmoid(out - model.logit_shift).cpu().numpy(), w

    p_full, w = run(emb[None], meta[None], t, need=True)
    p_full = p_full[0]
    att = w[0, 0, model.n_special:].cpu().numpy()
    if n == 1:                                                    # nothing to compare with
        return p_full, att, np.zeros((1, len(p_full))), \
            (p_full - run(emb[None], meta[None], torch.zeros_like(t))[0][0] if t is not None else None)
    idx = np.arange(n)[None].repeat(n, 0)[~np.eye(n, dtype=bool)].reshape(n, n - 1)   # row k = all but file k
    drops = []
    for s in range(0, n, chunk):
        ii = torch.from_numpy(idx[s:s + chunk]).to(device)
        p, _ = run(emb[ii], meta[ii], t.expand(len(ii), -1) if t is not None else None)
        drops.append(p_full[None] - p)
    drops = np.concatenate(drops)
    tab_drop = p_full - run(emb[None], meta[None], torch.zeros_like(t))[0][0] if t is not None else None
    return p_full, att, drops, tab_drop


@torch.no_grad()
def group_drops(model, i, ctx, device, kinds_i, att, p_full, rng, frac=0.1, n_random=3):
    """Remove GROUPS of files at once, because one file alone rarely matters:
         kind:<k>   all files of one kind (all Dockerfiles, all workflows, all source, ...)
         top_att    the most-attended 10% of files
         random     10% random files (mean of n_random draws)
       Returns {name: drop per target} and {kind: number of files}."""
    V, M, _ = ctx["data"][i]
    n = len(V)
    kcount = Counter(kinds_i)
    variants, names = [], []
    for kd in kcount:
        variants.append([r for r in range(n) if kinds_i[r] != kd])
        names.append("kind:" + kd)
    k = max(1, int(round(frac * n)))
    if n > k:
        top = set(np.argsort(-att)[:k].tolist())
        variants.append([r for r in range(n) if r not in top])
        names.append("top_att")
        for x in range(n_random):
            drop_set = set(rng.choice(n, size=k, replace=False).tolist())
            variants.append([r for r in range(n) if r not in drop_set])
            names.append(f"random{x}")
    L = max(1, max(len(v) for v in variants))
    emb = np.zeros((len(variants), L, V.shape[1]), np.float32)
    meta = np.zeros((len(variants), L, M.shape[1]), np.float32)
    pad = np.ones((len(variants), L), bool)
    for b, v in enumerate(variants):
        emb[b, :len(v)], meta[b, :len(v)], pad[b, :len(v)] = V[v], M[v], False
    pad[pad.all(1), 0] = False             # a variant with no files left: keep one zero token unmasked
    tab = ctx["tab"]
    t = torch.from_numpy(np.repeat(tab[i:i + 1], len(variants), 0)).to(device) if tab is not None else None
    out, _, _ = model(torch.from_numpy(emb).to(device), torch.from_numpy(meta).to(device),
                      torch.from_numpy(pad).to(device), t)
    p = torch.sigmoid(out - model.logit_shift).cpu().numpy()
    res = {nm: p_full - p[b] for b, nm in enumerate(names)}
    rnd = [res.pop(f"random{x}") for x in range(n_random) if f"random{x}" in res]
    if rnd:
        res["random"] = np.mean(rnd, 0)
    return res, dict(kcount)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--out-dir", default=None,
                    help="default results/code_model/explanations/ (bigger_set_take2/explanations/ with --holdout)")
    ap.add_argument("--holdout", action="store_true",
                    help="full-sample 70/20/10 split: explain the holdout test and backtest snapshots")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="explain only the first N test repos per fold")
    ap.add_argument("--top-categories", type=int, default=3)
    ap.add_argument("--top-files", type=int, default=3)
    ap.add_argument("--device", default=None, help="for training (default: best available)")
    ap.add_argument("--explain-device", default="cpu",
                    help="for the leave-one-out passes (cpu: Apple's MPS crashes on these batch shapes)")
    # training settings: the same defaults as train_transformer.py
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
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    out_dir = Path(args.out_dir or paths.code_result("bigger_set_take2/explanations" if args.holdout
                                                      else "explanations"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # the same rows, table and folds as baselines.py and train_transformer.py
    cs, Y = B.load_rows(args)
    cs, have, E, dim, raw = B.build_features(cs, emb_dir)
    Y = Y[have]
    X = B.tab_matrix(raw, cs).values.astype(np.float32)
    main_idx = np.flatnonzero(cs.role == "main")
    keys = list(zip(cs.repository, cs.cutoff_commit))
    own = cs.owner.values
    Ea = E[:, :dim]                                                     # mean of all files, length 1

    mkeys = [keys[i] for i in main_idx]
    files = T.load_files(emb_dir, mkeys)
    finds = T.file_findings(mkeys)
    lang_count = pd.Series([f.get("lang") or "" for k in mkeys for f in files[k][1]]).value_counts()
    langs = [l for l in lang_count.index if l][:20]
    mdata, _ = T.build_file_inputs(mkeys, files, finds, langs)
    kinds = {k: [f["kind"] for f in files[k][1]] for k in mkeys}
    del files, finds
    data = [None] * len(cs)
    for i, d in zip(main_idx, mdata):
        data[i] = d
    detail = findings_detail(mkeys)
    print(f"{len(main_idx):,} snapshots ready; device {device}")

    if args.holdout:
        date = pd.to_datetime(cs.snapshot_date, utc=True)
        date_num = (date.dt.year + date.dt.dayofyear / 366).values.astype(float)
        hs, _ = B.holdout_splits(main_idx, Y, own, date_num)
        folds = [(s, *hs[s][0]) for s in B.HOLDOUT_SPLITS]           # (name, train, test): same training rows
    else:
        sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=B.SEED)
        folds = [(f, main_idx[a], main_idx[b])
                 for f, (a, b) in enumerate(sgk.split(main_idx, Y[main_idx, 0], own[main_idx]), 1)]
        folds = folds[:args.max_folds] if args.max_folds else folds

    H = len(B.HEADS)
    per_rows, kind_rows = [], []
    rng = np.random.default_rng(B.SEED)
    fexp = gzip.open(out_dir / "explanations.jsonl.gz", "wt")
    trained = {}
    for f, tr, te in folds:
        t0 = time.time()
        mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
        tab = np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
        ctx = {"Y": Y, "data": data, "tab": tab, "own": own, "intent": np.full(len(cs), -1), "n_intent": 0}
        key = hash(tr.tobytes())                 # holdout: test and backtest share one model
        if key not in trained:
            seed = B.SEED + 100 * (1 if args.holdout else f)
            trained[key] = T.train_one(ctx, tr, seed, args, device, lambda s: None).to(args.explain_device)
        model = trained[key]
        print(f"[fold {f}/{len(folds)}] model ready after {time.time() - t0:.0f}s; explaining "
              f"{min(len(te), args.limit or len(te)):,} repos", flush=True)
        te = te[:args.limit] if args.limit else te
        t1 = time.time()
        for n_done, i in enumerate(te, 1):
            p, att, drops, tab_drop = explain_repo(model, i, ctx, args.explain_device)
            k = keys[i]
            paths_i, kinds_i, det = data[i][2], kinds[k], detail.get(k, {})
            n = len(paths_i)
            gd, kcount = group_drops(model, i, ctx, args.explain_device, kinds_i, att, p, rng)
            for nm, dv in gd.items():
                if nm.startswith("kind:"):
                    for j, tname in enumerate(B.TARGETS):
                        kind_rows.append({"target": tname, "kind": nm[5:], "n_files": kcount[nm[5:]],
                                          "y": int(Y[i, j]), "drop": float(dv[j])})

            # faithfulness of attention, per target
            for j, tname in enumerate(B.TARGETS):
                d = drops[:, j]
                top_att, top_loo = int(np.argmax(att)), int(np.argmax(d))
                rho = spearmanr(att, d).correlation if n >= 3 and np.ptp(d) > 0 else np.nan
                per_rows.append({"repository": k[0], "cutoff_commit": k[1], "fold": f, "target": tname,
                                 "y": int(Y[i, j]), "p": float(p[j]), "n_files": n,
                                 "top1_agree": int(top_att == top_loo), "chance": 1.0 / n,
                                 "drop_top_att": float(d[top_att]), "drop_random": float(d.mean()),
                                 "drop_top_loo": float(d[top_loo]), "spearman": rho,
                                 "tab_drop": float(tab_drop[j]), "top_loo_kind": kinds_i[top_loo],
                                 "drop_top10_att": float(gd["top_att"][j]) if "top_att" in gd else np.nan,
                                 "drop_top10_random": float(gd["random"][j]) if "random" in gd else np.nan})

            # explanation for the top recommended categories
            cats = np.argsort(-p[1:])[:args.top_categories]
            expl = []
            for c in cats:
                j = 1 + c
                kd = sorted(((nm[5:], dv[j]) for nm, dv in gd.items() if nm.startswith("kind:")),
                            key=lambda x: -x[1])
                kd = [(x, v) for x, v in kd if v > 0.005][:3]
                top_kinds = {x for x, _ in kd[:1]}
                order = sorted(range(n), key=lambda r: (kinds_i[r] not in top_kinds, -drops[r, j]))
                order = [r for r in order if drops[r, j] > 1e-4][:args.top_files]
                pool = tr[(Y[tr, j] == 1) & (own[tr] != own[i])]
                sims = Ea[pool] @ Ea[i] if len(pool) else np.array([])
                near = pool[np.argsort(-sims)[:3]] if len(pool) else []
                expl.append({
                    "category": B.HEADS[c], "p": round(float(p[j]), 4), "adopted": int(Y[i, j]),
                    "repo_table_drop": round(float(tab_drop[j]), 4),
                    "kinds": [{"kind": x, "n_files": kcount[x], "drop": round(float(v), 4)} for x, v in kd],
                    "files": [{"path": paths_i[r], "kind": kinds_i[r], "drop": round(float(drops[r, j]), 4),
                               "attention": round(float(att[r]), 4), "findings": det.get(paths_i[r], [])}
                              for r in order],
                    "similar_repos": [{"repository": cs.repository[s], "similarity": round(float(Ea[s] @ Ea[i]), 3)}
                                      for s in near]})
            fexp.write(json.dumps({"repository": k[0], "cutoff_commit": k[1], "fold": f,
                                   "p_adoption": round(float(p[0]), 4), "adopted": int(Y[i, 0]),
                                   "n_files": n, "top_attention": [paths_i[r] for r in np.argsort(-att)[:5]],
                                   "recommendations": expl}) + "\n")
            if n_done % 100 == 0:
                print(f"    {n_done}/{len(te)} repos  ({time.time() - t1:.0f}s)", flush=True)
        print(f"[fold {f}/{len(folds)}] done in {time.time() - t0:.0f}s", flush=True)
    fexp.close()

    pr = pd.DataFrame(per_rows)
    pr.to_csv(out_dir / "per_repo.csv.gz", index=False)
    multi = pr[pr.n_files >= 2]
    faith = multi.groupby("target").agg(
        n=("top1_agree", "size"), top1_agree=("top1_agree", "mean"), chance=("chance", "mean"),
        drop_top_att=("drop_top_att", "mean"), drop_random=("drop_random", "mean"),
        drop_top_loo=("drop_top_loo", "mean"), spearman=("spearman", "median"),
        drop_top10_att=("drop_top10_att", "mean"), drop_top10_random=("drop_top10_random", "mean"),
        tab_drop=("tab_drop", "mean")).reindex(B.TARGETS)
    multi = multi.assign(att_beats_random=(multi.drop_top10_att > multi.drop_top10_random).astype(float))
    faith["att_beats_random"] = multi.groupby("target").att_beats_random.mean().reindex(B.TARGETS)
    faith.to_csv(out_dir / "faithfulness.csv")
    if args.holdout:                          # the same table per split (test, backtest)
        bys = multi.groupby(["fold", "target"]).agg(
            n=("top1_agree", "size"), top1_agree=("top1_agree", "mean"), chance=("chance", "mean"),
            drop_top_att=("drop_top_att", "mean"), drop_random=("drop_random", "mean"),
            drop_top_loo=("drop_top_loo", "mean"), spearman=("spearman", "median"),
            drop_top10_att=("drop_top10_att", "mean"), drop_top10_random=("drop_top10_random", "mean"),
            tab_drop=("tab_drop", "mean"), att_beats_random=("att_beats_random", "mean"))
        bys.to_csv(out_dir / "faithfulness_by_split.csv")
    kr = pd.DataFrame(kind_rows)
    # which kinds of files matter for repos that really adopted each category: mean drop when all
    # files of that kind are removed (only repos that have such files; kinds seen in >= 10 repos)
    kinds_df = (kr[kr.y == 1].groupby(["target", "kind"]).drop.agg(["mean", "size"])
                .rename(columns={"mean": "mean_drop", "size": "n_repos"}).reset_index())
    kinds_df = kinds_df[kinds_df.n_repos >= 10].sort_values(["target", "mean_drop"], ascending=[True, False])
    kinds_df.to_csv(out_dir / "kind_importance.csv", index=False)

    pd.set_option("display.width", 160)
    print("\n== Is attention a faithful explanation?  (repos with >= 2 files)")
    print(faith.round(4).to_string())
    print("\n== Which kinds of files matter? mean drop when ALL files of a kind are removed "
          "(true adopters; top 3)")
    for tname in B.TARGETS:
        s = kinds_df[kinds_df.target == tname].head(3)
        print(f"  {tname:20} " + "  ".join(f"{r.kind} {r.mean_drop:+.3f}" for r in s.itertuples()))

    # two readable examples: true adopters with a confident, correct top category
    ex = []
    with gzip.open(out_dir / "explanations.jsonl.gz", "rt") as fh:
        for line in fh:
            r = json.loads(line)
            top = r["recommendations"][0]
            if top["adopted"] and top["files"]:
                ex.append(r)
    rng = np.random.default_rng(1)
    for r in [ex[x] for x in rng.choice(len(ex), size=min(2, len(ex)), replace=False)]:
        print(f"\n-- {r['repository']}  ({r['n_files']} files)")
        for rec in r["recommendations"]:
            print(f"   {rec['category']:20} p={rec['p']:.2f}  adopted={rec['adopted']}  "
                  f"(drop without repo table: {rec['repo_table_drop']:+.2f})")
            if rec.get("kinds"):
                print("      kinds that matter: " + ", ".join(f"{x['kind']} ({x['n_files']} files) {x['drop']:+.3f}"
                                                         for x in rec["kinds"]))
            for fl in rec["files"]:
                fd = "; ".join(f"{x['tool']} {x['rule']} line {x['line']}" for x in fl["findings"][:2])
                print(f"      {fl['path'][:60]:60} {fl['drop']:+.4f}" + (f"   [{fd[:70]}]" if fd else ""))
            if rec["similar_repos"]:
                print("      similar repos that adopted it: " +
                      ", ".join(s["repository"] for s in rec["similar_repos"]))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
