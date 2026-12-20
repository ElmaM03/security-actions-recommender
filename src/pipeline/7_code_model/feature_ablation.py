"""
feature_ablation.py: feature ablation / sensitivity study for the file transformer (train_transformer.py).

Question (from the course meeting): is the README alone enough, or do languages, lines of code,
file names, manifests, scanner findings and the full source code each add accuracy?

Every run is train_transformer.py with the same rows, folds, seeds (3) and settings; only the inputs change.

  Ladder (each step adds a feature group)
    readme          README file token only (its CodeT5+ vector)
    readme_meta     + [TAB] structure and language columns: file counts per kind (incl. manifests,
                      lockfiles, Dockerfiles, IaC), lines of code, depth, top language
    names_manif     + a token for every selected file with name-level inputs (kind, language, size,
                      depth) but NO content, except README / manifests / lockfiles, which keep content
    plus_scanners   + scanner results ([TAB] scanner columns and per-file findings), still no source content
    full            + the content of every file = the train_transformer.py model (reused from results/code_model/transformer)

  Other checks
    code_only       file vectors + file layout, no [TAB], no findings      (re-run with 3 seeds)
    files_only      file vectors + per-file findings, no [TAB]             (reused, already 3 seeds)
    cap64, cap128   full model with only the first 64 / 128 files          (re-run with 3 seeds)
    no_early        full model without the adopters snapshotted 0-6 days after the repo was created

Output: results/code_model/ablation/ablation_summary.csv  (+ .md), one row per run:
        owner core AUC [95% CI], adoption AUC, MRR, hit@3, temporal core AUC, and the paired-bootstrap
        difference in core AUC against the full model (same test repos; not for no_early, whose rows differ).

Holdout mode (--holdout): every run uses train_transformer.py --splits holdout (the full-sample 70/20/10
        design); results go to results/code_model/bigger_set_take2/ablation/, the full model is reused from
        bigger_set_take2/transformer/, and the table reports test and backtest instead of owner and temporal.
        Paired differences against the full model are per split, on the same test (backtest) repos.

Run:  python src/pipeline/7_code_model/feature_ablation.py run                 # all runs (~15-20 min each), resumable
      python src/pipeline/7_code_model/feature_ablation.py run --holdout       # the same on the full sample
      python src/pipeline/7_code_model/feature_ablation.py run --only readme   # one run
      python src/pipeline/7_code_model/feature_ablation.py summary             # table only
      add --quick to any run for a 1-fold, 2-epoch smoke test (writes to --out-dir)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import code_features as B  # noqa: E402   (src/lib/code_features.py)

TRAIN_SCRIPT = _Path(__file__).with_name("train_transformer.py")
STRUCT = ["--tab-groups", "structure,lang", "--no-file-findings"]
RUNS = [  # name, label, extra train_transformer.py arguments
    ("readme", "README only", ["--kinds", "readme", "--no-tab", "--no-file-findings"]),
    ("readme_meta", "+ languages, lines of code, file counts", ["--kinds", "readme"] + STRUCT),
    ("names_manif", "+ file names and manifests", ["--content-kinds", "readme,manifest,lockfile"] + STRUCT),
    ("plus_scanners", "+ scanner findings", ["--content-kinds", "readme,manifest,lockfile"]),
    ("full", "+ all file contents (full model)", []),
    ("code_only", "Code only (no table, no findings)", ["--no-tab", "--no-file-findings"]),
    ("files_only", "Code + per-file findings (no table)", ["--no-tab"]),
    ("cap64", "Full model, 64 files per repo", ["--max-files", "64"]),
    ("cap128", "Full model, 128 files per repo", ["--max-files", "128"]),
    ("no_early", "Full model, early adopters dropped", ["--drop-early-days", "6"]),
]
REUSE = {"full": "transformer", "files_only": "transformer_files_only"}   # train_transformer.py already ran these (3 seeds)
HOLDOUT_DIR = "bigger_set_take2"
REUSE_HOLDOUT = {"full": HOLDOUT_DIR + "/transformer"}


def reuse(args):
    return REUSE_HOLDOUT if args.holdout else REUSE


def splits_of(args):
    """(main split, second split) of the table: owner + temporal, or the holdout test + backtest."""
    return ("test", "backtest") if args.holdout else ("owner", "temporal")
LADDER = ["readme", "readme_meta", "names_manif", "plus_scanners", "full"]


def where(name, args):
    """Result folder of a run: the train_transformer.py folder for reused runs, else ablation/<name> (or --out-dir)."""
    return run_dir(name, args.out_dir if (args.quick or name not in reuse(args)) else None, args)


def base_dir(args):
    return Path(args.out_dir or paths.code_result(HOLDOUT_DIR + "/ablation" if args.holdout else "ablation"))


def run_dir(name, out_dir, args):
    if name in reuse(args) and out_dir is None:
        return Path(paths.code_result(reuse(args)[name]))
    return Path(out_dir) / name if out_dir else base_dir(args) / name


def run(args):
    names = [n.strip() for n in args.only.split(",")] if args.only else [r[0] for r in RUNS]
    for name, label, extra in RUNS:
        if name not in names:
            continue
        d = where(name, args)
        if name in reuse(args) and not args.quick and (d / "overall.csv").exists():
            print(f"[{name}] reusing {d}")
            continue
        if (d / "overall.csv").exists() and not args.force:
            print(f"[{name}] done already ({d}); --force to redo")
            continue
        cmd = [_sys.executable, str(TRAIN_SCRIPT), "--out-dir", str(d), "--seeds", "1" if args.quick else "3",
               "--quiet"] + extra
        if args.holdout:
            cmd += ["--splits", "holdout"]
        if args.quick:
            cmd += ["--max-folds", "1", "--epochs", "2", "--no-ci"]
        print(f"[{name}] {label}\n   {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"[{name}] train_transformer.py failed (exit {r.returncode})")
        print(f"[{name}] finished in {(time.time() - t0) / 60:.1f} min\n", flush=True)
    summary(args)


def core_auc(df):
    return np.nanmean([B._auc(df[f"y_{t}"].values, df[f"s_{t}"].values, roc_auc_score) for t in B.CORE])


def wide_oof(d, split=None):
    """Scores per (repository, cutoff_commit); split="test"/"backtest" keeps that holdout split only."""
    f = d / "oof.csv.gz"
    if not f.exists():
        return None
    o = pd.read_csv(f)
    if split is not None and "split" in o:
        o = o[o.split == split]
    w = o.pivot_table(index=["repository", "cutoff_commit"], columns="target", values=["y", "score"])
    w.columns = [("y_" if a == "y" else "s_") + b for a, b in w.columns]
    return w


def paired_diff(a, b, n_boot=1000, seed=0):
    """core AUC(a) - core AUC(b) on the repos both scored; bootstrap over repos."""
    j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b")
    A = j[[c for c in j.columns if c.endswith("_a")]].rename(columns=lambda c: c[:-2])
    Bb = j[[c for c in j.columns if c.endswith("_b")]].rename(columns=lambda c: c[:-2])
    diff = core_auc(A) - core_auc(Bb)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(j), len(j))
        boots.append(core_auc(A.iloc[i]) - core_auc(Bb.iloc[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return diff, lo, hi


def summary(args):
    s1, s2 = splits_of(args)
    rows = []
    full_d = run_dir("full", None, args)
    full_oof = {sp: wide_oof(full_d, sp if args.holdout else None) for sp in ((s1, s2) if args.holdout else (s1,))}
    for name, label, _ in RUNS:
        d = where(name, args)
        f = d / "overall.csv"
        if not f.exists():
            continue
        o = pd.read_csv(f)
        get = lambda sp, m: o[(o.split == sp) & (o.metric == m)]  # noqa: E731
        core = get(s1, "core_macro_roc_auc")
        r = {"run": name, "features": label, "ladder_step": LADDER.index(name) + 1 if name in LADDER else "",
             "core_auc": core.value.iloc[0] if len(core) else np.nan,
             "core_ci_low": core.ci_low.iloc[0] if len(core) else np.nan,
             "core_ci_high": core.ci_high.iloc[0] if len(core) else np.nan}
        for m, col in [("adopt_roc_auc", "adoption_auc"), ("mrr", "mrr"), ("hit@3", "hit@3")]:
            x = get(s1, m)
            r[col] = x.value.iloc[0] if len(x) else np.nan
        t = get(s2, "core_macro_roc_auc")
        r["temporal_core_auc"] = t.value.iloc[0] if len(t) else np.nan
        if args.holdout:
            r["temporal_ci_low"] = t.ci_low.iloc[0] if len(t) else np.nan
            r["temporal_ci_high"] = t.ci_high.iloc[0] if len(t) else np.nan
        if name not in ("full", "no_early") and not args.quick:
            for sp, suf in ((s1, ""), (s2, "_2")) if args.holdout else ((s1, ""),):
                w, f0 = wide_oof(d, sp if args.holdout else None), full_oof.get(sp if args.holdout else s1)
                if w is not None and f0 is not None:
                    r["diff_vs_full" + suf], r["diff_ci_low" + suf], r["diff_ci_high" + suf] = paired_diff(w, f0)
        rows.append(r)
    if not rows:
        print("no results yet")
        return
    df = pd.DataFrame(rows)
    out = base_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ablation_summary.csv", index=False)

    def fmt(v, lo=None, hi=None, sign=False):
        if pd.isna(v):
            return ""
        s = f"{v:+.3f}" if sign else f"{v:.3f}"
        return s + (f" [{lo:+.3f}, {hi:+.3f}]" if sign else f" [{lo:.3f}, {hi:.3f}]") if lo is not None and pd.notna(lo) else s

    if args.holdout:
        lines = ["| Step | Features | Core AUC (test) | vs full (test) | Core AUC (backtest) | vs full (backtest) "
                 "| Adoption AUC (test) | MRR (test) | Hit@3 (test) |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for r in df.to_dict("records"):
            lines.append(f"| {r['ladder_step']} | {r['features']} | {fmt(r['core_auc'], r['core_ci_low'], r['core_ci_high'])} | "
                         f"{fmt(r.get('diff_vs_full', np.nan), r.get('diff_ci_low'), r.get('diff_ci_high'), sign=True)} | "
                         f"{fmt(r['temporal_core_auc'], r.get('temporal_ci_low'), r.get('temporal_ci_high'))} | "
                         f"{fmt(r.get('diff_vs_full_2', np.nan), r.get('diff_ci_low_2'), r.get('diff_ci_high_2'), sign=True)} | "
                         f"{fmt(r['adoption_auc'])} | {fmt(r['mrr'])} | {fmt(r['hit@3'])} |")
    else:
        lines = ["| Step | Features | Core AUC (owner) | vs full model | Adoption AUC | MRR | Hit@3 | Core AUC (temporal) |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in df.to_dict("records"):
            lines.append(f"| {r['ladder_step']} | {r['features']} | {fmt(r['core_auc'], r['core_ci_low'], r['core_ci_high'])} | "
                         f"{fmt(r.get('diff_vs_full', np.nan), r.get('diff_ci_low'), r.get('diff_ci_high'), sign=True)} | "
                         f"{fmt(r['adoption_auc'])} | {fmt(r['mrr'])} | {fmt(r['hit@3'])} | {fmt(r['temporal_core_auc'])} |")
    (out / "ablation_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out / 'ablation_summary.csv'} and .md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("--only", default=None, help="comma-separated run names")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true", help="1 fold, 2 epochs, 1 seed: smoke test")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--holdout", action="store_true",
                    help="full-sample 70/20/10 split (test + backtest); results in bigger_set_take2/ablation/")
    args = ap.parse_args()
    if args.quick and not args.out_dir:
        raise SystemExit("--quick needs --out-dir (so test numbers never land in results/)")
    run(args) if args.cmd == "run" else summary(args)


if __name__ == "__main__":
    main()
