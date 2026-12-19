"""
recommend_code.py: recommend security GitHub Actions for a live public repo, from its code (see src/lib/code_recommender.py).

  python src/pipeline/7_code_model/recommend_code.py owner/repo [owner/repo ...]
  python src/pipeline/7_code_model/recommend_code.py owner/repo --cutoff <sha>   # backtest: code just before <sha>
  python src/pipeline/7_code_model/recommend_code.py --repos-file list.txt --timings results/code_model/recommend/timings.csv
  python src/pipeline/7_code_model/recommend_code.py --check 10    # do live features match the training features?

--check takes N random training snapshots, rebuilds their features with the live code path (same
snapshot, same advisory date) and compares them with what run_detectors.py, embed_files.py and baselines.py stored:
  table     share of repo-table numbers that are identical, and which ones differ
  files     share of the stored files that were selected again, and the mean cosine of their vectors
  score     probability difference between stored and rebuilt inputs, for the same final model
Small differences in scanner counts are expected (osv advisories edited since, semgrep timeouts);
structure must match exactly and cosines should be ~0.99+.

Needs models/code_model/transformer_final.pt (train_final_model.py) and the 6 scanners installed (as for run_detectors.py).
No GitHub token is used: the code is fetched with plain git, so only public repos work.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")
import code_recommender as CR  # noqa: E402
import snapshot  # noqa: E402


def show(out):
    r = out["repository"]
    print(f"\n=== {r}   (commit {out['snapshot_commit'][:10]}, {out['snapshot_date'][:10]}; "
          f"{out['n_files']:,} files, {out['lines_source']:,} source lines)")
    if out["gate"]:
        print(f"    No recommendation: {out['gate']}.")
        return
    if out["existing"]:
        print("    Already uses: " + ", ".join(out["existing"]) +
              (f"  -> covers {', '.join(out['covered'])}" if out["covered"] else ""))
    print("    " + CR.adoption_text(out))
    if out["missing_tools"] or out["failed_tools"]:
        print(f"    (scanners not used: {', '.join(out['missing_tools'] + out['failed_tools'])})")
    if not out["shown"]:
        print("    Nothing above the threshold.")
    for n, rec in enumerate(out["shown"], 1):
        head = f"\n  {n}. {rec['name']}"
        if rec["source"] == "model":
            head += (f"   p={rec['score']:.2f}  ({rec['lift']:.1f}x a typical repo: "
                     f"{CR.STRENGTH_TEXT[rec['strength']]})")
        else:
            head += "   (rule: the repo has IaC files)"
        print(head)
        for w in rec.get("why", []):
            print(f"       because  {w['text']}  (+{w['drop']:.2f})" if isinstance(w, dict) else f"       because  {w}")
        for fk in rec.get("file_kinds", []):
            print(f"       files    {fk['kind']} files ({fk['n_files']}) push it up by +{fk['drop']:.3f}")
        for f in rec.get("top_files", []):
            print(f"                 {f['path']}")
        for f in rec.get("findings", []):
            print(f"       finding  {f}")
        if rec.get("similar"):
            print("       similar repos that use it: " + ", ".join(s["repository"] for s in rec["similar"]))
        for act in rec["actions"]:
            tags = [t for t, on in (("verified", act["verified"]), ("well known", act["well_known"]),
                                    ("needs an API key", act["needs_key"])) if on]
            print(f"       {'->' if act['tag'] == 'recommended' else '  '} {act['title']}  ({act['repo']})"
                  + (f"  [{', '.join(tags)}]" if tags else ""))
    t = out["timings"]
    print("\n    time: " + "  ".join(f"{k[:-2]} {v:.0f}s" for k, v in t.items()))


def check(rec, n, out_dir, seed=0):
    """Rebuild the features of n training snapshots through the live path and compare."""
    feats = pd.read_csv(paths.code_result("baselines") + "/features.csv", dtype={"cutoff_commit": str})
    main = feats[feats.role == "main"].sample(n, random_state=seed)
    keys = list(zip(main.repository, main.cutoff_commit))
    import code_embed
    stored_files = CR.T.load_files(code_embed.out_dir_for("codet5p", 256), keys)
    stored_finds = CR.T.file_findings(keys)
    cols = [c for c in rec.b["tab_cols"] if not c.startswith("lang_")]
    rows = []
    for (repo, cut), (_, fr) in zip(keys, main.iterrows()):
        t0 = time.time()
        try:
            a = rec.analyse(repo, cut)
        except snapshot.SnapshotError as e:
            print(f"  {repo}: fetch failed ({e.status})")
            continue
        if a["gate"]:
            print(f"  {repo}: gate says {a['gate']}")
            continue
        live, diff = a["raw"], []
        for c in cols + ["top_lang"]:
            s, l = fr.get(c), live.get(c, 0.0)
            same = (pd.isna(s) and pd.isna(l)) or (c == "top_lang" and str(s if not pd.isna(s) else "") == str(l)) \
                or (c != "top_lang" and not pd.isna(s) and not pd.isna(l) and abs(float(s) - float(l)) < 1e-6)
            if not same:
                diff.append(f"{c} {s}->{l}")
        sV, smeta = stored_files[(repo, cut)]
        spos = {m["path"]: i for i, m in enumerate(smeta)}
        lpos = {m["path"]: i for i, m in enumerate(a["file_meta"])}
        both = [p for p in spos if p in lpos]
        cos = [float(sV[spos[p]].astype(np.float32) @ a["vectors"][lpos[p]].astype(np.float32)) for p in both]
        # same model, stored vs rebuilt inputs
        key = (repo, cut)
        ((Vs, Ms, _),), _ = CR.T.build_file_inputs([key], {key: (sV, smeta)}, stored_finds, rec.b["file_langs"])
        stored_raw = {c: fr.get(c) for c in cols}
        stored_raw["top_lang"] = "" if pd.isna(fr.get("top_lang")) else fr.get("top_lang")
        ps = rec._variants(Vs.astype(np.float32), Ms, CR.tab_vector(stored_raw, rec.b), [list(range(len(Vs)))])[0]
        out = rec.score(a, explain=False)
        pl = np.array([out["scores"][t] for t in rec.b["targets"]])
        rows.append({"repository": repo, "table_same": 1 - len(diff) / (len(cols) + 1),
                     "structure_same": int(not any(d.split()[0] in ("n_files", "max_depth", "lines_source")
                                                   or d.startswith("n_") for d in diff)),
                     "files_reselected": len(both) / max(len(spos), 1), "mean_cosine": np.mean(cos) if cos else np.nan,
                     "max_abs_p_diff": float(np.abs(pl - ps).max()), "differs": "; ".join(diff[:6]),
                     "seconds": round(time.time() - t0)})
        r = rows[-1]
        print(f"  {repo[:40]:40} table {r['table_same']:.0%}  files {r['files_reselected']:.0%}  "
              f"cos {r['mean_cosine']:.4f}  |dp| {r['max_abs_p_diff']:.3f}  {r['differs'][:80]}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(out_dir) / "feature_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    if len(df):
        print(f"\n{len(df)} snapshots: table identical {df.table_same.mean():.1%}, structure exact in "
              f"{df.structure_same.mean():.0%}, files reselected {df.files_reselected.mean():.1%}, "
              f"mean cosine {df.mean_cosine.mean():.4f}, median max |dp| {df.max_abs_p_diff.median():.3f}")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repos", nargs="*", help="OWNER/REPO (public)")
    ap.add_argument("--repos-file", default=None, help="one OWNER/REPO per line")
    ap.add_argument("--cutoff", default=None, help="backtest: use the code just before this commit")
    ap.add_argument("--k", type=int, default=3, help="categories to show")
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--json", default=None, help="also write all results to this JSON lines file")
    ap.add_argument("--timings", default=None, help="append time per step to this CSV")
    ap.add_argument("--check", type=int, default=0, help="compare live vs stored features for N training repos")
    ap.add_argument("--bundle", default=CR.BUNDLE, help="saved models (train_final_model.py)")
    ap.add_argument("--out-dir", default=paths.code_result("recommend"), help="for --check output")
    ap.add_argument("--embed-device", default=None, help="for CodeT5+ (default: Apple GPU if available)")
    args = ap.parse_args()

    rec = CR.CodeRecommender(args.bundle, embed_device=args.embed_device)
    print(f"Loaded {len(rec.models)} models (trained {rec.b['trained']['date'][:10]} on "
          f"{rec.b['trained']['n_snapshots']:,} snapshots). Scanners: {', '.join(rec.tools)}"
          + (f"  MISSING: {', '.join(rec.missing_tools)}" if rec.missing_tools else ""))
    if args.check:
        check(rec, args.check, args.out_dir)
        return

    repos = list(args.repos)
    if args.repos_file:
        repos += [l.strip() for l in open(args.repos_file) if l.strip() and not l.startswith("#")]
    if not repos:
        ap.error("give at least one OWNER/REPO")
    fj = open(args.json, "a") if args.json else None
    for repo in repos:
        try:
            out, a = rec.recommend(repo, args.cutoff, k=args.k, min_score=args.min_score)
        except snapshot.SnapshotError as e:
            print(f"\n=== {repo}: could not fetch ({e.status}: {e.detail[:120]})")
            continue
        show(out)
        if fj:
            fj.write(json.dumps(out, default=str) + "\n")
        if args.timings:
            new = not Path(args.timings).exists()
            Path(args.timings).parent.mkdir(parents=True, exist_ok=True)
            with open(args.timings, "a", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["repository", "n_files", "lines_source", "fetch_s", "scan_s", "embed_s",
                                "model_s", "total_s", "gate"])
                t = out["timings"]
                w.writerow([repo, out["n_files"], out["lines_source"], t.get("fetch_s"), t.get("scan_s"),
                            t.get("embed_s"), t.get("model_s"), t.get("total_s"), out["gate"] or ""])
    if fj:
        fj.close()


if __name__ == "__main__":
    main()
