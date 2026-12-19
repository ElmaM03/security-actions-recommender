"""
run_detectors.py: run static security detectors on every snapshot and keep the findings with file paths.

For each snapshot chosen in build_code_sample.py (use_main, use_ablation or use_reference) it:
  1. fetches the code again at the same commit (fetch_snapshots.py's fetch; < 1 s, no token),
  2. runs gitleaks, semgrep, hadolint, checkov, zizmor and osv-scanner on it (src/lib/detectors.py),
  3. saves every finding as {tool, path, line, rule, severity, ...},
  4. deletes the code.
osv-scanner advisories published AFTER the snapshot date are dropped (counted in osv_future_dropped),
so the findings only contain what was knowable at that time. Secrets are never stored.

Input : code_sample.csv (17c), data/config/semgrep_rules.yml (pinned rules; falls back to p/default)
Output: detector_runs.csv        one row per snapshot: per-tool status, finding count, seconds
        detector_findings.jsonl  one line per snapshot: all its findings

Resumable: rerun the same command; snapshots already done are skipped. --rerun-errors redoes
snapshots where a tool failed or timed out (later rows replace earlier ones: last row wins).

Run:  python src/pipeline/7_code_model/run_detectors.py --limit 5            # quick test
      python src/pipeline/7_code_model/run_detectors.py --workers 3          # everything (~4k snapshots)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, snapshot.py, detectors.py)
import paths  # noqa: E402
import snapshot  # noqa: E402
import detectors  # noqa: E402
import argparse
import csv
import json
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

TOOL_COLS = []
for _t in detectors.ALL_TOOLS:
    _k = _t.replace("-", "_")
    TOOL_COLS += [f"{_k}_status", f"{_k}_n", f"{_k}_s", f"{_k}_error"]
COLUMNS = (["repository", "cutoff_commit", "snapshot_commit", "snapshot_date", "status", "detail",
            "n_files", "lines_source", "n_findings"] + TOOL_COLS
           + ["semgrep_errors", "osv_future_dropped", "fetch_s", "total_s"])


def load_todo(args):
    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    uses = [f"use_{u.strip()}" for u in args.use.split(",")]
    cs = cs[cs[uses].max(axis=1) == 1]
    if args.repos:
        cs = cs[cs["repository"].isin([r.strip() for r in args.repos.split(",")])]
    cs = cs.drop_duplicates(["repository", "cutoff_commit"])
    cs = cs.sort_values(["repository"]).reset_index(drop=True)

    done = set()
    if Path(paths.DETECTOR_RUNS).exists():
        prev = pd.read_csv(paths.DETECTOR_RUNS, dtype=str).drop_duplicates(
            ["repository", "cutoff_commit"], keep="last")
        ok = prev["status"] == "ok"
        if args.rerun_errors:
            st = prev[[c for c in prev.columns if c.endswith("_status") and c != "status"]]
            ok &= ~st.isin(["error", "timeout"]).any(axis=1)
        done = set(zip(prev.loc[ok, "repository"], prev.loc[ok, "cutoff_commit"]))
    todo = [r for r in cs.to_dict("records") if (r["repository"], r["cutoff_commit"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    return cs, todo


def work(item, args, tools, semgrep_config):
    repo, sha = item["repository"], item["cutoff_commit"]
    row = {"repository": repo, "cutoff_commit": sha}
    tmp = tempfile.mkdtemp(prefix="det_")
    t0 = time.time()
    try:
        root = Path(tmp).resolve() / "repo"
        try:
            info, files = snapshot.fetch_snapshot(repo, sha, timeout=args.timeout, keep_dir=root)
        except snapshot.SnapshotError as e:
            row.update(status=e.status, detail=e.detail[:300].replace("\n", " "))
            return row, None
        row.update(snapshot_commit=info["snapshot_commit"], snapshot_date=info["snapshot_date"],
                   fetch_s=info["fetch_s"], n_files=len(files),
                   lines_source=sum(f["lines"] or 0 for f in files if f["kind"] == "source"))
        findings, status = detectors.run_all(str(root), files, info["snapshot_date"], tools,
                                             timeout=args.tool_timeout, semgrep_config=semgrep_config,
                                             semgrep_jobs=args.semgrep_jobs)
        row.update(status, status="ok", detail="", n_findings=len(findings))
        record = {"repository": repo, "cutoff_commit": sha, "snapshot_commit": info["snapshot_commit"],
                  "snapshot_date": info["snapshot_date"], "findings": findings}
        return row, record
    except Exception as e:                                   # never let one repo stop the run
        row.update(status="error", detail=f"{type(e).__name__}: {e}"[:300])
        return row, None
    finally:
        row["total_s"] = round(time.time() - t0, 1)
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use", default="main,ablation,reference",
                    help="which 17c rows: comma list of main, ablation, reference")
    ap.add_argument("--tools", default=",".join(detectors.ALL_TOOLS))
    ap.add_argument("--skip-missing", action="store_true", help="run without tools that aren't installed")
    ap.add_argument("--repos", default=None, help="only these repos (comma list OWNER/REPO)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N snapshots still to do")
    ap.add_argument("--workers", type=int, default=2, help="snapshots processed in parallel")
    ap.add_argument("--semgrep-jobs", type=int, default=2, help="semgrep threads per snapshot")
    ap.add_argument("--timeout", type=int, default=600, help="seconds for the git fetch")
    ap.add_argument("--tool-timeout", type=int, default=300, help="seconds per tool per snapshot")
    ap.add_argument("--rerun-errors", action="store_true", help="redo snapshots where a tool failed")
    args = ap.parse_args()

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    have = detectors.available(tools)
    print("Tools:", "  ".join(f"{t}={'yes' if p else 'MISSING'}" for t, p in have.items()))
    missing = [t for t, p in have.items() if not p]
    if missing and not args.skip_missing:
        _sys.exit(f"Missing: {', '.join(missing)}. Install them, or add --skip-missing to run without.")
    tools = [t for t in tools if have[t]]

    semgrep_config = None
    if "semgrep" in tools:
        if Path(paths.SEMGREP_RULES).exists():
            semgrep_config = paths.SEMGREP_RULES
            print(f"Semgrep rules: {semgrep_config} (pinned)")
        else:
            semgrep_config = "p/default"
            print("Semgrep rules: p/default from the registry (NOT pinned; see the download command)")

    cs, todo = load_todo(args)
    print(f"{len(cs):,} snapshots selected, {len(todo):,} to run with {args.workers} workers")
    if not todo:
        return

    new_csv = not Path(paths.DETECTOR_RUNS).exists()
    statuses, tool_fail = Counter(), Counter()
    t0 = time.time()
    with open(paths.DETECTOR_RUNS, "a", newline="") as fcsv, open(paths.DETECTOR_FINDINGS, "a") as fjson, \
            ThreadPoolExecutor(args.workers) as pool:
        w = csv.DictWriter(fcsv, fieldnames=COLUMNS, extrasaction="ignore")
        if new_csv:
            w.writeheader()
        futures = [pool.submit(work, item, args, tools, semgrep_config) for item in todo]
        try:
            _collect(futures, todo, tools, w, fcsv, fjson, statuses, tool_fail, t0)
        except KeyboardInterrupt:
            # without this, the pool would keep working through every queued snapshot before exiting
            pool.shutdown(wait=False, cancel_futures=True)
            print("\nStopped. Everything printed above is saved; rerun the same command to continue.")
            return

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Snapshots:", dict(statuses))
    if tool_fail:
        print("Tool failures (snapshot count):", dict(tool_fail),
              "\n  -> see the *_error columns in detector_runs.csv; rerun with --rerun-errors")
    print(f"Wrote {paths.DETECTOR_RUNS}\n      {paths.DETECTOR_FINDINGS}")


def _collect(futures, todo, tools, w, fcsv, fjson, statuses, tool_fail, t0):
    """Write each finished snapshot to both files as soon as it is done, and print progress."""
    for i, fut in enumerate(as_completed(futures), 1):
        row, record = fut.result()
        if record is not None:
            fjson.write(json.dumps(record) + "\n")
            fjson.flush()
        w.writerow(row)
        fcsv.flush()
        statuses[row["status"]] += 1
        if row["status"] == "ok":
            counts = " ".join(f"{t.split('-')[0]}={row.get(t.replace('-', '_') + '_n', 0)}"
                              for t in tools)
            bad = [t for t in tools if row.get(t.replace("-", "_") + "_status") in ("error", "timeout")]
            tool_fail.update(bad)
            msg = f"{counts}  {row['total_s']}s" + (f"  FAILED: {','.join(bad)}" if bad else "")
        else:
            msg = row.get("detail", "")[:80]
        elapsed = time.time() - t0
        eta = elapsed / i * (len(todo) - i) / 60
        print(f"[{i}/{len(todo)}] {row['status']:<8} {row['repository']}  {msg}  (eta {eta:.0f} min)",
              flush=True)


if __name__ == "__main__":
    main()
