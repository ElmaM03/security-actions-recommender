"""
run_detectors_modal.py: run_detectors.py on Modal CPU containers, for the full sample.

Same work and same output files as run_detectors.py: each container fetches its snapshots straight
from GitHub (public repos, no token), runs the six scanners, deletes the code and sends back only the
per-snapshot status row and the findings. Rows are appended to detector_runs.csv and
detector_findings.jsonl exactly as run_detectors.py writes them, so the two runners can be mixed and
every later step reads the result unchanged.

The scanner versions are pinned to the ones the first ~4,400 snapshots were scanned with on the Mac
(gitleaks 8.30.1, semgrep 1.188.0, hadolint 2.16.1, checkov 3.4.14, zizmor 1.33.1,
osv-scanner 2.7.1), and the semgrep rules are the pinned data/config/semgrep_rules.yml.
semgrep and checkov each get their own virtualenv because their dependency pins clash.

Run it with .venv-modal (like embed_files_modal.py); credentials come from .env
(MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) or ~/.modal.toml:
    .venv-modal/bin/python src/pipeline/7_code_model/run_detectors_modal.py --limit 10           # test
    .venv-modal/bin/python src/pipeline/7_code_model/run_detectors_modal.py --containers 100     # everything

Resumable: snapshots already "ok" in detector_runs.csv are skipped (same rule as run_detectors.py).
"""
import sys as _sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve()
SRC = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent   # project src/ (in the container: /root)
LIB = SRC / "lib"
_sys.path.insert(1, str(LIB))
_sys.path.insert(1, str(_HERE.parent))                          # run_detectors.py (local side only)
import os
import sys
import time
from pathlib import Path


def get_opt(name, default=None, cast=str):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return cast(sys.argv[i + 1])
        if a.startswith(name + "="):
            return cast(a.split("=", 1)[1])
    return default


def load_env():
    """Copy MODAL_* values from .env into the environment (never printed)."""
    p = SRC.parent / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        if k.startswith("MODAL_") and k not in os.environ:
            os.environ[k] = v.strip().strip('"').strip("'")


if __name__ == "__main__":
    load_env()

import modal  # noqa: E402

CONTAINERS = get_opt("--containers", 50, int)
CPU = get_opt("--cpu", 2.0, float)
RULES = SRC.parent / "data" / "config" / "semgrep_rules.yml"

GITLEAKS = "8.30.1"
HADOLINT = "2.16.1"
OSV = "2.7.1"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "ca-certificates")
    .run_commands(
        # semgrep, checkov and zizmor in separate virtualenvs (their pins clash), linked onto PATH
        "python -m venv /opt/semgrep && /opt/semgrep/bin/pip install -q semgrep==1.188.0",
        "python -m venv /opt/checkov && /opt/checkov/bin/pip install -q checkov==3.4.14",
        "python -m venv /opt/zizmor && /opt/zizmor/bin/pip install -q zizmor==1.33.1",
        "ln -s /opt/semgrep/bin/semgrep /usr/local/bin/semgrep",
        "ln -s /opt/checkov/bin/checkov /usr/local/bin/checkov",
        "ln -s /opt/zizmor/bin/zizmor /usr/local/bin/zizmor",
        f"curl -fsSL https://github.com/gitleaks/gitleaks/releases/download/v{GITLEAKS}/"
        f"gitleaks_{GITLEAKS}_linux_x64.tar.gz | tar -xz -C /usr/local/bin gitleaks",
        f"(curl -fsSL -o /usr/local/bin/hadolint https://github.com/hadolint/hadolint/releases/download/"
        f"v{HADOLINT}/hadolint-linux-x86_64 || curl -fsSL -o /usr/local/bin/hadolint "
        f"https://github.com/hadolint/hadolint/releases/download/v{HADOLINT}/hadolint-Linux-x86_64)"
        " && chmod +x /usr/local/bin/hadolint",
        f"curl -fsSL -o /usr/local/bin/osv-scanner https://github.com/google/osv-scanner/releases/download/"
        f"v{OSV}/osv-scanner_linux_amd64 && chmod +x /usr/local/bin/osv-scanner",
        "gitleaks version && semgrep --version && hadolint --version && checkov --version "
        "&& zizmor --version && osv-scanner --version",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_file(str(LIB / "snapshot.py"), "/root/snapshot.py")
    .add_local_file(str(LIB / "detectors.py"), "/root/detectors.py")
    .add_local_file(str(RULES), "/root/semgrep_rules.yml")
)
app = modal.App("code-detectors")


@app.function(image=image, cpu=CPU, memory=4096, timeout=60 * 60, max_containers=CONTAINERS, retries=1)
def scan(items, tools, tool_timeout, semgrep_jobs, fetch_timeout):
    """Same steps as run_detectors.work(), for a small batch of snapshots."""
    import shutil
    import tempfile
    import detectors
    import snapshot
    out = []
    for item in items:
        repo, sha = item["repository"], item["cutoff_commit"]
        row, record = {"repository": repo, "cutoff_commit": sha}, None
        tmp = tempfile.mkdtemp(prefix="det_")
        t0 = time.time()
        try:
            root = Path(tmp).resolve() / "repo"
            try:
                info, files = snapshot.fetch_snapshot(repo, sha, timeout=fetch_timeout, keep_dir=root)
            except snapshot.SnapshotError as e:
                row.update(status=e.status, detail=e.detail[:300].replace("\n", " "))
                continue
            row.update(snapshot_commit=info["snapshot_commit"], snapshot_date=info["snapshot_date"],
                       fetch_s=info["fetch_s"], n_files=len(files),
                       lines_source=sum(f["lines"] or 0 for f in files if f["kind"] == "source"))
            findings, status = detectors.run_all(str(root), files, info["snapshot_date"], tools,
                                                 timeout=tool_timeout, semgrep_config="/root/semgrep_rules.yml",
                                                 semgrep_jobs=semgrep_jobs)
            row.update(status, status="ok", detail="", n_findings=len(findings))
            record = {"repository": repo, "cutoff_commit": sha, "snapshot_commit": info["snapshot_commit"],
                      "snapshot_date": info["snapshot_date"], "findings": findings}
        except Exception as e:                               # never let one repo stop the batch
            row.update(status="error", detail=f"{type(e).__name__}: {e}"[:300])
        finally:
            row["total_s"] = round(time.time() - t0, 1)
            shutil.rmtree(tmp, ignore_errors=True)
            out.append((row, record))
    return out


def main():
    import argparse
    import csv
    import json
    from collections import Counter
    import detectors
    import paths
    import run_detectors as RD

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--use", default="main", help="code_sample.csv use_* columns, comma list")
    ap.add_argument("--tools", default=",".join(detectors.ALL_TOOLS))
    ap.add_argument("--repos", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=5, help="snapshots per container call")
    ap.add_argument("--containers", type=int, default=50, help="CPU containers at the same time")
    ap.add_argument("--cpu", type=float, default=2.0, help="CPU cores per container")
    ap.add_argument("--semgrep-jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600, help="seconds for the git fetch")
    ap.add_argument("--tool-timeout", type=int, default=300, help="seconds per tool per snapshot")
    ap.add_argument("--rerun-errors", action="store_true")
    args = ap.parse_args()

    if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")) \
            and not (Path.home() / ".modal.toml").exists():
        raise SystemExit("Modal credentials not found (.env MODAL_TOKEN_ID / MODAL_TOKEN_SECRET or ~/.modal.toml).")
    if not RULES.exists():
        raise SystemExit(f"{RULES} missing: the pinned semgrep rules are needed for comparable findings.")

    tools = [t.strip() for t in args.tools.split(",") if t.strip()]
    cs, todo = RD.load_todo(args)
    todo = [{"repository": r["repository"], "cutoff_commit": r["cutoff_commit"]} for r in todo]
    print(f"{len(cs):,} snapshots selected, {len(todo):,} to scan on up to {args.containers} containers "
          f"x {args.cpu:g} CPU")
    if not todo:
        return
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]

    new_csv = not Path(paths.DETECTOR_RUNS).exists()
    statuses, tool_fail = Counter(), Counter()
    t0, done = time.time(), 0
    with open(paths.DETECTOR_RUNS, "a", newline="") as fcsv, open(paths.DETECTOR_FINDINGS, "a") as fjson, \
            modal.enable_output(), app.run():
        w = csv.DictWriter(fcsv, fieldnames=RD.COLUMNS, extrasaction="ignore")
        if new_csv:
            w.writeheader()
        calls = scan.map(batches, kwargs={"tools": tools, "tool_timeout": args.tool_timeout,
                                          "semgrep_jobs": args.semgrep_jobs, "fetch_timeout": args.timeout},
                         order_outputs=False, return_exceptions=True)
        for k, res in enumerate(calls, 1):
            if isinstance(res, BaseException):               # whole batch lost: it stays to do
                print(f"[batch {k}/{len(batches)}] FAILED: {type(res).__name__}: {str(res)[:120]} "
                      "(rerun the command to retry)", flush=True)
                continue
            for row, record in res:
                if record is not None:
                    fjson.write(json.dumps(record) + "\n")
                w.writerow(row)
                statuses[row["status"]] += 1
                if row["status"] == "ok":
                    tool_fail.update(t for t in tools
                                     if row.get(t.replace("-", "_") + "_status") in ("error", "timeout"))
            fjson.flush()
            fcsv.flush()
            done += len(res)
            eta = (time.time() - t0) / done * (len(todo) - done) / 60
            print(f"[{done}/{len(todo)}] {dict(statuses)}  tool failures {dict(tool_fail)}  "
                  f"(eta {eta:.0f} min)", flush=True)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Snapshots:", dict(statuses))
    if tool_fail:
        print("Tool failures (snapshot count):", dict(tool_fail), "-> rerun with --rerun-errors")
    print(f"Wrote {paths.DETECTOR_RUNS}\n      {paths.DETECTOR_FINDINGS}")


if __name__ == "__main__":
    main()
