"""Run static security detectors on one snapshot folder and return findings WITH file paths.

Used by 7_code_model/run_detectors.py (and later by the recommender for a live repo).

Every finding has the same shape, whatever the tool:
    {"tool", "path" (relative to the repo root), "line", "rule", "severity" (high/medium/low/info), ...}

Tools (all static: none of them runs the repo's code):
    gitleaks     hard-coded secrets             -> evidence for secret_scanning
    semgrep      code patterns (SAST rules)     -> sast
    hadolint     Dockerfile problems            -> container_scanning
    checkov      IaC misconfigurations          -> iac_scanning (rule-based category)
    zizmor       GitHub workflow problems       -> workflow_hardening
    osv-scanner  known-vulnerable dependencies  -> dependency_scanning / sbom_license / dependency_updates

Two rules that keep the data honest:
  * Secrets are never stored: gitleaks runs with --redact and we keep only rule, file and line.
  * osv-scanner returns TODAY's advisories. We keep only advisories published before the snapshot
    date (and not withdrawn by then); the rest are counted as osv_future_dropped. Otherwise the
    features would contain knowledge the repo could not have had at the time (leakage).

GitHub tokens are removed from the tools' environment, so nothing is sent to GitHub with your
token (zizmor additionally runs --offline).
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ALL_TOOLS = ["gitleaks", "semgrep", "hadolint", "checkov", "zizmor", "osv-scanner"]

TOOL_ENV = {k: v for k, v in os.environ.items()
            if k not in ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT", "GH_ENTERPRISE_TOKEN")}
TOOL_ENV.update({"SEMGREP_SEND_METRICS": "off", "SEMGREP_ENABLE_VERSION_CHECK": "0",
                 "CHECKOV_RUN_SCA_PACKAGE_SCAN_V2": "false", "BC_SKIP_MAPPING": "TRUE",
                 "NO_COLOR": "1"})


class ToolError(Exception):
    pass


def available(tools):
    """{tool: path or None}"""
    return {t: shutil.which(t) for t in tools}


def _run(cmd, cwd, timeout):
    try:
        return subprocess.run(cmd, cwd=cwd, env=TOOL_ENV, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ToolError("timeout")


def _json(raw, what):
    raw = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        # some tools print a log line before the JSON; take the first { or [
        for i, ch in enumerate(raw):
            if ch in "[{":
                try:
                    return json.loads(raw[i:])
                except ValueError:
                    break
        raise ToolError(f"{what}: output is not JSON: {raw[:200]}")


def _rel(path, root):
    p = str(path)
    for r in {str(root).rstrip("/"), os.path.realpath(str(root)).rstrip("/")}:   # macOS: /var = /private/var
        if p.startswith(r + "/"):             # absolute path inside the snapshot
            p = p[len(r) + 1:]
            break
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")          # checkov reports "/main.tf" for files under -d .


def _sev(value):
    """Normalise tool severities to high / medium / low / info."""
    if value is None:
        return "info"
    try:                                     # CVSS score
        x = float(value)
        return "high" if x >= 7 else "medium" if x >= 4 else "low" if x > 0 else "info"
    except (TypeError, ValueError):
        pass
    v = str(value).strip().lower()
    if v in ("critical", "high", "error"):
        return "high"
    if v in ("medium", "moderate", "warning"):
        return "medium"
    if v in ("low",):
        return "low"
    return "info"


# --------------------------------------------------------------------------- tools
def run_gitleaks(root, files, snapshot_date, timeout):
    with tempfile.TemporaryDirectory() as td:
        report = os.path.join(td, "r.json")
        base = ["--report-format", "json", "--report-path", report, "--redact", "--no-banner",
                "--exit-code", "0", "--log-level", "error"]
        r = _run(["gitleaks", "dir", ".", *base], root, timeout)
        if r.returncode != 0 and b"unknown command" in r.stderr.lower():      # gitleaks < 8.19
            r = _run(["gitleaks", "detect", "--no-git", "--source", ".", *base], root, timeout)
        if r.returncode != 0:
            raise ToolError(r.stderr.decode("utf-8", "replace")[-200:])
        data = _json(Path(report).read_text() if os.path.exists(report) else "", "gitleaks") or []
    return [{"tool": "gitleaks", "path": _rel(f.get("File", ""), root), "line": f.get("StartLine"),
             "rule": f.get("RuleID", ""), "severity": "high"} for f in data], {}


def run_semgrep(root, files, snapshot_date, timeout, config=None, jobs=2):
    cmd = ["semgrep", "scan", "--config", config or "p/default", "--json", "--quiet", "--metrics=off",
           "--disable-version-check", "--timeout", "20", "--max-target-bytes", "1000000",
           "--jobs", str(jobs), "."]
    r = _run(cmd, root, timeout)
    data = _json(r.stdout, "semgrep")
    if data is None:
        raise ToolError(r.stderr.decode("utf-8", "replace")[-200:])
    out = []
    for f in data.get("results", []):
        meta = (f.get("extra") or {}).get("metadata") or {}
        cwe = meta.get("cwe") or []
        out.append({"tool": "semgrep", "path": _rel(f.get("path", ""), root),
                    "line": (f.get("start") or {}).get("line"), "rule": f.get("check_id", ""),
                    "severity": _sev((f.get("extra") or {}).get("severity")),
                    "cwe": cwe if isinstance(cwe, list) else [cwe]})
    return out, {"semgrep_errors": len(data.get("errors", []))}


def run_hadolint(root, files, snapshot_date, timeout):
    targets = [f["path"] for f in files if f["kind"] == "container" and not f["large"]
               and "compose" not in f["path"].rsplit("/", 1)[-1].lower()
               and os.path.isfile(os.path.join(root, f["path"]))]
    if not targets:
        return [], {"skipped": "no Dockerfile"}
    out = []
    for i in range(0, len(targets), 200):                       # keep command lines short
        r = _run(["hadolint", "-f", "json", "--no-fail", *targets[i:i + 200]], root, timeout)
        for f in _json(r.stdout, "hadolint") or []:
            out.append({"tool": "hadolint", "path": _rel(f.get("file", ""), root), "line": f.get("line"),
                        "rule": f.get("code", ""), "severity": _sev(f.get("level"))})
    return out, {}


CHECKOV_FRAMEWORKS = ["terraform", "cloudformation", "kubernetes", "helm", "kustomize", "bicep", "arm",
                      "serverless", "ansible"]


def run_checkov(root, files, snapshot_date, timeout):
    if not any(f["kind"] in ("iac", "container") for f in files):
        return [], {"skipped": "no IaC files"}
    cmd = ["checkov", "-d", ".", "-o", "json", "--quiet", "--compact", "--skip-download",
           "--framework", *CHECKOV_FRAMEWORKS]
    r = _run(cmd, root, timeout)
    data = _json(r.stdout, "checkov")
    if data is None:
        raise ToolError(r.stderr.decode("utf-8", "replace")[-200:])
    reports = data if isinstance(data, list) else [data]
    out = []
    for rep in reports:
        for f in ((rep or {}).get("results") or {}).get("failed_checks", []):
            lines = f.get("file_line_range") or [None]
            out.append({"tool": "checkov", "path": _rel(f.get("file_path", ""), root), "line": lines[0],
                        "rule": f.get("check_id", ""), "severity": _sev(f.get("severity") or "medium"),
                        "framework": rep.get("check_type", "")})
    return out, {}


def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    return None


def run_zizmor(root, files, snapshot_date, timeout):
    if not any(f["kind"] == "workflow" for f in files):
        return [], {"skipped": "no workflows"}
    r = _run(["zizmor", "--format", "json", "--offline", "--no-progress", "."], root, timeout)
    if not r.stdout.strip() and r.returncode != 0:              # older zizmor without --no-progress
        r = _run(["zizmor", "--format", "json", "--offline", "."], root, timeout)
    data = _json(r.stdout, "zizmor")
    if data is None:
        raise ToolError(r.stderr.decode("utf-8", "replace")[-200:])
    out = []
    for f in data if isinstance(data, list) else data.get("findings", []):
        loc = (f.get("locations") or [{}])[0]
        row = _find_key(loc, "start_point")
        det = f.get("determinations") or {}
        # zizmor >= 1.x calls it verbatim_path (older: given_path). run_detectors.py ran with the old key only, so
        # its zizmor findings have path "" - the train_transformer.py model never saw per-file zizmor features.
        path = _find_key(loc, "given_path") or _find_key(loc, "verbatim_path") or ""
        out.append({"tool": "zizmor", "path": _rel(path, root),
                    "line": (row or {}).get("row", -1) + 1 if row else None,
                    "rule": f.get("ident", ""), "severity": _sev(det.get("severity")),
                    "confidence": str(det.get("confidence", "")).lower()})
    return out, {}


def _before(ts, snapshot_date):
    return bool(ts) and str(ts)[:19] < snapshot_date


def run_osv(root, files, snapshot_date, timeout):
    if not any(f["kind"] in ("lockfile", "manifest") for f in files):
        return [], {"skipped": "no manifests", "osv_future_dropped": 0}
    r = _run(["osv-scanner", "scan", "source", "-r", "--format", "json", "--allow-no-lockfiles", "."],
             root, timeout)
    if r.returncode not in (0, 1, 128) or not r.stdout.strip():          # osv-scanner v1 syntax
        r = _run(["osv-scanner", "-r", "--format", "json", "."], root, timeout)
    if r.returncode == 128 or not r.stdout.strip():                     # no packages found
        return [], {"osv_future_dropped": 0}
    data = _json(r.stdout, "osv-scanner") or {}
    snap = snapshot_date[:19]                                           # ISO, compares as text
    out, future = [], 0
    for res in data.get("results", []) or []:
        path = _rel((res.get("source") or {}).get("path", ""), root)
        for pkg in res.get("packages", []) or []:
            p = pkg.get("package") or {}
            group_sev = {}
            for g in pkg.get("groups", []) or []:
                for vid in g.get("ids", []):
                    group_sev[vid] = g.get("max_severity")
            for v in pkg.get("vulnerabilities", []) or []:
                published, withdrawn = v.get("published"), v.get("withdrawn")
                if not _before(published, snap) or (withdrawn and _before(withdrawn, snap)):
                    future += 1                                         # not knowable at snapshot time
                    continue
                sev = group_sev.get(v.get("id")) or (v.get("database_specific") or {}).get("severity")
                out.append({"tool": "osv-scanner", "path": path, "line": None, "rule": v.get("id", ""),
                            "severity": _sev(sev), "package": p.get("name", ""),
                            "ecosystem": p.get("ecosystem", ""), "version": p.get("version", ""),
                            "published": str(published)[:10]})
    return out, {"osv_future_dropped": future}


RUNNERS = {"gitleaks": run_gitleaks, "semgrep": run_semgrep, "hadolint": run_hadolint,
           "checkov": run_checkov, "zizmor": run_zizmor, "osv-scanner": run_osv}


def run_all(root, files, snapshot_date, tools, timeout=300, semgrep_config=None, semgrep_jobs=2):
    """Run each tool; one tool failing never stops the others.
    Returns (findings, status) where status has <tool>_status, <tool>_n, <tool>_s and extras."""
    snapshot_date = str(pd_iso(snapshot_date))
    findings, status = [], {}
    for tool in tools:
        key = tool.replace("-", "_")
        t0 = time.time()
        try:
            if tool == "semgrep":
                got, extra = run_semgrep(root, files, snapshot_date, timeout, semgrep_config, semgrep_jobs)
            else:
                got, extra = RUNNERS[tool](root, files, snapshot_date, timeout)
            status[f"{key}_status"] = "skipped" if "skipped" in extra else "ok"
            extra.pop("skipped", None)
            status.update(extra)
            findings += got
        except ToolError as e:
            status[f"{key}_status"] = "timeout" if str(e) == "timeout" else "error"
            status[f"{key}_error"] = str(e)[:200].replace("\n", " ")
            got = []
        except Exception as e:                                          # parser surprise
            status[f"{key}_status"] = "error"
            status[f"{key}_error"] = f"{type(e).__name__}: {e}"[:200].replace("\n", " ")
            got = []
        status[f"{key}_n"] = len(got)
        status[f"{key}_s"] = round(time.time() - t0, 1)
    return findings, status


def pd_iso(ts):
    """Any timestamp string -> 'YYYY-MM-DDTHH:MM:SS' in UTC (so it compares as text with OSV dates)."""
    from datetime import datetime, timezone
    s = str(ts).replace("Z", "+00:00")
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        d = datetime.fromisoformat(s[:19])
    if d.tzinfo is not None:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d.strftime("%Y-%m-%dT%H:%M:%S")
