#!/usr/bin/env python3
"""
12_need_scores.py - Stage 0: per-category NEED evidence for every repo snapshot.

  rules   need_score[c] in [0,1] + need_level[c] in {0,1,2,3} + an evidence record
          (fact, source, path) for every repo, from the 58 snapshot features.
          If scanner_evidence.jsonl exists, confirmed findings raise the level to 3.
  scan    run real scanners on a SAMPLE of repos, checked out at their snapshot commit:
            osv-scanner  lockfiles -> advisories PUBLISHED ON OR BEFORE the snapshot date
            zizmor       workflow findings by severity (offline mode)
            gitleaks     secrets present in the files at the snapshot
            scorecard    optional, --scorecard; runs on today's HEAD only (cannot be
                         pinned to a past commit), so it is kept out of training data
  report  how need levels line up with real adoption (validation table for the paper)

Need levels
  0  not applicable        no fact suggests the category applies (e.g. no Dockerfile)
  1  applicable, covered   applies, but the repo already has a tool for it
  2  applicable, gap       applies and nothing covers it yet
  3  confirmed             a scanner found a concrete problem at the snapshot

Run
  python 12_need_scores.py rules
  brew install osv-scanner gitleaks zizmor          # once, for scan
  caffeinate -i python 12_need_scores.py scan --sample 300
  python 12_need_scores.py rules                    # again: merges scanner evidence
  python 12_need_scores.py report

Inputs : repo_features.jsonl, deps_repo_features_strict.jsonl, actions_dataset.csv,
         extra_actions.json, repo_category_matrix.csv, deps_usage_events.csv
Outputs: need_scores.csv            repository, need_<c>, level_<c>
         need_evidence.jsonl        repository, category, level, score, facts[]
         scanner_evidence.jsonl     raw scanner results per sampled repo
         need_validation.csv        adoption rate by need level, per category
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np, pandas as pd

CATS = ["container_scanning", "dast", "dependency_scanning", "dependency_updates",
        "iac_scanning", "malware", "provenance_signing", "sast", "sbom_license",
        "secret_scanning", "workflow_hardening"]
EXCLUDE = {"other", "credential_auth", "general_security", "unknown", ""}
CODE_LANGS = ["javascript", "typescript", "python", "java", "go", "c__", "c", "c_", "php",
              "ruby", "rust", "kotlin", "swift", "scala"]
WEB_LANGS = ["javascript", "typescript", "php", "ruby", "python", "java", "go"]
# zizmor rules that fire on almost every repo (style / defence-in-depth); kept in the
# evidence text but not enough on their own to call a need "confirmed"
GITLEAKS_WEAK = {"generic-api-key"}          # high false-positive rate on its own
ZIZMOR_COMMON = {"unpinned-uses", "artipacked", "excessive-permissions", "unpinned-images"}
ECOS = ["javascript", "python", "java", "go", "ruby", "php", "rust", "dotnet"]


# ====================================================================== helpers
def load_features():
    parts = []
    for f, src in [(paths.REPO_FEATURES, "cardoen"), (paths.DEPS_REPO_FEATURES_STRICT, "deps")]:
        if Path(f).exists():
            d = pd.read_json(f, lines=True)
            if "error" in d:
                d = d[d["error"].isna()]
            d["source"] = src
            parts.append(d)
    df = pd.concat(parts, ignore_index=True, sort=False)
    df = df.drop_duplicates("repository", keep="first").reset_index(drop=True)
    return df


def slug_categories():
    def cats(raw):
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return set()
        parts = raw if isinstance(raw, (list, tuple)) else re.split(r"[;|,]", str(raw).strip("[]"))
        return {p.strip().strip("'\" ").lower() for p in parts} - {""}
    m = {}
    if Path(paths.ACTIONS_DATASET_CSV).exists():
        for _, r in pd.read_csv(paths.ACTIONS_DATASET_CSV).iterrows():
            m[str(r["slug"])] = cats(r.get("categories")) - EXCLUDE
    if Path(paths.EXTRA_ACTIONS).exists():
        for meta in json.loads(Path(paths.EXTRA_ACTIONS).read_text()).values():
            c = {("provenance_signing" if x == "provenance" else x) for x in cats(meta.get("categories"))}
            m[meta.get("slug", "")] = c - EXCLUDE
    return m


def g(r, k, default=0.0):
    v = r.get(k, default)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if np.isnan(v) else v


# ====================================================================== rules
def facts_for(r):
    """Return {category: [(kind, weight, fact, source, path)]}  kind = applies | gap"""
    F = {c: [] for c in CATS}
    snap = f"snapshot {str(r.get('snapshot_commit') or 'HEAD')[:10]}"
    ecos = [e for e in ECOS if g(r, f"f_eco_{e}") > 0]
    code = sum(g(r, f"f_lang_{l}") for l in CODE_LANGS)
    web = any(g(r, f"f_lang_{l}") > 0.2 for l in WEB_LANGS)
    nwf, nrefs = g(r, "f_n_workflows"), g(r, "f_n_action_refs")

    def add(c, kind, w, fact, path):
        F[c].append((kind, w, fact, snap, path))

    # dependency scanning / updates
    if g(r, "f_has_lockfile"):
        add("dependency_scanning", "applies", 0.6, "lockfile present", "lockfile (repo root)")
        add("dependency_updates", "applies", 0.5, "lockfile present", "lockfile (repo root)")
    for e in ecos:
        add("dependency_scanning", "applies", 0.5, f"{e} package manifest", f"{e} manifest (repo root)")
        add("dependency_updates", "applies", 0.4, f"{e} package manifest", f"{e} manifest (repo root)")
    if g(r, "x_has_dependabot") or g(r, "x_has_renovate"):
        # the actions in this category (dependabot/fetch-metadata, renovate) work WITH these bots
        add("dependency_updates", "applies", 0.5, "Dependabot/Renovate configured", ".github/")
    # containers
    if g(r, "f_has_dockerfile"):
        add("container_scanning", "applies", 0.8, "Dockerfile present", "Dockerfile")
        add("sbom_license", "applies", 0.3, "builds a container image", "Dockerfile")
    if g(r, "f_lang_dockerfile") > 0 and not g(r, "f_has_dockerfile"):
        add("container_scanning", "applies", 0.5, "Dockerfile outside the root", "language stats")
    if g(r, "f_has_k8s_helm"):
        add("container_scanning", "applies", 0.4, "Kubernetes/Helm manifests", "k8s/helm manifests")
    # infrastructure as code
    if g(r, "f_has_terraform"):
        add("iac_scanning", "applies", 0.8, "Terraform files", "*.tf")
    if g(r, "f_has_k8s_helm"):
        add("iac_scanning", "applies", 0.6, "Kubernetes/Helm manifests", "k8s/helm manifests")
    if g(r, "f_lang_hcl") > 0 and not g(r, "f_has_terraform"):
        add("iac_scanning", "applies", 0.6, "HCL code", "language stats")
    # releases -> provenance, SBOM, malware
    if g(r, "f_publishes"):
        add("provenance_signing", "applies", 0.7, "workflow publishes artifacts", ".github/workflows/")
        add("sbom_license", "applies", 0.5, "workflow publishes artifacts", ".github/workflows/")
        if ecos:
            add("malware", "applies", 0.3, "publishes packages to a registry", ".github/workflows/")
    if g(r, "f_n_releases") > 0:
        add("provenance_signing", "applies", 0.5, f"{int(g(r, 'f_n_releases'))} GitHub releases", "releases")
        add("sbom_license", "applies", 0.3, "makes GitHub releases", "releases")
    if g(r, "f_trig_release"):
        add("provenance_signing", "applies", 0.4, "release-triggered workflow", ".github/workflows/")
    # workflow hardening
    if nwf > 0:
        add("workflow_hardening", "applies", 0.4, f"{int(nwf)} workflow files", ".github/workflows/")
        if g(r, "f_trig_pull_request_target"):
            add("workflow_hardening", "gap", 0.6, "pull_request_target trigger", ".github/workflows/")
        if nrefs > 0 and g(r, "f_pinned_ratio") < 0.5:
            add("workflow_hardening", "gap", 0.4,
                f"{int(round(100 * (1 - g(r, 'f_pinned_ratio'))))}% of actions not pinned to a SHA",
                ".github/workflows/")
        if not g(r, "f_has_permissions_block"):
            add("workflow_hardening", "gap", 0.3, "no permissions: block", ".github/workflows/")
        if g(r, "f_self_hosted"):
            add("workflow_hardening", "gap", 0.4, "self-hosted runners", ".github/workflows/")
        if g(r, "f_trig_workflow_run"):
            add("workflow_hardening", "gap", 0.3, "workflow_run trigger", ".github/workflows/")
    # secrets
    if code > 0:
        add("secret_scanning", "applies", 0.2, "source code present", "repository")
    if g(r, "f_secrets_refs") > 0:
        add("secret_scanning", "applies", 0.5, f"{int(g(r, 'f_secrets_refs'))} secrets.* references",
            ".github/workflows/")
    if g(r, "f_deploys_cloud"):
        add("secret_scanning", "applies", 0.4, "deploys to a cloud provider", ".github/workflows/")
        add("dast", "applies", 0.4, "deploys to a cloud provider", ".github/workflows/")
    # SAST / DAST
    if code > 0.2:
        add("sast", "applies", 0.6, f"{round(100 * code)}% of code in analysable languages", "language stats")
    if web and g(r, "f_has_dockerfile"):
        add("dast", "applies", 0.3, "web-language service in a container", "Dockerfile")
    return F


def covered_categories(r, slug_cats):
    cov = set()
    for s in str(r.get("x_existing_security_actions") or "").split(";"):
        cov |= slug_cats.get(s, set())
    if g(r, "x_has_snyk"):
        cov.add("dependency_scanning")
    return cov


def scanner_facts(ev):
    """scanner_evidence row -> {category: [(fact, source, path)]} for confirmed findings"""
    out = {}
    osv = ev.get("osv") or {}
    if osv.get("vulns_known_at_snapshot", 0) > 0:
        f = (f"{osv['vulns_known_at_snapshot']} advisories known at snapshot "
             f"in {osv.get('n_packages', '?')} packages", "osv-scanner", ";".join(osv.get("files", [])[:3]))
        out.setdefault("dependency_scanning", []).append(f)
        out.setdefault("dependency_updates", []).append(f)
    z = ev.get("zizmor") or {}
    if z.get("high_serious", 0) > 0:          # high severity, excluding the near-universal rules
        out.setdefault("workflow_hardening", []).append(
            (f"{z['high_serious']} high-severity zizmor findings "
             f"({', '.join(z.get('serious_rules', [])[:3])})",
             "zizmor", ";".join(z.get("files", [])[:3])))
    gl = ev.get("gitleaks") or {}
    strong = [x for x in gl.get("rules", []) if x not in GITLEAKS_WEAK]
    if gl.get("findings", 0) > 0 and strong:
        out.setdefault("secret_scanning", []).append(
            (f"{gl['findings']} possible secrets ({', '.join(strong[:3])})",
             "gitleaks", ";".join(gl.get("files", [])[:3])))
    return out


def cmd_rules(args):
    df = load_features()
    slug_cats = slug_categories()
    scan = {}
    if Path(paths.SCANNER_EVIDENCE).exists():
        for l in open(paths.SCANNER_EVIDENCE):
            x = json.loads(l)
            if not x.get("error"):
                scan[x["repository"]] = x
    rows, ev_out = [], open(paths.NEED_EVIDENCE, "w")
    for _, r in df.iterrows():
        F = facts_for(r)
        cov = covered_categories(r, slug_cats)
        sf = scanner_facts(scan[r["repository"]]) if r["repository"] in scan else {}
        row = {"repository": r["repository"], "source": r["source"],
               "scanned": r["repository"] in scan}
        for c in CATS:
            applies = [f for f in F[c] if f[0] == "applies"]
            gaps = [f for f in F[c] if f[0] == "gap"]
            score = 1 - np.prod([1 - f[1] for f in applies + gaps]) if applies else 0.0
            if not applies:
                level = 0
            elif c in cov:
                level, score = 1, score * 0.3
            else:
                level = 2
            if c in sf and level >= 1:
                level, score = 3, max(score, 0.9)
            row[f"need_{c}"] = round(float(score), 3)
            row[f"level_{c}"] = level
            if level > 0:
                facts = [{"fact": f[2], "source": f[3], "path": f[4], "kind": f[0]} for f in applies + gaps]
                if c in cov:
                    facts.append({"fact": "already covered by an existing tool", "source": "workflow",
                                  "path": ".github/", "kind": "covered"})
                facts += [{"fact": a, "source": b, "path": p, "kind": "confirmed"} for a, b, p in sf.get(c, [])]
                ev_out.write(json.dumps({"repository": r["repository"], "category": c, "level": level,
                                         "score": row[f"need_{c}"], "facts": facts}) + "\n")
        rows.append(row)
    ev_out.close()
    out = pd.DataFrame(rows)
    out.to_csv(paths.NEED_SCORES, index=False)
    lv = pd.DataFrame({c: out[f"level_{c}"].value_counts().reindex([0, 1, 2, 3]).fillna(0).astype(int)
                       for c in CATS}).T
    lv.columns = ["L0 n/a", "L1 covered", "L2 gap", "L3 confirmed"]
    print(f"{len(out):,} repos ({out.scanned.sum():,} with scanner evidence)\n")
    print(lv.to_string())
    print("\nWrote need_scores.csv and need_evidence.jsonl")


# ====================================================================== scan
def run(cmd, cwd=None, timeout=300):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    except FileNotFoundError:
        return -2, "", f"{cmd[0]} not installed"


def checkout(repo, sha, dest):
    run(["git", "init", "-q"], cwd=dest)
    run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=dest)
    code, _, err = run(["git", "fetch", "-q", "--depth", "1", "origin", sha], cwd=dest, timeout=240)
    if code != 0:
        return f"fetch failed: {err.strip()[:120]}"
    code, _, err = run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest, timeout=120)
    return None if code == 0 else f"checkout failed: {err.strip()[:120]}"


def checkout_workflows(repo, sha, dest):
    """fast: fetch only the tree, then materialise .github/workflows"""
    run(["git", "init", "-q"], cwd=dest)
    run(["git", "remote", "add", "origin", f"https://github.com/{repo}.git"], cwd=dest)
    code, _, err = run(["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha],
                       cwd=dest, timeout=180)
    if code != 0:
        return f"fetch failed: {err.strip()[:120]}"
    run(["git", "sparse-checkout", "set", "--no-cone", ".github/workflows"], cwd=dest)
    code, _, err = run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest, timeout=180)
    return None if code == 0 else f"checkout failed: {err.strip()[:120]}"


def cmd_rezizmor(args):
    """re-run zizmor for already-scanned repos that lack the high_serious field"""
    rows = [json.loads(l) for l in open(paths.SCANNER_EVIDENCE) if l.strip()]
    todo = [i for i, r in enumerate(rows) if not r.get("error")
            and "high_serious" not in (r.get("zizmor") or {})]
    print(f"{len(todo)} repos need a zizmor re-run")
    for n, i in enumerate(todo, 1):
        r = rows[i]
        tmp = tempfile.mkdtemp(prefix="wf_")
        try:
            err = checkout_workflows(r["repository"], r.get("snapshot_commit") or "HEAD", tmp)
            r["zizmor"] = {"error": err} if err else scan_zizmor(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        z = r["zizmor"]
        print(f"[{n}/{len(todo)}] {r['repository']}: serious={z.get('high_serious', z.get('error'))}")
        if n % 25 == 0 or n == len(todo):
            with open(paths.SCANNER_EVIDENCE, "w") as f:
                for x in rows:
                    f.write(json.dumps(x) + "\n")
    print("Updated scanner_evidence.jsonl  -> now run:  python 12_need_scores.py rules")


def scan_osv(path, snap_date):
    out_json = None
    for cmd in (["osv-scanner", "scan", "source", "-r", "--format", "json", path],
                ["osv-scanner", "--format", "json", "-r", path]):
        code, so, se = run(cmd, timeout=300)
        if code == -2:
            return {"error": "osv-scanner not installed"}
        if so.strip().startswith("{"):
            out_json = so; break
    if not out_json:
        if "no package sources found" in (se or "").lower() or "no lockfiles" in (se or "").lower():
            return {"vulns_known_at_snapshot": 0, "vulns_total_today": 0, "n_packages": 0, "files": []}
        return {"error": f"osv-scanner failed: {(se or '').strip().splitlines()[-1][:150] if se else code}"}
    j = json.loads(out_json)
    known, total, pkgs, files, nodate = set(), set(), set(), set(), set()
    cutoff = pd.Timestamp(snap_date) if snap_date else None
    for res in j.get("results", []):
        src = ((res.get("source") or {}).get("path") or "").replace(path, "").lstrip("/")
        for pk in res.get("packages", []):
            for v in pk.get("vulnerabilities", []):
                total.add(v.get("id"))
                pub = v.get("published")
                if not pub:
                    nodate.add(v.get("id")); continue
                if cutoff is None or pd.Timestamp(pub) <= cutoff:
                    known.add(v.get("id"))
                    pkgs.add((pk.get("package") or {}).get("name"))
                    files.add(src)
    return {"vulns_known_at_snapshot": len(known), "vulns_total_today": len(total),
            "vulns_no_date": len(nodate), "n_packages": len(pkgs), "files": sorted(files),
            "ids": sorted(known)[:20]}


def scan_zizmor(path):
    wf = Path(path) / ".github" / "workflows"
    if not wf.exists():
        return {"high": 0, "medium": 0, "low": 0, "files": [], "top_rules": [],
                "high_serious": 0, "serious_rules": [], "no_workflows": True}
    code, so, se = run(["zizmor", "--offline", "--format", "json", str(wf)], timeout=300)
    if code == -2:
        return {"error": "zizmor not installed"}
    try:
        items = json.loads(so) if so.strip() else []
    except json.JSONDecodeError:
        return {"error": f"zizmor output not JSON: {se.strip()[:120]}"}
    sev = {"high": 0, "medium": 0, "low": 0, "informational": 0, "unknown": 0}
    rules, files, serious = {}, set(), {}
    for f in items:
        s = str(((f.get("determinations") or {}).get("severity")) or "unknown").lower()
        sev[s if s in sev else "unknown"] += 1
        rid = f.get("ident") or f.get("rule") or "?"
        if s == "high" and rid not in ZIZMOR_COMMON:
            serious[rid] = serious.get(rid, 0) + 1
        rules[rid] = rules.get(rid, 0) + 1
        for loc in f.get("locations", []) or []:
            txt = json.dumps(loc)
            m = re.search(r'"(?:given_path|verbatim_path)":\s*"([^"]+)"', txt)
            if m:
                files.add(m.group(1).replace(path, "").lstrip("/"))
    top = [k for k, _ in sorted(rules.items(), key=lambda kv: -kv[1])]
    return {**{k: v for k, v in sev.items()}, "files": sorted(files)[:10], "top_rules": top[:5],
            "high_serious": sum(serious.values()),
            "serious_rules": [k for k, _ in sorted(serious.items(), key=lambda kv: -kv[1])][:5]}


def scan_gitleaks(path):
    rep = Path(tempfile.mkdtemp()) / "gl.json"
    code, so, se = run(["gitleaks", "detect", "--no-git", "--no-banner", "--source", path,
                        "--report-format", "json", "--report-path", str(rep), "--exit-code", "0"],
                       timeout=300)
    if code == -2:
        return {"error": "gitleaks not installed"}
    try:
        items = json.loads(rep.read_text()) if rep.exists() else []
    except json.JSONDecodeError:
        items = []
    shutil.rmtree(rep.parent, ignore_errors=True)
    rules = sorted({i.get("RuleID", "?") for i in items})
    files = sorted({str(i.get("File", "")).replace(path, "").lstrip("/") for i in items})
    return {"findings": len(items), "rules": rules[:10], "files": files[:10]}


def scan_scorecard(repo):
    code, so, se = run(["scorecard", f"--repo=github.com/{repo}", "--format", "json"], timeout=600)
    if code == -2:
        return {"error": "scorecard not installed"}
    try:
        j = json.loads(so)
    except json.JSONDecodeError:
        return {"error": se.strip()[:120]}
    return {"head_only": True, "score": j.get("score"),
            "failing": [c["name"] for c in j.get("checks", []) if (c.get("score") or 0) >= 0
                        and (c.get("score") or 0) < 5]}


def cmd_scan(args):
    if not os.environ.get("GITHUB_TOKEN") and args.scorecard:
        print("note: scorecard needs GITHUB_AUTH_TOKEN or GITHUB_TOKEN")
    df = load_features()
    labels = adoption_labels()
    df = df.merge(labels, on="repository", how="left")
    df["any_adopt"] = df[[c for c in CATS if c in df]].fillna(0).sum(1) > 0
    done = set()
    if Path(paths.SCANNER_EVIDENCE).exists():
        done = {json.loads(l)["repository"] for l in open(paths.SCANNER_EVIDENCE)}
    # stratified sample: half adopters / half non-adopters, across both sources
    rng = np.random.default_rng(args.seed)
    pools = [df[df.any_adopt & (df.source == s)] for s in ("cardoen", "deps")] + \
            [df[~df.any_adopt]]
    per = max(1, args.sample // 4)
    take = [pools[0].sample(min(per, len(pools[0])), random_state=args.seed),
            pools[1].sample(min(per, len(pools[1])), random_state=args.seed),
            pools[2].sample(min(args.sample - 2 * per, len(pools[2])), random_state=args.seed)]
    sample = pd.concat(take)
    todo = sample[~sample.repository.isin(done)]
    print(f"sample {len(sample)} repos ({len(done)} already scanned), {len(todo)} to go")
    with open(paths.SCANNER_EVIDENCE, "a") as out:
        for i, r in enumerate(todo.itertuples(), 1):
            t0 = time.time()
            rec = {"repository": r.repository, "snapshot_commit": r.snapshot_commit,
                   "snapshot_date": r.snapshot_date, "source": r.source}
            tmp = tempfile.mkdtemp(prefix="scan_")
            try:
                sha = r.snapshot_commit if isinstance(r.snapshot_commit, str) and r.snapshot_commit else "HEAD"
                err = checkout(r.repository, sha, tmp)
                if err:
                    rec["error"] = err
                else:
                    rec["osv"] = scan_osv(tmp, r.snapshot_date)
                    rec["zizmor"] = scan_zizmor(tmp)
                    rec["gitleaks"] = scan_gitleaks(tmp)
                    if args.scorecard:
                        rec["scorecard"] = scan_scorecard(r.repository)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            out.write(json.dumps(rec) + "\n"); out.flush()
            osv = (rec.get("osv") or {}).get("vulns_known_at_snapshot", "-")
            z = rec.get("zizmor") or {}
            gl = (rec.get("gitleaks") or {}).get("findings", "-")
            print(f"[{i}/{len(todo)}] {r.repository}: "
                  + (rec["error"] if "error" in rec else
                     f"osv={osv} zizmor(h/m)={z.get('high', '-')}/{z.get('medium', '-')} "
                     f"serious={z.get('high_serious', '-')} gitleaks={gl}")
                  + f"  ({time.time() - t0:.0f}s)")
    print("\nWrote scanner_evidence.jsonl  -> now run:  python 12_need_scores.py rules")


# ====================================================================== report
def adoption_labels():
    parts = []
    if Path(paths.REPO_CATEGORY_MATRIX).exists():
        parts.append(pd.read_csv(paths.REPO_CATEGORY_MATRIX))
    if Path(paths.DEPS_USAGE_EVENTS).exists():
        ev = pd.read_csv(paths.DEPS_USAGE_EVENTS)
        lab = {}
        for repo, cs in zip(ev["repository"], ev["categories"].fillna("")):
            for c in str(cs).split(";"):
                if c in CATS:
                    lab.setdefault(repo, set()).add(c)
        parts.append(pd.DataFrame([{"repository": k, **{c: int(c in v) for c in CATS}}
                                   for k, v in lab.items()]))
    lab = pd.concat(parts, ignore_index=True).drop_duplicates("repository")
    return lab[["repository"] + [c for c in CATS if c in lab]]


def cmd_report(args):
    ns = pd.read_csv(paths.NEED_SCORES)
    lab = adoption_labels()
    d = ns.merge(lab, on="repository", how="inner", suffixes=("", "_y"))
    rows = []
    for c in CATS:
        if c not in d:
            continue
        y = d[c].fillna(0).astype(int)
        row = {"category": c, "adopters": int(y.sum()),
               "adopters_with_level>=1": round(float((d.loc[y == 1, f"level_{c}"] >= 1).mean()), 3)
               if y.sum() else None}
        for L in (0, 1, 2, 3):
            m = d[f"level_{c}"] == L
            row[f"adopt_rate_L{L}"] = round(float(y[m].mean()), 3) if m.sum() else None
            row[f"n_L{L}"] = int(m.sum())
        sc = d["scanned"].astype(bool) & (d[f"level_{c}"] >= 1)
        if sc.any():
            l3 = d[f"level_{c}"] == 3
            row["scanned_adopt_rate_L3"] = round(float(y[sc & l3].mean()), 3) if (sc & l3).any() else None
            row["scanned_adopt_rate_L1_2"] = round(float(y[sc & ~l3].mean()), 3) if (sc & ~l3).any() else None
            row["scanned_n_L3"] = int((sc & l3).sum())
        try:
            from sklearn.metrics import roc_auc_score
            row["need_score_auc"] = round(roc_auc_score(y, d[f"need_{c}"]), 3) if 0 < y.sum() < len(y) else None
        except ImportError:
            pass
        rows.append(row)
    rep = pd.DataFrame(rows)
    rep.to_csv(paths.NEED_VALIDATION, index=False)
    pd.set_option("display.width", 220)
    print("adopters_with_level>=1 = how often the rules say 'applies' for repos that DID adopt (recall)")
    print("adopt_rate_L* = share of repos at that need level that adopted (should rise with level)\n")
    print(rep.to_string(index=False))
    print("\nWrote need_validation.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rules")
    s = sub.add_parser("scan")
    s.add_argument("--sample", type=int, default=300)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--scorecard", action="store_true", help="also run Scorecard on today's HEAD")
    sub.add_parser("report")
    sub.add_parser("rezizmor", help="re-run zizmor only, for repos scanned with an older version")
    a = ap.parse_args()
    {"rules": cmd_rules, "scan": cmd_scan, "report": cmd_report, "rezizmor": cmd_rezizmor}[a.cmd](a)