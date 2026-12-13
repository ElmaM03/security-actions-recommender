"""Live recommender built on the code model (steps 17-23). Used by g_code_model/23_recommend.py, and later
by the web app.

    rec = CodeRecommender()                    # loads models/code_model/transformer_final.pt (step 23a)
    out = rec.recommend("owner/repo")          # today's code on the default branch
    out = rec.recommend("owner/repo", cutoff_commit=sha)   # backtest: the code just before `sha`

What happens for one repo (the same steps as training, so the model sees the same kind of input):
  1. fetch    the latest commit (or the parent of cutoff_commit) with git, public repos only, no token
  2. gate     a repo with no source/manifest/IaC/Dockerfile, or tiny, gets no recommendation
  3. scan     the 6 scanners of step 18. Live, osv-scanner keeps ALL advisories known today;
              in a backtest only those published before the snapshot (as in training)
  4. embed    the same file selection and CodeT5+ encoder as step 19 (local, Apple GPU if available)
  5. score    the final transformers of step 23a, averaged, calibrated probabilities
  6. hide     categories the repo already covers (security actions in its workflows, Dependabot, Renovate)
  7. explain  only with checks that step 22 showed are faithful:
                - which groups of repo-table features push the score up (blank one group, score again)
                - which kinds of files push it up (remove all files of one kind, score again), and
                  within them the files whose removal hurts most
                - concrete scanner findings with file:line for the category's tool
                - similar training repos (other owners) that adopted the category
              Attention weights are NOT used as explanations (step 22: weakly faithful).
  8. actions  the best Marketplace actions per category (same ranking as the earlier recommender)
     iac_scanning is not a model category; it is recommended by a rule when the repo has IaC files.
The code is deleted after step 4; nothing is stored.
"""
import importlib.util
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import torch

import code_embed
import detectors
import paths
import snapshot

_spec = importlib.util.spec_from_file_location(
    "transformer21", Path(__file__).resolve().parent / "g_code_model" / "21_train_transformer.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
B = T.B

BUNDLE = str(Path(paths.MODELS_CODE_DIR) / "transformer_final.pt")
SEV = {"high": 0, "medium": 1, "low": 2, "info": 3}
TOOL_FOR = {**B.RULE_TOOL, "iac_scanning": "checkov"}
TOOL_NAME = {"semgrep": "semgrep", "osv_scanner": "osv-scanner", "hadolint": "hadolint", "zizmor": "zizmor",
             "gitleaks": "gitleaks", "checkov": "checkov"}
NICE = {"sast": "code scanning (SAST)", "dependency_scanning": "dependency vulnerability scanning",
        "provenance_signing": "build provenance / signing", "workflow_hardening": "workflow hardening",
        "dependency_updates": "automated dependency updates", "container_scanning": "container image scanning",
        "secret_scanning": "secret scanning", "sbom_license": "SBOM / license checks",
        "iac_scanning": "infrastructure-as-code scanning"}
LANG_ECO = {"javascript": "javascript", "typescript": "javascript", "python": "python", "java": "java",
            "kotlin": "java", "scala": "java", "go": "go", "ruby": "ruby", "php": "php", "rust": "rust",
            "c#": "dotnet", "f#": "dotnet", "hcl": "terraform"}
USES = re.compile(r"""^\s*-?\s*uses:\s*['"]?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)""", re.M)


# --------------------------------------------------------------------------- fetching
def fetch_head(repo, keep_dir, timeout=600, max_blob="1m"):
    """Latest commit of the default branch -> (info, files); same file list format as step 17."""
    tmp = tempfile.mkdtemp(prefix="head_")
    try:
        t0 = time.time()
        snapshot._git(["init", "-q"], tmp, 30)
        snapshot._git(["remote", "add", "origin", f"https://github.com/{repo}.git"], tmp, 30)
        r = snapshot._git(["fetch", "-q", "--no-tags", "--depth", "1", f"--filter=blob:limit={max_blob}",
                           "origin", "HEAD"], tmp, timeout)
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "replace")
            raise snapshot.SnapshotError(snapshot._classify_fetch_error(err), err.strip()[-300:])
        sha = snapshot._git(["rev-parse", "FETCH_HEAD"], tmp, 30).stdout.decode().strip()
        date = snapshot._git(["log", "-1", "--format=%cI", sha], tmp, 30).stdout.decode().strip()
        files = snapshot._read_tree(tmp, sha, keep_dir)
        if not files:
            raise snapshot.SnapshotError("empty_tree", "repo has no files")
        return {"snapshot_commit": sha, "snapshot_date": date, "fetch_s": round(time.time() - t0, 1)}, files
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- features (as in steps 19-21)
def structure_row(files):
    """Same numbers as step 20's structure_features()."""
    cnt = Counter(f["kind"] for f in files)
    lines = defaultdict(int)
    for f in files:
        lines[f["kind"]] += f.get("lines") or 0
    langs = Counter(f["lang"] for f in files if f["kind"] == "source" and f["lang"])
    d = {"n_files": len(files), "max_depth": max(f["path"].count("/") for f in files),
         "n_langs": len(langs), "top_lang": langs.most_common(1)[0][0] if langs else ""}
    d.update({f"n_{kd}": cnt.get(kd, 0) for kd in B.KINDS})
    d.update({f"lines_{kd}": lines.get(kd, 0) for kd in ("source", "test", "config", "docs")})
    return d


def detector_row(findings, status, tab_cols):
    """Same numbers as step 20's detector_features() for one snapshot."""
    c, rules, pkgs = Counter(), defaultdict(set), set()
    for f in findings:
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
    extra = [x for x in tab_cols if x.startswith(("z:", "cwe:"))]
    base = []
    for t in T.TOOLS:
        base += [f"{t}_n", f"{t}_high", f"{t}_medium", f"{t}_rules"]
    base.append("osv_scanner_pkgs")
    d = {col: float(c.get(col, 0)) for col in base + extra}
    for t in T.TOOLS:
        st = status.get(f"{t}_status")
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
    return d


def tab_vector(raw, bundle):
    """Raw numbers -> the standardised [TAB] input (log1p, language one-hot, train mean/sd)."""
    x = np.zeros(len(bundle["tab_cols"]), np.float32)
    for j, col in enumerate(bundle["tab_cols"]):
        if col.startswith("lang_"):
            x[j] = float(raw.get("top_lang") == col[5:])
        else:
            v = raw.get(col, 0.0)
            x[j] = v if col.endswith(("_ran", "_failed")) else np.log1p(v)
    return np.nan_to_num((x - bundle["mu"]) / bundle["sd"]).astype(np.float32)


def file_finding_vectors(findings):
    """Same as step 21's file_findings() for one snapshot. zizmor is skipped: in step 18 its findings had
    no file path (parser bug, fixed since), so the trained model never saw per-file zizmor numbers."""
    d = {}
    for f in findings:
        if f["tool"] == "zizmor":
            continue
        v = d.setdefault(f["path"], np.zeros(2 * len(T.TOOLS), np.float32))
        i = T.TOOLS.index(f["tool"].replace("-", "_"))
        v[2 * i] += 1
        v[2 * i + 1] += {"high": 1.0, "medium": 0.5}.get(f["severity"], 0.0)
    return d


def table_group(col):
    for t in T.TOOLS:
        if col.startswith(t + "_"):
            return t
    if col.startswith("z:"):
        return "zizmor"
    if col.startswith("cwe:"):
        return "semgrep"
    if col.startswith("lang_"):
        return "language"
    return "structure"


def strength(lift):
    """Plain label for how a category's score compares with a typical repository (training prevalence)."""
    if lift is None:
        return "rule"
    if lift >= 1.5:
        return "strong"
    if lift >= 1.2:
        return "moderate"
    return "weak"


STRENGTH_TEXT = {"strong": "well above a typical repository", "moderate": "above a typical repository",
                 "weak": "about the same as a typical repository, so a weak signal"}


def adoption_text(out):
    """One sentence about the adoption head. The model learned from repositories BEFORE their first security
    action, so for a repository that already uses one the score is a likeness, not a forecast."""
    p = out["p_adoption"]
    if out.get("existing"):
        return (f"This repository already uses security tooling, so the adoption score ({p:.0%}) only says how much "
                "it resembles repositories that adopt security actions; it is not a forecast.")
    return f"Estimated chance that this repository adopts a security action: {p:.0%}."


def existing_coverage(root, files, actions):
    """Security actions already used in the workflows, and the categories they cover."""
    by_repo = defaultdict(set)
    for a in actions:
        by_repo[a["repo"].lower()].update(a.get("categories", []))
    used, covered = set(), set()
    for f in files:
        if f["kind"] != "workflow":
            continue
        try:
            text = root.joinpath(*PurePosixPath(f["path"]).parts).read_text("utf-8", "replace")
        except OSError:
            continue
        for u in USES.findall(text):
            u = u.lower()
            if by_repo.get(u):
                used.add(u)
                covered |= by_repo[u]
    names = {f["path"].lower() for f in files}
    if names & {".github/dependabot.yml", ".github/dependabot.yaml"}:
        used.add("dependabot.yml")
        covered.add("dependency_updates")
    if names & {"renovate.json", "renovate.json5", ".renovaterc", ".renovaterc.json", ".github/renovate.json",
                ".github/renovate.json5"}:
        used.add("renovate config")
        covered.add("dependency_updates")
    return sorted(used), covered


def repo_ecosystems(files, raw):
    lines = Counter()
    for f in files:
        if f["kind"] == "source" and f["lang"]:
            lines[f["lang"].lower()] += f.get("lines") or 0
    tot = max(sum(lines.values()), 1)
    eco = {LANG_ECO[l] for l, n in lines.items() if l in LANG_ECO and n / tot >= 0.2}
    if raw.get("n_container"):
        eco.add("docker")
    if lines.get("hcl"):
        eco.add("terraform")
    return eco


def _rule_name(f):
    r = str(f["rule"])
    if f["tool"] == "semgrep":                 # ids carry the local rules-file location; keep the rule itself
        r = r.rsplit(".", 1)[-1]
    return r


def _finding_text(f):
    loc = (f["path"] or "a workflow") + (f":{f['line']}" if f.get("line") not in (None, "", 0) else "")
    return f"{TOOL_NAME.get(f['tool'].replace('-', '_'), f['tool'])}: {_rule_name(f)} ({f['severity']}) in {loc}"


# --------------------------------------------------------------------------- recommender
class CodeRecommender:
    def __init__(self, bundle_path=BUNDLE, device="cpu", embed_device=None, tools=None, tool_timeout=300):
        if not Path(bundle_path).exists():
            raise SystemExit(f"{bundle_path} not found - run step 23a first: python src/g_code_model/23a_train_final.py")
        self.b = torch.load(bundle_path, map_location="cpu", weights_only=False)
        cfg = self.b["config"]
        self.models = []
        for st in self.b["states"]:
            m = T.FileTransformer(cfg["emb_dim"], cfg["meta_dim"], cfg["tab_dim"], cfg["n_out"], 0,
                                  d=cfg["d"], layers=cfg["layers"], p=cfg["p"])
            m.load_state_dict(st)
            self.models.append(m.to(device).eval())
        self.device = device
        self.embed_device = embed_device
        self._embedder = None
        want = tools or detectors.ALL_TOOLS
        have = detectors.available(want)
        self.tools = [t for t in want if have[t]]
        self.missing_tools = [t for t in want if not have[t]]
        self.tool_timeout = tool_timeout
        self.semgrep_config = paths.SEMGREP_RULES if Path(paths.SEMGREP_RULES).exists() else "p/default"
        from recommender import Recommender                  # action catalogue + trust ranking
        self._R = Recommender
        self.actions = Recommender._load_actions("hybrid")
        ref = self.b["ref"]
        self.ref_E = ref["E"].astype(np.float32)
        self.ref_Y = ref["Y"]
        self.ref_repo = np.array(ref["repository"])
        self.ref_owner = np.array(ref["owner"])

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = code_embed.Embedder("codet5p", device=self.embed_device)
        return self._embedder

    # ------------------------------------------------------------------ model calls
    @torch.no_grad()
    def _probs(self, emb, meta, pad, tab):
        """Mean calibrated probability over the saved models. emb [B, L, dim] etc. (numpy)."""
        e, m = torch.from_numpy(emb).to(self.device), torch.from_numpy(meta).to(self.device)
        p_, t = torch.from_numpy(pad).to(self.device), torch.from_numpy(tab).to(self.device)
        out = 0
        for mdl in self.models:
            o, _, _ = mdl(e, m, p_, t)
            out = out + torch.sigmoid(o - mdl.logit_shift)
        return (out / len(self.models)).cpu().numpy()

    def _variants(self, V, M, tab, keep_lists, tabs=None, chunk=64):
        """Score several versions of one repo: keep_lists[i] = file rows kept, tabs[i] = its [TAB]."""
        res = []
        for s in range(0, len(keep_lists), chunk):
            kl = keep_lists[s:s + chunk]
            L = max(1, max(len(k) for k in kl))
            emb = np.zeros((len(kl), L, V.shape[1]), np.float32)
            meta = np.zeros((len(kl), L, M.shape[1]), np.float32)
            pad = np.ones((len(kl), L), bool)
            for b, k in enumerate(kl):
                emb[b, :len(k)], meta[b, :len(k)], pad[b, :len(k)] = V[k], M[k], False
            pad[pad.all(1), 0] = False
            tb = np.stack(tabs[s:s + chunk]) if tabs is not None else np.repeat(tab[None], len(kl), 0)
            res.append(self._probs(emb, meta, pad, tb))
        return np.concatenate(res)

    # ------------------------------------------------------------------ main entry
    def analyse(self, repo, cutoff_commit=None, timeout=600):
        """Fetch, gate, scan, embed. Returns a dict with everything needed to score (code is deleted)."""
        tm = {}
        tmp = tempfile.mkdtemp(prefix="rec_")
        try:
            root = Path(tmp).resolve() / "repo"
            t0 = time.time()
            if cutoff_commit:
                info, files = snapshot.fetch_snapshot(repo, cutoff_commit, timeout=timeout, keep_dir=root)
                as_of = info["snapshot_date"]                 # backtest: only advisories known back then
            else:
                info, files = fetch_head(repo, root, timeout=timeout)
                as_of = datetime.now(timezone.utc).isoformat(timespec="seconds")
            tm["fetch_s"] = round(time.time() - t0, 1)
            raw = structure_row(files)
            g = self.b["gate"]
            nothing = not (raw["n_source"] or raw["n_manifest"] or raw["n_iac"] or raw["n_container"])
            tiny = raw["lines_source"] < g["t_lines"] and raw["n_files"] < g["t_files"]
            base = {"repository": repo, "snapshot_commit": info["snapshot_commit"],
                    "snapshot_date": info["snapshot_date"], "as_of": as_of, "files": files, "raw": raw,
                    "timings": tm}
            if nothing or tiny:
                return {**base, "gate": "nothing to secure" if nothing else "too small to judge"}

            existing, covered = existing_coverage(root, files, self.actions)
            t0 = time.time()
            findings, status = detectors.run_all(str(root), files, as_of, self.tools, timeout=self.tool_timeout,
                                                 semgrep_config=self.semgrep_config, semgrep_jobs=4)
            tm["scan_s"] = round(time.time() - t0, 1)

            t0 = time.time()
            chosen = code_embed.select_files(files, self.b["embedder"]["max_files"])
            items, meta = [], []
            for f in chosen:
                try:
                    text = root.joinpath(*PurePosixPath(f["path"]).parts).read_bytes().decode("utf-8", "replace")
                except OSError:
                    continue
                items.append((f["path"], text))
                meta.append({"path": f["path"], "kind": f["kind"], "lang": f["lang"], "lines": f["lines"],
                             "depth": code_embed._depth(f["path"]), "tier": f["tier"]})
            if not items:
                return {**base, "gate": "no readable text files"}
            vecs, n_chunks = self.embedder.embed_texts(items)
            for m_, n in zip(meta, n_chunks):
                m_["n_chunks"] = n
            tm["embed_s"] = round(time.time() - t0, 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        raw.update(detector_row(findings, status, self.b["tab_cols"]))
        return {**base, "gate": None, "findings": findings, "tool_status": status, "existing": existing,
                "covered": covered, "vectors": vecs.astype(np.float16), "file_meta": meta}

    def score(self, a, k=3, min_score=0.05, explain=True, n_files=3, exclude_repo=None):
        """Scores, recommendations and explanations for the output of analyse()."""
        if a["gate"]:
            return {"gate": a["gate"], "shown": []}
        t0 = time.time()
        key = ("live", a["snapshot_commit"])
        ((V, M, paths_),), _ = T.build_file_inputs([key], {key: (a["vectors"], a["file_meta"])},
                                                {key: file_finding_vectors(a["findings"])}, self.b["file_langs"])
        V = V.astype(np.float32)
        tab = tab_vector(a["raw"], self.b)
        n = len(V)
        allf = list(range(n))
        p = self._variants(V, M, tab, [allf])[0]
        targets, heads = self.b["targets"], self.b["heads"]
        prev = self.b["prevalence"]
        kinds = [m["kind"] for m in a["file_meta"]]

        # explanation variants, scored in one go: blank each table group, drop each kind of file
        groups = defaultdict(list)
        for j, col in enumerate(self.b["tab_cols"]):
            groups[table_group(col)].append(j)
        g_names = [gname for gname in groups if gname in ("structure", "language") or gname in
                   {t.replace("-", "_") for t in self.tools}]
        g_tabs = []
        for gname in g_names:
            tb = tab.copy()
            tb[groups[gname]] = 0.0                                      # = the average training repo
            g_tabs.append(tb)
        k_names = sorted(set(kinds))
        k_keep = [[r for r in allf if kinds[r] != kd] for kd in k_names]
        pv = self._variants(V, M, tab, [allf] * len(g_tabs) + k_keep, g_tabs + [tab] * len(k_keep)) \
            if explain else None
        g_drop = {gname: p - pv[i] for i, gname in enumerate(g_names)} if explain else {}
        k_drop = {kd: p - pv[len(g_names) + i] for i, kd in enumerate(k_names)} if explain else {}

        order = sorted(range(len(heads)), key=lambda c: -p[1 + c])
        ranked = [(heads[c], 1 + c) for c in order if heads[c] not in a["covered"]]
        shown, eco = [], repo_ecosystems(a["files"], a["raw"])
        me = a["repository"].split("/")[0].lower()
        e_me = a["vectors"].astype(np.float32).mean(0)
        e_me /= max(np.linalg.norm(e_me), 1e-8)
        for cat, j in [(c, j) for c, j in ranked if p[j] >= min_score][:k]:
            rec = {"category": cat, "name": NICE.get(cat, cat), "score": float(p[j]),
                   "lift": float(p[j] / max(prev[j], 1e-6)), "source": "model",
                   "strength": strength(float(p[j] / max(prev[j], 1e-6))),
                   "actions": self._actions(cat, eco)}
            if explain:
                rec.update(self._explain(a, j, cat, g_drop, k_drop, V, M, tab, kinds, paths_, n_files,
                                         me, e_me, exclude_repo))
            shown.append(rec)
        if a["raw"].get("n_iac", 0) > 0 and "iac_scanning" not in a["covered"]:
            ck = sorted([f for f in a["findings"] if f["tool"] == "checkov"], key=lambda f: SEV.get(f["severity"], 9))
            shown.append({"category": "iac_scanning", "name": NICE["iac_scanning"], "score": None, "lift": None,
                          "strength": "rule", "source": "rule", "actions": self._actions("iac_scanning", eco),
                          "why": [f"{a['raw']['n_iac']} infrastructure-as-code files (Terraform, Kubernetes, Helm, ...)"]
                          + ([f"checkov found {len(ck)} misconfigurations"] if ck else []),
                          "findings": [_finding_text(f) for f in ck[:3]]})
        a["timings"]["model_s"] = round(time.time() - t0, 1)
        return {"gate": None, "p_adoption": float(p[0]), "scores": {targets[j]: float(p[j]) for j in range(len(p))},
                "covered": sorted(a["covered"]), "existing": a["existing"], "shown": shown,
                "hidden_low": [c for c, j in ranked if p[j] < min_score],
                "missing_tools": self.missing_tools,
                "failed_tools": [t for t in T.TOOLS if a["tool_status"].get(f"{t}_status") in ("error", "timeout")]}

    def _explain(self, a, j, cat, g_drop, k_drop, V, M, tab, kinds, paths_, n_files, me, e_me, exclude_repo):
        raw = a["raw"]
        why = []
        for gname, d in sorted(g_drop.items(), key=lambda x: -x[1][j]):
            if d[j] < 0.01:
                break
            if gname in T.TOOLS and not (raw.get(f"{gname}_n") or 0) > 0:
                continue                     # "0 findings" helps the score vs the average repo, but reads as nonsense
            why.append({"text": self._group_text(gname, raw), "drop": round(float(d[j]), 3), "group": gname})
        kd = [(x, d[j]) for x, d in sorted(k_drop.items(), key=lambda x: -x[1][j]) if d[j] > 0.005][:2]
        file_kinds = [{"kind": x, "n_files": kinds.count(x), "drop": round(float(v), 3)} for x, v in kd]
        top_files = []
        if kd:                                                   # within the top kind: leave one file out
            rows = [r for r in range(len(kinds)) if kinds[r] == kd[0][0]]
            if len(rows) > 1:
                keep = [[q for q in range(len(kinds)) if q != r] for r in rows]
                d = self._variants(V, M, tab, keep)[:, j]
                p0 = self._variants(V, M, tab, [list(range(len(kinds)))])[0, j]
                for r, dd in sorted(zip(rows, p0 - d), key=lambda x: -x[1])[:n_files]:
                    if dd > 1e-4:
                        top_files.append({"path": paths_[r], "drop": round(float(dd), 4)})
            else:
                top_files.append({"path": paths_[rows[0]], "drop": round(float(kd[0][1]), 4)})
        tool = TOOL_FOR.get(cat)
        imp = {f["path"] for f in top_files}
        fs = [f for f in a["findings"] if tool and f["tool"].replace("-", "_") == tool]
        fs = sorted(fs, key=lambda f: (f["path"] not in imp, SEV.get(f["severity"], 9)))
        pool = np.flatnonzero((self.ref_Y[:, j] == 1) & (self.ref_owner != me) &
                              (self.ref_repo != (exclude_repo or a["repository"])))
        near = pool[np.argsort(-(self.ref_E[pool] @ e_me))[:3]] if len(pool) else []
        return {"why": why, "file_kinds": file_kinds, "top_files": top_files,
                "findings": [_finding_text(f) for f in fs[:3]], "n_findings_tool": len(fs),
                "similar": [{"repository": str(self.ref_repo[s]), "similarity": round(float(self.ref_E[s] @ e_me), 3)}
                            for s in near]}

    @staticmethod
    def _group_text(g, raw):
        def i(col):
            v = raw.get(col, 0)
            return 0 if v is None or (isinstance(v, float) and np.isnan(v)) else int(v)
        if g == "structure":
            parts = [f"{i('n_files')} files", f"{i('lines_source'):,} source lines"]
            for kd, label in (("workflow", "workflows"), ("container", "Dockerfile(s)"), ("manifest", "package manifest(s)"),
                              ("iac", "IaC files"), ("test", "test files")):
                if i(f"n_{kd}"):
                    parts.append(f"{i(f'n_{kd}')} {label}")
            return "repo structure: " + ", ".join(parts)
        if g == "language":
            return f"main language: {raw.get('top_lang') or 'none'}"
        nm = TOOL_NAME.get(g, g)
        if g == "osv_scanner":
            return f"{nm}: {i('osv_scanner_n')} known vulnerabilities in {i('osv_scanner_pkgs')} dependencies"
        if raw.get(f"{g}_failed"):
            return f"{nm} could not run"
        return f"{nm}: {i(f'{g}_n')} findings ({i(f'{g}_high')} high, {i(f'{g}_medium')} medium)"

    def _actions(self, cat, eco, n=3):
        cands = [x for x in self.actions if cat in x.get("categories", []) and not x.get("archived")]
        best = sorted(cands, key=lambda x: self._R.action_score(x, eco), reverse=True)[:n]
        return [self._R._describe(x, i) for i, x in enumerate(best)]

    def recommend(self, repo, cutoff_commit=None, **kw):
        t0 = time.time()
        a = self.analyse(repo, cutoff_commit)
        out = self.score(a, **kw)
        a["timings"]["total_s"] = round(time.time() - t0, 1)
        out.update({"repository": repo, "snapshot_commit": a["snapshot_commit"],
                    "snapshot_date": a["snapshot_date"], "as_of": a["as_of"], "timings": a["timings"],
                    "n_files": a["raw"]["n_files"], "lines_source": a["raw"]["lines_source"]})
        return out, a
