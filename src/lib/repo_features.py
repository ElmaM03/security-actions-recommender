"""
Shared code: fetch a repo snapshot through the GitHub GraphQL API and turn it into features.
Used by fetch_repo_features.py (training data) and recommend_metadata.py (new repos).

Model features start with "f_". Columns starting with "x_" are kept for reference
(e.g. tools already installed) but must NOT be used as model inputs.
"""
import json, math, os, re, time
from datetime import datetime, timezone
import requests
import paths

SNAP = """
fragment SNAP on Commit {
  oid committedDate
  tree { entries { name type } }
  gh: file(path: ".github") { object { ... on Tree { entries { name } } } }
  wf: file(path: ".github/workflows") { object { ... on Tree { entries { name object { ... on Blob { text } } } } } }
}
"""
META = """
  nameWithOwner stargazerCount forkCount isFork isArchived createdAt pushedAt
  primaryLanguage { name }
  languages(first: 10, orderBy: {field: SIZE, direction: DESC}) { totalSize edges { size node { name } } }
  repositoryTopics(first: 1) { totalCount }
  releases { totalCount }
  mentionableUsers { totalCount }
"""
TOP_LANGS = ["JavaScript", "TypeScript", "Python", "Java", "Go", "C++", "C", "C#", "PHP",
             "Ruby", "Rust", "Kotlin", "Swift", "Shell", "HCL", "Dockerfile", "Scala"]

def _q(s):
    return json.dumps(s)

def build_query(batch):
    """batch: list of (owner, name, cutoff_sha_or_None)."""
    parts = []
    for i, (owner, name, sha) in enumerate(batch):
        if sha:
            snap = f'snap: object(oid: {_q(sha)}) {{ ... on Commit {{ parents(first: 1) {{ nodes {{ ...SNAP }} }} }} }}'
        else:
            snap = 'head: defaultBranchRef { target { ...SNAP } }'
        parts.append(f'r{i}: repository(owner: {_q(owner)}, name: {_q(name)}) {{ {META} {snap} }}')
    return "query { " + " ".join(parts) + " rateLimit { remaining resetAt } }" + SNAP

def graphql(query, token):
    for attempt in range(6):
        try:
            r = requests.post("https://api.github.com/graphql", json={"query": query},
                              headers={"Authorization": f"bearer {token}"}, timeout=120)
            if r.status_code == 200:
                return r.json()
            msg = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            msg = str(e)
        wait = 30 * (attempt + 1)
        print(f"  {msg}; retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError("GraphQL kept failing")

# ---------------- feature extraction ----------------
ECO_FILES = {
    "f_eco_javascript": {"package.json"},
    "f_eco_python": {"requirements.txt", "pyproject.toml", "setup.py", "setup.cfg", "Pipfile"},
    "f_eco_java": {"pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle"},
    "f_eco_go": {"go.mod"},
    "f_eco_ruby": {"Gemfile"},
    "f_eco_php": {"composer.json"},
    "f_eco_rust": {"Cargo.toml"},
}
LOCKFILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Pipfile.lock",
             "go.sum", "Gemfile.lock", "composer.lock", "Cargo.lock", "gradle.lockfile"}
TRIGGERS = ["pull_request_target", "pull_request", "push", "schedule", "release",
            "workflow_run", "issue_comment", "workflow_dispatch"]
PUBLISH_RE = re.compile(r"npm publish|twine upload|pypa/gh-action-pypi-publish|docker/build-push-action|"
                        r"goreleaser|softprops/action-gh-release|cargo publish|gradle\S* publish|mvn deploy|"
                        r"gem push|actions/create-release", re.I)
CLOUD_RE = re.compile(r"aws-actions/|google-github-actions/|azure/login|azure/webapps-deploy", re.I)
USES_RE = re.compile(r"""^[ \t]*-?[ \t]*uses[ \t]*:[ \t]*['"]?([^\s'"#]+)""", re.M)

def _days(iso, ref):
    if not iso:
        return None
    return (ref - datetime.fromisoformat(iso.replace("Z", "+00:00"))).days

def extract(d, catalog=None):
    """d: one repository object from the GraphQL response. Returns a flat feature dict."""
    snap = None
    if d.get("snap"):
        nodes = (d["snap"].get("parents") or {}).get("nodes") or []
        snap = nodes[0] if nodes else None
    elif d.get("head"):
        snap = d["head"].get("target")
    if not snap:
        return {"error": "snapshot not found"}

    ref = datetime.fromisoformat(snap["committedDate"].replace("Z", "+00:00"))
    names = [e["name"] for e in (snap.get("tree") or {}).get("entries") or []]
    names_l = {n.lower() for n in names}
    gh = {e["name"] for e in ((snap.get("gh") or {}).get("object") or {}).get("entries") or []}
    wfs = [e for e in ((snap.get("wf") or {}).get("object") or {}).get("entries") or []
           if e["name"].endswith((".yml", ".yaml"))]
    texts = [((e.get("object") or {}).get("text") or "") for e in wfs]
    alltext = "\n".join(texts)

    f = {"snapshot_commit": snap["oid"], "snapshot_date": snap["committedDate"]}
    # --- what the repo is ---
    for k, files in ECO_FILES.items():
        f[k] = int(bool(files & set(names)))
    f["f_eco_dotnet"] = int(any(n.endswith((".sln", ".csproj")) for n in names))
    f["f_has_lockfile"] = int(bool(LOCKFILES & set(names)))
    f["f_has_dockerfile"] = int(any(n.lower().startswith(("dockerfile", "docker-compose", "compose.y")) for n in names))
    f["f_has_terraform"] = int(any(n.endswith(".tf") for n in names) or "terraform" in names_l)
    f["f_has_k8s_helm"] = int(bool({"charts", "helm", "k8s", "kubernetes", "chart.yaml", "kustomization.yaml"} & names_l))
    f["f_has_tests_dir"] = int(bool({"test", "tests", "spec", "__tests__", "testing"} & names_l))
    f["f_has_docs_dir"] = int(bool({"docs", "doc", "documentation"} & names_l))
    f["f_has_license"] = int(any(n.lower().startswith(("license", "copying")) for n in names))
    f["f_has_security_md"] = int("security.md" in names_l or "SECURITY.md" in gh)
    f["f_has_codeowners"] = int("CODEOWNERS" in gh or "codeowners" in names_l)
    f["f_n_root_entries"] = len(names)
    # --- how it's exposed / automated ---
    f["f_n_workflows"] = len(wfs)
    for t in TRIGGERS:
        f[f"f_trig_{t}"] = int(bool(re.search(rf"(?<![\w-]){t}(?![\w-])", alltext)))
    f["f_secrets_refs"] = alltext.count("secrets.")
    f["f_has_permissions_block"] = int("permissions:" in alltext)
    f["f_publishes"] = int(bool(PUBLISH_RE.search(alltext)))
    f["f_deploys_cloud"] = int(bool(CLOUD_RE.search(alltext)))
    f["f_self_hosted"] = int("self-hosted" in alltext)
    refs = [r for r in USES_RE.findall(alltext) if not r.startswith(("./", "docker://"))]
    f["f_n_action_refs"] = len(refs)
    pinned = sum(1 for r in refs if re.search(r"@[0-9a-f]{40}$", r))
    f["f_pinned_ratio"] = round(pinned / len(refs), 3) if refs else 0.0
    # --- activity / popularity (NOTE: current values, not at snapshot time) ---
    now = datetime.now(timezone.utc)
    f["f_log_stars"] = round(math.log1p(d.get("stargazerCount") or 0), 3)
    f["f_log_forks"] = round(math.log1p(d.get("forkCount") or 0), 3)
    f["f_log_contributors"] = round(math.log1p((d.get("mentionableUsers") or {}).get("totalCount") or 0), 3)
    f["f_n_releases"] = (d.get("releases") or {}).get("totalCount") or 0
    f["f_has_topics"] = int(((d.get("repositoryTopics") or {}).get("totalCount") or 0) > 0)
    f["f_age_days_at_snapshot"] = _days(d.get("createdAt"), ref)
    f["f_is_fork"] = int(bool(d.get("isFork")))
    # --- languages (current) ---
    langs = d.get("languages") or {}
    total = langs.get("totalSize") or 0
    shares = {e["node"]["name"]: e["size"] / total for e in langs.get("edges", [])} if total else {}
    for lang in TOP_LANGS:
        f[f"f_lang_{re.sub(r'[^a-z0-9]', '_', lang.lower())}"] = round(shares.get(lang, 0.0), 3)
    # --- existing tooling: reference only, NOT model inputs ---
    f["x_has_dependabot"] = int("dependabot.yml" in gh or "dependabot.yaml" in gh)
    f["x_has_renovate"] = int(bool({"renovate.json", ".renovaterc", ".renovaterc.json"} & names_l) or "renovate.json" in gh)
    f["x_has_snyk"] = int(".snyk" in names_l)
    if catalog:
        found = set()
        for r in refs:
            parts = r.split("@")[0].split("/")
            if len(parts) >= 2 and f"{parts[0]}/{parts[1]}".lower() in catalog:
                found.add(catalog[f"{parts[0]}/{parts[1]}".lower()])
        f["x_existing_security_actions"] = ";".join(sorted(found))
    return f

def fetch(batch, token, catalog=None):
    """batch: list of (owner, name, cutoff_sha_or_None). Returns list of feature dicts (same order)."""
    res = graphql(build_query(batch), token)
    data = res.get("data") or {}
    out = []
    for i, (owner, name, sha) in enumerate(batch):
        d = data.get(f"r{i}")
        row = {"repository": f"{owner}/{name}"}
        row.update(extract(d, catalog) if d else {"error": "repo not found"})
        out.append(row)
    return out, (data.get("rateLimit") or {})

def load_catalog(path=paths.LISTING_DETAILS, extra=paths.EXTRA_ACTIONS):
    cat = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r.get("owner") and r.get("repo"):
                    cat.setdefault(f"{r['owner']}/{r['repo']}".lower(), r["slug"])
    if os.path.exists(extra):
        for repo, info in json.load(open(extra)).items():
            cat.setdefault(repo.lower(), info["slug"])
    return cat
