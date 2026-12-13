"""Fetch a repository's files exactly as they were at one historical commit, and label each file.

Used by 7_code_model/fetch_snapshots.py now, and by the embedding / detector steps later
(they call fetch_snapshot(..., keep_dir=...) to get the files on disk, analyse them, delete them).

How a snapshot is fetched (public repos only, no token, no GitHub API calls):
    git init; git remote add origin https://github.com/OWNER/REPO.git
    git fetch --depth 2 --filter=blob:limit=1m origin <cutoff_commit>
depth 2 brings the cutoff commit AND its parent(s). The snapshot is the FIRST PARENT of the cutoff
commit, i.e. the repo just before the adoption (same convention as fetch_repo_features.py / repos.csv). The two
commits usually differ by one workflow file, so the extra depth costs almost nothing.

We never run `git checkout`: it would try to download the >1 MB blobs the filter left out. Instead
we read the parent's tree with `git ls-tree`, see which blobs are present with
`git rev-list --missing=print`, and read the present ones with `git cat-file --batch`.
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath

GIT_ENV = {
    **os.environ,
    "GIT_TERMINAL_PROMPT": "0",     # private/deleted repo -> fail fast instead of asking for a password
    "GIT_NO_LAZY_FETCH": "1",       # never download a missing (large) blob behind our back
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_ASKPASS": "true",
    "SSH_ASKPASS": "true",
}
# Statuses that will not change if we try again (resume skips them). Everything else is retried.
FINAL_STATUSES = {"ok", "not_found", "disabled", "commit_missing", "no_parent", "empty_tree"}


class SnapshotError(Exception):
    def __init__(self, status, detail=""):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


def _git(args, cwd, timeout, input_=None):
    return subprocess.run(["git", *args], cwd=cwd, env=GIT_ENV, input=input_, capture_output=True,
                          timeout=timeout)


def _classify_fetch_error(stderr):
    s = stderr.lower()
    if "repository not found" in s or "terminal prompts disabled" in s or "could not read username" in s:
        return "not_found"            # deleted, private, or never existed
    if "access to this repository has been disabled" in s or "dmca" in s or "error: 451" in s:
        return "disabled"
    if "not our ref" in s or "couldn't find remote ref" in s or "unadvertised object" in s \
            or "upload-pack: not our ref" in s:
        return "commit_missing"       # history rewritten / force-pushed: the commit is gone
    if "429" in s or "rate limit" in s or "too many requests" in s:
        return "rate_limited"
    return "fetch_error"              # network trouble etc. (retried on the next run)


def fetch_snapshot(repo, cutoff_commit, max_blob="1m", timeout=600, keep_dir=None):
    """Return (info, files).

    info  : dict with snapshot_commit, snapshot_date, redirected_to, fetch_s, extract_s
    files : list of dicts {path, size, lines, kind, lang, binary, large, vendored, test}
    keep_dir: if given, the snapshot's files are written there (it must not exist yet).
    Raises SnapshotError(status, detail) on failure.
    """
    tmp = tempfile.mkdtemp(prefix="snap_")
    try:
        t0 = time.time()
        _git(["init", "-q"], tmp, 30)
        _git(["remote", "add", "origin", f"https://github.com/{repo}.git"], tmp, 30)
        try:
            r = _git(["fetch", "-q", "--no-tags", "--depth", "2", f"--filter=blob:limit={max_blob}",
                      "origin", cutoff_commit], tmp, timeout)
        except subprocess.TimeoutExpired:
            raise SnapshotError("timeout", f"fetch took over {timeout}s")
        err = r.stderr.decode("utf-8", "replace")
        if r.returncode != 0:
            raise SnapshotError(_classify_fetch_error(err), err.strip()[-300:])
        m = re.search(r"redirecting to https://github\.com/([^/\s]+/[^/\s]+?)(?:\.git)?/?\s", err + " ")
        redirected_to = m.group(1) if m else ""          # repo was renamed / transferred

        r = _git(["rev-parse", "--verify", "-q", f"{cutoff_commit}^1"], tmp, 30)
        if r.returncode != 0:
            raise SnapshotError("no_parent", "cutoff commit is the repo's first commit")
        snap = r.stdout.decode().strip()
        snap_date = _git(["log", "-1", "--format=%cI", snap], tmp, 30).stdout.decode().strip()
        fetch_s = time.time() - t0

        t1 = time.time()
        files = _read_tree(tmp, snap, keep_dir)
        if not files:
            raise SnapshotError("empty_tree", "snapshot has no files")
        info = {"snapshot_commit": snap, "snapshot_date": snap_date, "redirected_to": redirected_to,
                "fetch_s": round(fetch_s, 2), "extract_s": round(time.time() - t1, 2)}
        return info, files
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _safe_rel(path):
    """Refuse paths that could escape the output folder (git normally forbids these anyway)."""
    p = PurePosixPath(path)
    if p.is_absolute() or any(part in ("..", ".git", "") for part in p.parts):
        return None
    return p


def _read_tree(gitdir, commit, keep_dir):
    # 1) every entry of the snapshot tree: "<mode> <type> <oid>\t<path>\0"
    out = _git(["ls-tree", "-r", "-z", "--full-tree", commit], gitdir, 300).stdout
    entries = []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, oid = meta.decode().split()
        if typ == "blob":            # "commit" = submodule, skipped
            entries.append((mode, oid, path.decode("utf-8", "replace")))

    # 2) which blobs did the size filter leave out?  lines "?<oid>"
    rl = _git(["rev-list", "--objects", "--missing=print", commit], gitdir, 300).stdout.decode()
    missing = {ln[1:].strip() for ln in rl.splitlines() if ln.startswith("?")}

    root = Path(keep_dir) if keep_dir else None
    if root:
        root.mkdir(parents=True, exist_ok=False)
    paths_of = {}                    # oid -> paths (identical files share one blob)
    for mode, oid, path in entries:
        if mode != "120000" and oid not in missing:
            paths_of.setdefault(oid, []).append(path)

    # 3) stream the present blobs: "<oid> blob <size>\n<bytes>\n", one at a time (low memory)
    stats = {}                       # oid -> (size, lines, binary)
    if paths_of:
        proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=gitdir, env=GIT_ENV,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        oids = list(paths_of)

        def feed():
            try:
                proc.stdin.write(("\n".join(oids) + "\n").encode())
            finally:
                proc.stdin.close()
        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
        for _ in oids:
            header = proc.stdout.readline().split()
            if len(header) < 3 or header[1] != b"blob":      # "<oid> missing"
                continue
            oid, size = header[0].decode(), int(header[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)                              # trailing newline
            binary = b"\0" in data[:8000]
            lines = 0 if binary else data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
            stats[oid] = (size, lines, binary)
            if root:
                for path in paths_of[oid]:
                    rel = _safe_rel(path)
                    if rel is not None:
                        dest = root.joinpath(*rel.parts)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
        writer.join()
        proc.wait(timeout=60)

    files = []
    for mode, oid, path in entries:
        info = classify_path(path)
        if mode == "120000":                         # symlink: listed, never followed or written
            info.update(size=0, lines=0, binary=False, large=False, kind="symlink")
        elif oid not in stats:                       # left out by --filter=blob:limit (too big)
            info.update(size=None, lines=None, binary=None, large=True)
        else:
            size, lines, binary = stats[oid]
            info.update(size=size, lines=lines, binary=binary, large=False)
            if binary and info["kind"] in ("source", "test", "config", "other"):
                info["kind"] = "binary"
        files.append(info)
    return files


# ---------------------------------------------------------------------------- file labels
LANG_BY_EXT = {
    ".py": "Python", ".pyi": "Python", ".ipynb": "Jupyter",
    ".js": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".vue": "Vue", ".svelte": "Svelte",
    ".java": "Java", ".kt": "Kotlin", ".kts": "Kotlin", ".scala": "Scala", ".groovy": "Groovy",
    ".go": "Go", ".rs": "Rust", ".c": "C", ".h": "C", ".cc": "C++", ".cpp": "C++", ".cxx": "C++",
    ".hpp": "C++", ".hh": "C++", ".cs": "C#", ".fs": "F#", ".vb": "Visual Basic",
    ".rb": "Ruby", ".php": "PHP", ".swift": "Swift", ".m": "Objective-C", ".mm": "Objective-C",
    ".dart": "Dart", ".lua": "Lua", ".pl": "Perl", ".pm": "Perl", ".r": "R", ".jl": "Julia",
    ".ex": "Elixir", ".exs": "Elixir", ".erl": "Erlang", ".hs": "Haskell", ".clj": "Clojure",
    ".ml": "OCaml", ".zig": "Zig", ".nim": "Nim", ".sol": "Solidity", ".v": "Verilog",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".ps1": "PowerShell", ".bat": "Batch",
    ".sql": "SQL", ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".scss": "CSS", ".less": "CSS",
    ".tf": "HCL", ".tfvars": "HCL", ".hcl": "HCL", ".bicep": "Bicep", ".nix": "Nix",
}
MANIFESTS = {
    "package.json", "requirements.txt", "pyproject.toml", "setup.py", "setup.cfg", "pipfile",
    "environment.yml", "go.mod", "cargo.toml", "pom.xml", "build.gradle", "build.gradle.kts",
    "settings.gradle", "gemfile", "composer.json", "packages.config", "directory.packages.props",
    "mix.exs", "pubspec.yaml", "package.swift", "podfile", "cartfile", "deno.json", "bower.json",
    "conanfile.txt", "conanfile.py", "vcpkg.json", "rebar.config", "stack.yaml", "cabal.project",
    "project.clj", "deps.edn", "build.sbt", "description", "renv.lock",
}
LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "npm-shrinkwrap.json", "bun.lockb",
    "poetry.lock", "pipfile.lock", "uv.lock", "pdm.lock", "go.sum", "cargo.lock", "gemfile.lock",
    "composer.lock", "packages.lock.json", "mix.lock", "pubspec.lock", "package.resolved",
    "podfile.lock", "gradle.lockfile", "flake.lock", "deno.lock",
}
SECURITY_CONFIG = {
    "dependabot.yml", "dependabot.yaml", "renovate.json", "renovate.json5", ".renovaterc",
    ".renovaterc.json", ".pre-commit-config.yaml", "security.md", "codeowners", ".gitleaks.toml",
    ".snyk", ".semgrep.yml", ".semgrepignore", ".trivyignore", "trivy.yaml", ".bandit",
    ".hadolint.yaml", ".checkov.yml", ".checkov.yaml", "zizmor.yml", "osv-scanner.toml",
    ".gitguardian.yml", "codeql-config.yml", "scorecard.yml",
}
OTHER_CI = {".gitlab-ci.yml", ".travis.yml", "jenkinsfile", "azure-pipelines.yml",
            "bitbucket-pipelines.yml", ".drone.yml", "appveyor.yml", "cloudbuild.yaml",
            "buildspec.yml", "codemagic.yaml", ".woodpecker.yml"}
IAC_NAMES = {"chart.yaml", "values.yaml", "kustomization.yaml", "kustomization.yml", "pulumi.yaml",
             "serverless.yml", "serverless.yaml", "template.yaml", "template.yml", "samconfig.toml",
             "skaffold.yaml", "fly.toml", "app.yaml", "vercel.json", "netlify.toml", "render.yaml",
             "procfile", "wrangler.toml", "cdk.json", "ansible.cfg", "playbook.yml", "vagrantfile"}
BUILD_FILES = {"makefile", "gnumakefile", "cmakelists.txt", "meson.build", "build", "build.bazel",
               "workspace", "module.bazel", "build.xml", "justfile", "taskfile.yml", "rakefile",
               "gulpfile.js", "gruntfile.js", "webpack.config.js", "vite.config.ts", "vite.config.js",
               "tsconfig.json", "babel.config.js", "noxfile.py", "tox.ini", "magefile.go"}
CONFIG_EXT = {".yml", ".yaml", ".json", ".toml", ".ini", ".cfg", ".conf", ".properties", ".xml",
              ".env", ".editorconfig", ".plist", ".gradle"}
DOC_EXT = {".md", ".rst", ".txt", ".adoc", ".org", ".tex"}
VENDOR_DIRS = {"node_modules", "vendor", "third_party", "third-party", "thirdparty", "external",
               "deps", "bower_components", "site-packages", ".venv", "venv", "dist", "build",
               "target", "pods", "carthage", "__pycache__"}
TEST_DIRS = {"test", "tests", "__tests__", "spec", "specs", "testing", "testdata", "fixtures",
             "e2e", "androidtest"}
TEST_FILE = re.compile(r"(^test_.*\.py$|_test\.(py|go|rb|exs?)$|\.(test|spec)\.[jt]sx?$|"
                       r"(Test|Tests|Spec)\.(java|kt|cs|swift|scala)$)", re.I)


def classify_path(path):
    """Label a file from its path only. kind is one of:
    workflow, other_ci, manifest, lockfile, container, iac, security_config, build, readme, docs,
    source, test, config, other  (binary / symlink are set later from content)."""
    p = PurePosixPath(path)
    name, low = p.name, p.name.lower()
    ext = p.suffix.lower()
    parts_low = [x.lower() for x in p.parts[:-1]]
    vendored = any(x in VENDOR_DIRS for x in parts_low) or low.endswith((".min.js", ".min.css"))
    in_test_dir = any(x in TEST_DIRS for x in parts_low)
    lang = LANG_BY_EXT.get(ext, "")

    if len(parts_low) >= 2 and parts_low[0] == ".github" and parts_low[1] == "workflows" \
            and ext in (".yml", ".yaml"):
        kind = "workflow"
    elif low in SECURITY_CONFIG or (parts_low[:1] == [".github"] and low in ("codeowners", "security.md")):
        kind = "security_config"
    elif low in OTHER_CI or (parts_low[:1] == [".circleci"] and low == "config.yml"):
        kind = "other_ci"
    elif low in LOCKFILES:
        kind = "lockfile"
    elif low in MANIFESTS or re.match(r"requirements.*\.(txt|in)$", low) or ext in (".csproj", ".fsproj",
                                                                                   ".vbproj", ".gemspec",
                                                                                   ".nuspec", ".cabal"):
        kind = "manifest"
    elif low.startswith("dockerfile") or low.endswith(".dockerfile") or low == "containerfile" \
            or re.match(r"(docker-)?compose.*\.ya?ml$", low):
        kind = "container"
    elif ext in (".tf", ".tfvars", ".bicep", ".hcl") or low in IAC_NAMES \
            or any(x in ("k8s", "kubernetes", "helm", "charts", "terraform", "ansible", "manifests",
                         "deploy", "deployment", "infra", "cloudformation") for x in parts_low) \
            and ext in (".yml", ".yaml", ".json", ".tf"):
        kind = "iac"
    elif low in BUILD_FILES or ext in (".cmake", ".mk"):
        kind = "build"
    elif low.startswith("readme"):
        kind = "readme"
    elif ext in DOC_EXT or (parts_low[:1] in (["docs"], ["doc"]) and not lang) \
            or low in ("license", "license.md", "changelog", "contributing.md", "authors"):
        kind = "docs"
    elif lang:
        kind = "test" if (in_test_dir or TEST_FILE.search(name)) else "source"
    elif ext in CONFIG_EXT or low.startswith(".") and not ext:
        kind = "config"
    else:
        kind = "other"
    return {"path": path, "kind": kind, "lang": lang, "vendored": vendored,
            "test": kind == "test"}
