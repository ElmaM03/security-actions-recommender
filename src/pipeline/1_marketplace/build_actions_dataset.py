"""
build_actions_dataset.py: merge scrape_listing_details.py + fetch_repo_metadata.py and turn the raw text into dataset features.

Input:  marketplace_security.json, listing_details.jsonl, repo_metadata.jsonl
Output: actions_dataset.jsonl  (everything, incl. README, for later LLM use)
        actions_dataset.csv    (flat features, for R / pandas / ML)

Run:    python -m pip install pyyaml
        python build_actions_dataset.py

Categories come from keyword rules (v2): precise phrases matched mostly in the name/description.
'other' = not a security scanner (e.g. SSL certs, VPN setup); 'general_security' = security-related but unclear which kind.
Hand-check a sample (~100-150 actions) and report the accuracy, or relabel with an LLM.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import csv, json, re
from datetime import datetime, timezone
import yaml

# ---------- category rules (v2) ----------
# Strong, specific phrases only. Generic words ("secrets", "aws", "docker", "token") are left out on purpose:
# they appear in almost every README (e.g. ${{ secrets.GITHUB_TOKEN }}) and caused most false labels in v1.
CATEGORIES = {
    "secret_scanning":     [r"sensitive (?:information|data)", r"\bpii\b", r"\bdlp\b", r"secrets? (?:scan|detect)\w*", r"for secrets", r"credsweeper", r"credentials? (?:scan|check|detect)\w*", r"secret scann\w*", r"scan\w* (?:for )?secrets", r"leak\w*", r"hard-?coded (?:secret|credential|password|key)s?",
                            r"detect[- ]secrets", r"gitleaks", r"trufflehog", r"ggshield", r"exposed (?:secret|credential|key)s?",
                            r"(?:find|detect)\w* (?:\w+ )?(?:secrets|credentials)"],
    "sast":                [r"coverity", r"checkmarx", r"codeguru", r"fuzz\w*", r"shellcheck", r"veracode", r"fortify", r"qodana", r"security analy[sz]\w*", r"security analyzers?", r"high-risk code", r"lint\w* (?:for )?security", r"\bsast\b", r"static (?:code |application security |security )?analy\w+", r"codeql", r"semgrep", r"bandit",
                            r"code scanning", r"security (?:issues|flaws|bugs) in (?:your )?(?:\w+ )?code", r"gosec", r"brakeman",
                            r"psalm", r"flawfinder", r"mobsf\w*", r"sonar\w*", r"security linter", r"\bscan\w* (?:your )?(?:\w+ )?code\b",
                            r"code (?:security )?review", r"insecure code", r"vulnerabilit\w+ in (?:your )?(?:\w+ )?(?:code|codebase|source)"],
    "dependency_scanning": [r"dependency (?:submission|graph|tree)", r"endor labs", r"cargo audit", r"security advisor\w+", r"bundler-audit", r"composer audit", r"vulnerab\w+ patches", r"\bsca\b", r"software composition", r"dependenc\w+ (?:scan\w*|audit\w*|check\w*|review|vulnerab\w*)",
                            r"vulnerable (?:dependenc\w+|packages?|librar\w+|versions?)", r"known vulnerabilit\w+", r"\bcves?\b", r"\bosv\b",
                            r"npm audit", r"pip-audit", r"govulncheck", r"snyk", r"retire\.?js", r"audit (?:your )?(?:npm|pip|composer|cargo|dependenc)\w*",
                            r"supply[- ]chain (?:attack|risk|security)", r"malicious packages?", r"typosquat\w*"],
    "dependency_updates":  [r"renovate", r"dependabot", r"updat\w+ (?:your )?dependenc\w+", r"dependency updates?", r"lock ?file updat\w+"],
    "container_scanning":  [r"in your container image", r"certificate authorities", r"container (?:image )?(?:scan\w*|security|vulnerab\w*)", r"(?:docker|container|oci) images? (?:for )?(?:scan|vulnerab|security)\w*",
                            r"scan\w* (?:docker |container |oci )?images?", r"\btrivy\b", r"\bgrype\b", r"dockle", r"hadolint", r"docker scout"],
    "iac_scanning":        [r"terraform", r"cloudformation", r"kubernetes (?:manifest|security|misconfig)\w*", r"\bhelm\b", r"\biac\b",
                            r"infrastructure[- ]as[- ]code", r"checkov", r"tfsec", r"kics", r"cfn[_-]nag", r"kube-?(?:score|linter|sec|bench)"],
    "workflow_hardening":  [r"actions? polic(?:y|ies)", r"allowed actions", r"pin\w* (?:github )?actions", r"pinact", r"workflow security", r"harden\w*", r"zizmor", r"actionlint", r"runner security", r"ci/?cd security",
                            r"pin\w* actions?", r"github actions? (?:security|workflows? (?:scan|audit|lint))", r"poutine", r"\bscorecard\b",
                            r"repository (?:settings|configuration|security posture)", r"branch protection", r"legitify"],
    "dast":                [r"api security test\w*", r"dastardly", r"attack surface", r"shadow apis?", r"against a target site", r"unauthori[sz]ed access", r"\bdast\b", r"\bzap\b", r"dynamic application security", r"penetration test\w*", r"\bpentest\w*", r"nuclei",
                            r"web (?:app(?:lication)? )?(?:vulnerability )?scan\w*", r"scan\w* (?:a |the )?(?:url|website|web app)", r"website vulnerab\w*", r"burp"],
    "provenance_signing":  [r"provenance", r"attest\w*", r"sigstore", r"cosign", r"\bslsa\b", r"sign\w* (?:artifacts?|releases?|images?|containers?|commits?)",
                            r"verif\w+ (?:release|artifact|signature)s?", r"in-?toto"],
    "sbom_license":        [r"\bfossa\b", r"\bsbom\b", r"\bspdx\b", r"cyclonedx", r"licen[cs]e (?:compliance|scan\w*|check\w*|audit\w*)", r"bill of materials"],
    "cloud_posture":       [r"cloud security posture", r"\bcspm\b", r"prowler", r"cloud (?:account|security) (?:scan|audit|assessment)\w*",
                            r"(?:aws|azure|gcp) (?:security|account) (?:scan|audit|assessment|best practices)\w*", r"scoutsuite"],
    "credential_auth":     [r"access tokens?", r"temporary (?:access )?tokens?", r"assume \w* ?roles?", r"gpg key", r"multi-factor", r"\bmfa\b", r"secrets? (?:sync|from|to)\b", r"\boidc\b", r"workload identity", r"authenticate to", r"short-lived (?:token|credential)s?", r"app (?:installation )?(?:access )?token",
                            r"(?:vault|1password|secrets? manager)\b", r"install \w+ cli", r"fetch\w* secrets", r"configure (?:aws )?credentials"],
    "malware":             [r"anti-? ?virus", r"malware", r"antivirus", r"clamav", r"virustotal", r"backdoor", r"web ?shells?", r"yara"],
    "ai_agent":            [r"\bmcp\b", r"claude code", r"ai agents?", r"agent (?:skills?|config\w*|security)", r"prompt injection", r"skill\.md",
                            r"agentic", r"llm (?:security|guard\w*|safety)", r"cursor rules"],
}
COMPILED = {c: re.compile("|".join(f"(?:{p})" for p in ps), re.I) for c, ps in CATEGORIES.items()}

GENERIC = re.compile(r"security (?:scan|audit|check|vulnerab|issue|gate|analy)\w*|vulnerabilit\w+|\bsecure\b|\bsecurity\b", re.I)

def categorize(short_text, readme=""):
    """short_text = action name + description + repo description + topics (precise, weight 3).
    readme = README text (noisy, weight 1, capped at 3 hits per category)."""
    scores = {}
    for c, rx in COMPILED.items():
        s = 3 * len(rx.findall(short_text)) + min(len(rx.findall(readme)), 3)
        if s:
            scores[c] = s
    if not scores:
        if GENERIC.search(short_text) or GENERIC.search(readme[:3000]):
            return ["general_security"], scores
        return ["other"], scores
    top = max(scores.values())
    # keep the best category, plus any other that is at least as strong as one name/description hit
    labels = [c for c, s in sorted(scores.items(), key=lambda t: -t[1]) if s == top or s >= max(3, 0.6 * top)]
    return labels, scores

ECOSYSTEMS = {
    "javascript": ["javascript", "typescript", "npm", "yarn", "pnpm", "node.js", "nodejs"],
    "python":     ["python", "pip", "pypi", "poetry"],
    "java":       ["java", "maven", "gradle", "kotlin"],
    "go":         ["golang", "go modules", "go.mod"],
    "ruby":       ["ruby", "rubygems", "bundler", "rails"],
    "php":        ["php", "composer", "wordpress", "laravel"],
    "dotnet":     [".net", "nuget", "c#", "csharp"],
    "rust":       ["rust", "cargo", "crates.io"],
    "docker":     ["docker", "dockerfile", "container"],
    "terraform":  ["terraform", "hcl"],
}
PAID_HINTS = ["api key", "api_key", "sign up", "free trial", "subscription", "license key", "pricing", "paid plan"]
SECRET_INPUT = re.compile(r"(token|key|secret|password|api)", re.I)

def kw_hits(text, words):
    return sum(len(re.findall(r"(?<![\w-])" + re.escape(w) + r"(?![\w-])", text)) for w in words)

def first_usage_example(readme):
    for block in re.findall(r"```(?:ya?ml)?\n(.*?)```", readme, re.S):
        if "uses:" in block:
            return block.strip()[:2000]
    return None

def days_since(iso):
    if not iso:
        return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(iso.replace("Z", "+00:00"))).days

def load_jsonl(path):
    return {r["slug"]: r for r in (json.loads(l) for l in open(path) if l.strip())}

listing = {r["slug"]: r for r in json.load(open(paths.MARKETPLACE_SECURITY))}
details = load_jsonl(paths.LISTING_DETAILS)
meta = load_jsonl(paths.REPO_METADATA)

import os
OVERRIDES = {}
if os.path.exists(paths.CATEGORY_OVERRIDES):
    OVERRIDES = {k: v for k, v in json.load(open(paths.CATEGORY_OVERRIDES)).items() if not k.startswith("_")}
    print(f"Applying {len(OVERRIDES)} manual category overrides from category_overrides.json")

full_rows, flat_rows = [], []
for slug, base in listing.items():
    d, m = details.get(slug, {}), meta.get(slug, {})
    if not m or m.get("error"):
        continue
    try:
        ay = yaml.safe_load(m.get("action_yml") or "") or {}
    except yaml.YAMLError:
        ay = {}
    if not isinstance(ay, dict):
        ay = {}
    inputs = ay.get("inputs") or {}
    outputs = ay.get("outputs") or {}
    runs = ay.get("runs") or {}
    readme = m.get("readme") or ""
    name_desc = f"{base['title']} {ay.get('name', '')} {ay.get('description', '')} {m.get('repo_description') or ''} {' '.join(m.get('topics', []))}".lower()
    readme_l = readme.lower()

    labels, scores = categorize(name_desc, readme_l)
    if slug in OVERRIDES:
        labels = OVERRIDES[slug]
    def github_ish(name, spec):
        n = name.lower().replace("-", "_")
        d = str((spec or {}).get("default", "")).lower() if isinstance(spec, dict) else ""
        return ("github" in n or n in ("token", "repo_token", "gh_token")
                or "github.token" in d or "secrets.github_token" in d)
    secret_like = [k for k, v in inputs.items() if SECRET_INPUT.search(k) and not github_ish(k, v)]
    # required -> the action can't run without an outside account; optional -> e.g. a paid tier
    secret_inputs = [k for k in secret_like
                     if isinstance(inputs[k], dict) and inputs[k].get("required") in (True, "true")]
    optional_secret_inputs = [k for k in secret_like if k not in secret_inputs]
    required_inputs = [k for k, v in inputs.items() if isinstance(v, dict) and v.get("required") in (True, "true")]

    row = {
        "slug": slug,
        "title": base["title"],
        "repo": m["repo"],
        "action_name": ay.get("name"),
        "action_description": ay.get("description"),
        "marketplace_tags": d.get("tags", []),
        "verified_creator": d.get("verified_creator"),
        "owner_type": m.get("owner_type"),
        # --- functionality ---
        "categories": labels,
        "category_scores": scores,
        "runs_using": runs.get("using"),                      # docker / node20 / composite
        "n_inputs": len(inputs),
        "input_names": list(inputs.keys()),
        "required_inputs": required_inputs,
        "needs_external_secret": bool(secret_inputs),          # e.g. vendor API key
        "secret_inputs": secret_inputs,
        "optional_secret_inputs": optional_secret_inputs,
        "n_outputs": len(outputs),
        "output_names": list(outputs.keys()),
        "outputs_sarif": "sarif" in readme_l or any("sarif" in o.lower() for o in outputs),
        "ecosystems": [e for e, w in ECOSYSTEMS.items() if kw_hits(name_desc + " " + readme_l, w)],
        "paid_hints": kw_hits(readme_l, PAID_HINTS) > 0,
        "example_triggers": sorted({t for t in ("pull_request_target", "pull_request", "push", "schedule", "workflow_dispatch")
                                     if re.search(rf"\b{t}\b", readme_l)}),
        "usage_example": first_usage_example(readme),
        # --- trust / quality ---
        "stars": m.get("stars"),
        "forks": m.get("forks"),
        "archived": m.get("archived"),
        "license": m.get("license"),
        "release_count": m.get("release_count"),
        "latest_release": m.get("latest_release"),
        "days_since_release": days_since(m.get("latest_release_at")),
        "days_since_push": days_since(m.get("pushed_at")),
        "repo_age_days": days_since(m.get("created_at")),
        "open_issues": m.get("open_issues"),
        "closed_issues": m.get("closed_issues"),
        "has_security_md": m.get("has_security_md"),
        "has_dependabot": m.get("has_dependabot"),
        "has_action_yml": bool(m.get("action_yml")),
    }
    full_rows.append({**row, "readme": readme, "action_yml": m.get("action_yml")})
    flat_rows.append({k: (";".join(map(str, v)) if isinstance(v, list)
                          else json.dumps(v) if isinstance(v, dict) else v)
                      for k, v in row.items() if k != "usage_example"})

with open(paths.ACTIONS_DATASET_JSONL, "w") as f:
    for r in full_rows:
        f.write(json.dumps(r) + "\n")
if flat_rows:
    with open(paths.ACTIONS_DATASET_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
        w.writeheader()
        w.writerows(flat_rows)

from collections import Counter
cats = Counter(c for r in full_rows for c in r["categories"])
print(f"{len(full_rows)} actions written to actions_dataset.jsonl / .csv")
print("Category counts (first pass):", dict(cats.most_common()))