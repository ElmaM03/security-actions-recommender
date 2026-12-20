#!/usr/bin/env python3
"""
make_label_sheet.py - build the gold-set labeling workbook (Stage 2 / RQ1).

Picks a stratified sample of actions and writes label_sheet.xlsx with:
  Guide   category definitions and labeling rules
  Elma    one row per action, one column per category (blind: no keyword labels shown)
  Abdul   identical copy, labelled independently
Rows marked round=pilot (first 50) are labelled first; compute agreement on them,
discuss disagreements, then label the remaining rows (round=main).

Run:   python make_label_sheet.py                 (300 actions, 50 pilot)
       python make_label_sheet.py --n 300 --pilot 50 --labellers Elma,Abdul
Input: actions_dataset.csv, repo_metadata.jsonl (READMEs; optional but recommended)
Output: label_sheet.xlsx, label_sample.csv (the sample + hidden keyword labels)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

LABELS = [
    ("sast", "Static analysis of source code for vulnerabilities or insecure patterns (CodeQL, Semgrep, linters with security rules)."),
    ("dependency_scanning", "Finds known vulnerabilities (CVEs/advisories) in third-party dependencies or lockfiles (SCA: OSV, Snyk, pip-audit, dependency-review)."),
    ("dependency_updates", "Keeps dependencies up to date or automates update PRs (Renovate, Dependabot helpers, auto-merge of updates)."),
    ("secret_scanning", "Detects leaked credentials, keys or tokens in code or history (Gitleaks, TruffleHog)."),
    ("container_scanning", "Scans container images or Dockerfiles for vulnerabilities/misconfigurations (Trivy image, Grype, Hadolint)."),
    ("iac_scanning", "Checks infrastructure-as-code (Terraform, CloudFormation, Kubernetes, Helm) for misconfigurations (Checkov, tfsec, KICS)."),
    ("cloud_posture", "Audits a live cloud account/configuration (Prowler, ScoutSuite, CSPM)."),
    ("dast", "Tests a RUNNING application or API from outside (ZAP, Nuclei against a URL, API fuzzing)."),
    ("sbom_license", "Generates or checks a software bill of materials, or audits dependency licenses (Syft, CycloneDX, license checkers)."),
    ("provenance_signing", "Signs artifacts/commits or produces build provenance/attestations (cosign, SLSA, attest-build-provenance)."),
    ("workflow_hardening", "Secures the CI/CD pipeline itself: workflow linting, pinning actions, runner egress control, repo-settings posture (zizmor, harden-runner, Scorecard, actionlint-security)."),
    ("malware", "Detects malicious code/packages, viruses or supply-chain malware (antivirus, malicious package detection)."),
    ("credential_auth", "Obtains or manages credentials/secrets for the workflow (OIDC login, vault fetch, app tokens) - plumbing, not a scanner."),
    ("ai_agent", "Security for AI/LLM agents, MCP servers, prompts or model files (prompt-injection scanners, MCP auditors), or AI-driven security review."),
    ("not_security", "None of the above: not a security tool (e.g. notifications, generic CI helpers, deploy steps)."),
]
RULES = [
    "Tick EVERY category that describes what the action DOES (multi-label). Put 1 in the column; leave others empty.",
    "Judge the main function from the README/description, not words that merely appear (e.g. 'uses secrets.GITHUB_TOKEN' is NOT secret scanning).",
    "Multi-purpose tools (e.g. MegaLinter, Trivy with fs+image+IaC modes) get all categories they genuinely cover.",
    "AI-powered code review that looks for vulnerabilities = sast (+ ai_agent only if it targets AI/agent artifacts or is itself an AI agent workflow).",
    "Uploading/converting results (SARIF uploaders, report formatters) gets the category of the scan it serves.",
    "If nothing applies, tick not_security. Do not leave a row without any 1.",
    "Label independently - do not look at the other person's sheet until agreement is computed.",
    "Use 'notes' for doubts; these are discussed during adjudication.",
]


def clean_readme(t, n=1500):
    if not isinstance(t, str):
        return ""
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                  # images / badges
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)               # links -> text
    t = re.sub(r"<[^>]+>", " ", t)                               # html
    t = re.sub(r"```.*?```", " [code] ", t, flags=re.S)
    t = re.sub(r"[#>*_`|]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:n]


def load_readmes():
    p = Path(paths.REPO_METADATA)
    if not p.exists():
        print("note: repo_metadata.jsonl not found - sheet will show descriptions only")
        return {}
    out = {}
    for line in p.open():
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        key = next((j[k] for k in ("repo", "repository", "name_with_owner", "nameWithOwner", "full_name")
                    if isinstance(j.get(k), str)), None)
        txt = next((v for k, v in j.items() if "readme" in k.lower() and isinstance(v, str)), None)
        if txt is None:                                          # nested GraphQL shape
            for v in j.values():
                if isinstance(v, dict):
                    txt = next((vv for kk, vv in v.items() if "readme" in kk.lower() and isinstance(vv, str)), None)
                    if txt:
                        break
        if key and txt:
            out[key.lower()] = txt
    print(f"READMEs found for {len(out):,} repos")
    return out


def stratified_sample(d, n, seed):
    rng = np.random.default_rng(seed)
    d = d.copy()
    d["kw"] = d["categories"].fillna("").str.split(";")
    d["stars_bin"] = pd.qcut(d["stars"].rank(method="first"), 3, labels=["low", "mid", "high"])
    cats = [c for c, _ in LABELS if c != "not_security"]
    per = max(1, int(round((n - n // 6) / len(cats))))
    chosen = []
    for c in cats:                                               # each keyword category, by popularity
        pool = d[d["kw"].map(lambda xs: c in xs) & ~d["slug"].isin(chosen)]
        for b in ("high", "mid", "low"):
            sub = pool[pool["stars_bin"] == b]
            k = min(len(sub), per // 3 + (1 if b == "high" and per % 3 else 0))
            chosen += sub.sample(k, random_state=int(rng.integers(1e9)))["slug"].tolist()
    # where keywords fail: 'other' / 'general_security'
    rest = d[d["kw"].map(lambda xs: bool({"other", "general_security"} & set(xs))) & ~d["slug"].isin(chosen)]
    chosen += rest.sample(min(len(rest), max(0, n - len(chosen))), random_state=seed)["slug"].tolist()
    if len(chosen) < n:                                          # top up at random
        more = d[~d["slug"].isin(chosen)].sample(n - len(chosen), random_state=seed)
        chosen += more["slug"].tolist()
    s = d[d["slug"].isin(chosen[:n])].sample(frac=1, random_state=seed).reset_index(drop=True)
    return s


def write_sheet(ws, s, readmes, pilot):
    head = ["id", "round", "slug", "title", "repo", "description", "readme_excerpt", "inputs"] + \
           [c for c, _ in LABELS] + ["notes"]
    ws.append(head)
    for i, r in s.iterrows():
        ws.append([i + 1, "pilot" if i < pilot else "main", r["slug"], r.get("title", ""),
                   r["repo"], r.get("action_description", ""),
                   clean_readme(readmes.get(str(r["repo"]).lower(), "")) or "(no README found)",
                   str(r.get("input_names", "") or "")] + [None] * len(LABELS) + [None])
        ws.cell(row=i + 2, column=5).hyperlink = f"https://github.com/{r['repo']}"
    bold, fill = Font(bold=True), PatternFill("solid", fgColor="DDEBF7")
    pilot_fill = PatternFill("solid", fgColor="FFF2CC")
    for c in ws[1]:
        c.font, c.fill = bold, fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
    widths = {"A": 5, "B": 7, "C": 22, "D": 22, "E": 22, "F": 40, "G": 80, "H": 18}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    first_lab = 9
    for j in range(len(LABELS)):
        ws.column_dimensions[get_column_letter(first_lab + j)].width = 6
    ws.column_dimensions[get_column_letter(first_lab + len(LABELS))].width = 30
    for row in ws.iter_rows(min_row=2):
        for c in row[:8]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
        if row[1].value == "pilot":
            row[1].fill = pilot_fill
        ws.row_dimensions[row[0].row].height = 120
    for c in ws[1][first_lab - 1:first_lab - 1 + len(LABELS)]:
        c.alignment = Alignment(text_rotation=90, vertical="bottom", horizontal="center")
    ws.row_dimensions[1].height = 130
    dv = DataValidation(type="list", formula1='"1"', allow_blank=True,
                        error="Enter 1 or leave empty", showErrorMessage=True)
    ws.add_data_validation(dv)
    dv.add(f"{get_column_letter(first_lab)}2:{get_column_letter(first_lab + len(LABELS) - 1)}{len(s) + 1}")
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = ws.dimensions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--pilot", type=int, default=50)
    ap.add_argument("--labellers", default="Elma,Abdul")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    d = pd.read_csv(paths.ACTIONS_DATASET_CSV)
    d = d[d["repo"].notna()].drop_duplicates("slug")
    s = stratified_sample(d, a.n, a.seed)
    readmes = load_readmes()

    wb = Workbook()
    g = wb.active
    g.title = "Guide"
    g.append(["Gold-set labeling guide - GitHub security action categories"])
    g["A1"].font = Font(bold=True, size=14)
    g.append([])
    g.append(["Rules"]); g["A3"].font = Font(bold=True)
    for i, rule in enumerate(RULES, 1):
        g.append([f"{i}. {rule}"])
    g.append([])
    g.append(["Category", "Definition"])
    for c in g[g.max_row]:
        c.font = Font(bold=True)
    for c, desc in LABELS:
        g.append([c, desc])
    g.column_dimensions["A"].width = 24
    g.column_dimensions["B"].width = 120
    for row in g.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for name in [x.strip() for x in a.labellers.split(",") if x.strip()]:
        write_sheet(wb.create_sheet(name), s, readmes, a.pilot)
    wb.save(paths.LABEL_SHEET)

    keep = ["slug", "title", "repo", "categories", "stars", "verified_creator"]
    s[keep].assign(round=["pilot" if i < a.pilot else "main" for i in range(len(s))]) \
        .rename(columns={"categories": "keyword_categories"}).to_csv(paths.LABEL_SAMPLE, index=False)
    kw = s["kw"].explode().value_counts()
    print(f"\nSample: {len(s)} actions ({a.pilot} pilot). Keyword categories in sample:")
    print(kw.to_string())
    print("\nWrote label_sheet.xlsx (Guide + one sheet per labeller) and label_sample.csv")


if __name__ == "__main__":
    main()
