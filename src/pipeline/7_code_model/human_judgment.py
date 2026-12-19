"""
human_judgment.py (RQ4): do people judge the code model's recommendations useful, compared with recommending
what is most popular?

  make     build one blind rating sheet per rater + a hidden key
  analyse  read the filled sheets: agreement (kappa), precision@3 of each system, paired difference

Design
  repos     --n test snapshots (default 100) from train_transformer.py's out-of-fold predictions, so the model never
            saw them. Half adopters, half non-adopters, one repo per owner, seed 42.
            Ours and popularity pick the same top 3 for about 2 in 3 repos (popularity is always SAST,
            dependency scanning, provenance), and those repos cannot show a difference. So 60% of the
            sample (--differ-share) comes from repos where they disagree, and every result is weighted
            back to the real share.
  items     per repo: the transformer's top 3 categories + popularity's top 3 + 1 random other category
            (a control: tells us how often raters say "useful" to anything). Usually 4-6 items per repo,
            shuffled, with no sign of which system suggested what.
  raters    judge each (repo, category) on the code AS IT WAS at the snapshot (link to that commit):
              2 = clearly useful   1 = possibly useful   0 = not useful / not applicable
            They do not look at what the repo did later. Only neutral repo facts are shown (language,
            size, has Dockerfile / workflows / IaC / manifests), never model scores or explanations.
  scores    an item counts as useful if the raters' mean rating >= 1.5 (strict) or >= 1 (lenient).
            precision@3 per repo = useful items among the system's top 3 / 3; weighted mean over repos
            with a stratified bootstrap 95% CI, for each system and for ours - popularity.
            Head to head (repos where they disagree): mean rating of the categories only ours suggested
            vs only popularity suggested; wins / ties / losses and a Wilcoxon test.
            Agreement: Cohen's kappa, linear-weighted on 0/1/2 and unweighted on useful yes/no.
            Also: how often categories the repo really adopted later are judged useful (checks the
            historical labels), and how often recommended-but-never-adopted ones are.

Files (labels/rq4/):
  sheet_<rater>.xlsx   one per rater: the items, a dropdown for the rating, a notes column, a Guide tab
  key.csv              which system suggested each item, ranks, scores, adopted later. Do NOT open
                       until both raters are finished.
  results/  (made by analyse) agreement.csv, precision.csv, items_scored.csv

Run:
  python src/pipeline/7_code_model/human_judgment.py make --raters elma,abdul
  python src/pipeline/7_code_model/human_judgment.py analyse
  (pilot: rate the first 10 repos, run analyse, talk through disagreements, then continue)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

HEADS = ["sast", "dependency_scanning", "provenance_signing", "workflow_hardening",
         "dependency_updates", "container_scanning", "secret_scanning", "sbom_license"]
OUT = Path(paths.ROOT) / "labels" / "rq4"
SEED = 42

DEFS = {
    "sast": ("Code scanning (SAST)",
             "Static analysis of the project's own source code for security bugs (injection, unsafe "
             "deserialisation, path traversal, weak crypto, ...). Tools: CodeQL, Semgrep."),
    "dependency_scanning": ("Dependency vulnerability scanning",
                            "Checks the third-party packages the project depends on against known "
                            "vulnerabilities. Tools: Dependabot alerts, osv-scanner, pip-audit, npm audit, Snyk."),
    "provenance_signing": ("Build provenance / signing",
                           "Signs or attests what the project publishes (packages, release binaries, container "
                           "images) so users can verify where it came from. Tools: Sigstore/cosign, SLSA, "
                           "attest-build-provenance."),
    "workflow_hardening": ("Workflow hardening",
                           "Makes the project's GitHub Actions workflows themselves safer: pinned actions, "
                           "least-privilege tokens, no risky triggers, runner monitoring. Tools: Harden-Runner, "
                           "zizmor, OSSF Scorecard."),
    "dependency_updates": ("Automated dependency updates",
                           "Opens pull requests to keep dependencies up to date. Tools: Dependabot version "
                           "updates, Renovate."),
    "container_scanning": ("Container image scanning",
                           "Scans container images or Dockerfiles the project builds for vulnerable packages and "
                           "bad practices. Tools: Trivy, Grype, Docker Scout, Hadolint."),
    "secret_scanning": ("Secret scanning",
                        "Detects credentials (API keys, tokens, passwords) committed to the repository. Tools: "
                        "Gitleaks, TruffleHog, GitHub secret scanning."),
    "sbom_license": ("SBOM / license compliance",
                     "Produces a software bill of materials or checks dependency licences, for projects that "
                     "others ship or redistribute. Tools: Syft/anchore SBOM, FOSSA, license checkers."),
}

GUIDE = """HOW TO RATE (read before starting; about 3 minutes per repository)

1. Open the snapshot link. It shows the repository exactly as it was on the snapshot date. Judge THAT
   version. Do not look at the repository's later history, current workflows, issues or releases.
2. Skim the README, the folder structure, the main source folders, .github/workflows, and any Dockerfile,
   package manifests (package.json, requirements.txt, pom.xml, go.mod, ...) or IaC files.
3. For each row of that repository, ask: "If this project added a tool of this kind now, would it
   meaningfully improve the project's security?"
      2 = clearly useful       the project has exactly what this kind of tool protects, and it matters
                               (e.g. container scanning for a project that builds and publishes images)
      1 = possibly useful      some benefit, but small, or you are unsure
      0 = not useful           not applicable (e.g. container scanning with no Dockerfile), or negligible
4. Rate each row on its own. Several rows of one repository may all be 2, or all be 0.
5. Use the notes column for anything unusual (repo archived/empty, link broken, unsure why).
   If the link is broken, leave the rating empty and write "broken" in notes.
6. Do not discuss repositories with the other rater until you have both finished, except for the pilot
   (the first 10 repositories), which you compare and discuss before rating the rest.

CATEGORIES
"""


def owner(r):
    return r.split("/")[0].lower()


def make(args):
    raters = [r.strip() for r in args.raters.split(",") if r.strip()]
    if len(raters) < 2:
        raise SystemExit("Give at least two raters, e.g. --raters elma,abdul")
    OUT.mkdir(parents=True, exist_ok=True)
    existing = [OUT / f"sheet_{r}.xlsx" for r in raters if (OUT / f"sheet_{r}.xlsx").exists()]
    if existing and not args.force:
        raise SystemExit(f"{existing[0]} already exists (it may hold ratings). Use --force to overwrite.")

    oof = pd.read_csv(paths.code_result("transformer") + "/oof.csv.gz", dtype={"cutoff_commit": str})
    ours = oof.pivot_table(index=["repository", "cutoff_commit"], columns="target", values="score")
    ys = oof.pivot_table(index=["repository", "cutoff_commit"], columns="target", values="y")
    b = pd.read_csv(paths.code_result("baselines") + "/oof.csv.gz", dtype={"cutoff_commit": str})
    b = b[(b.setting == "main") & (b.model == "popularity")]
    pop = b.pivot_table(index=["repository", "cutoff_commit"], columns="target", values="score")
    feats = pd.read_csv(paths.code_result("baselines") + "/features.csv", dtype={"cutoff_commit": str}) \
        .set_index(["repository", "cutoff_commit"])
    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str}) \
        .drop_duplicates(["repository", "cutoff_commit"]).set_index(["repository", "cutoff_commit"])

    keys = ours.index.intersection(pop.index).intersection(feats.index)
    df = pd.DataFrame(index=keys).reset_index()
    df["adopter"] = ys.loc[keys, "adoption"].values.astype(int)
    df["owner"] = df.repository.map(owner)
    rng = np.random.default_rng(SEED)
    def top3(row):
        return frozenset(row[HEADS].astype(float).sort_values(ascending=False).index[:3])
    df["differ"] = [int(top3(ours.loc[k]) != top3(pop.loc[k])) for k in zip(df.repository, df.cutoff_commit)]
    share_differ = df.differ.mean()                          # over ALL test snapshots, before sampling
    df = df.iloc[rng.permutation(len(df))].drop_duplicates("owner")          # one repo per owner
    # Ours and popularity agree on the top 3 for about 2 in 3 repos; those cannot show a difference.
    # So --differ-share of the sample comes from repos where they disagree; weights undo this later.
    n_dif = int(round(args.n * args.differ_share))
    parts = []
    for dif, n_s in ((1, n_dif), (0, args.n - n_dif)):
        g = df[df.differ == dif]
        h = n_s // 2
        parts.append(pd.concat([g[g.adopter == 1].head(n_s - h), g[g.adopter == 0].head(h)]))
    pick = pd.concat(parts)
    pop_share = {1: share_differ, 0: 1 - share_differ}
    n_in = pick.differ.value_counts().to_dict()
    pick["weight"] = [pop_share[d] / n_in[d] for d in pick.differ]
    pick = pick.iloc[rng.permutation(len(pick))].reset_index(drop=True)

    items, key = [], []
    for ri, r in enumerate(pick.itertuples(), 1):
        k = (r.repository, r.cutoff_commit)
        so, sp = ours.loc[k, HEADS], pop.loc[k, HEADS]
        top_o = list(so.sort_values(ascending=False).index[:3])
        top_p = list(sp.sort_values(ascending=False).index[:3])
        cats = list(dict.fromkeys(top_o + top_p))
        rest = [c for c in HEADS if c not in cats]
        control = rng.choice(rest) if rest else None
        if control:
            cats.append(control)
        cats = [cats[x] for x in rng.permutation(len(cats))]
        f, c = feats.loc[k], cs.loc[k]
        snap = c["snapshot_commit"]
        facts = (f"{f.top_lang if isinstance(f.top_lang, str) else 'no main language'}; "
                 f"{int(f.lines_source):,} source lines; {int(f.n_files):,} files; "
                 f"workflows {int(f.n_workflow)}, Dockerfiles {int(f.n_container)}, IaC {int(f.n_iac)}, "
                 f"manifests {int(f.n_manifest)}, lockfiles {int(f.n_lockfile)}, tests {int(f.n_test)}")
        for cat in cats:
            iid = f"R{ri:03d}-{HEADS.index(cat)}"
            items.append({"item_id": iid, "repo_no": ri, "repository": r.repository,
                          "snapshot_link": f"https://github.com/{r.repository}/tree/{snap}",
                          "snapshot_date": str(c["snapshot_date"])[:10], "repo_facts": facts,
                          "category": DEFS[cat][0], "what_it_means": DEFS[cat][1], "rating": None, "notes": ""})
            key.append({"item_id": iid, "repo_no": ri, "repository": r.repository, "cutoff_commit": r.cutoff_commit,
                        "category": cat, "in_ours": int(cat in top_o),
                        "ours_rank": top_o.index(cat) + 1 if cat in top_o else None, "ours_p": float(so[cat]),
                        "in_pop": int(cat in top_p), "pop_rank": top_p.index(cat) + 1 if cat in top_p else None,
                        "control": int(cat == control), "adopter": int(r.adopter),
                        "stratum": "differ" if r.differ else "same", "weight": float(r.weight),
                        "adopted_later": int(ys.loc[k, cat])})
    items, key = pd.DataFrame(items), pd.DataFrame(key)
    key.to_csv(OUT / "key.csv", index=False)
    for rater in raters:
        write_sheet(items, OUT / f"sheet_{rater}.xlsx", rater)

    per = items.groupby("repo_no").size()
    print(f"{len(pick)} repositories ({pick.adopter.sum()} adopters, {(1 - pick.adopter).sum()} non-adopters), "
          f"{len(items)} items ({per.mean():.1f} per repo, {per.min()}-{per.max()})")
    print(f"Ours and popularity disagree on the top 3 for {share_differ:.0%} of all test repos; the sample has "
          f"{pick.differ.sum()} such repos and {(1 - pick.differ).sum()} where they agree (weights correct for this)")
    print(f"Popularity's top 3 (same for almost every repo): "
          + ", ".join(key[key.in_pop == 1].groupby("category").size().sort_values(ascending=False).index[:3]))
    print(f"Estimated work: about {len(pick) * 3 // 60} hours per rater.")
    print(f"Wrote {', '.join(f'sheet_{r}.xlsx' for r in raters)} and key.csv (keep it closed) in {OUT}")


def write_sheet(items, path, rater):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "items"
    cols = list(items.columns)
    ws.append(cols)
    for row in items.itertuples(index=False):
        ws.append(list(row))
    widths = {"item_id": 10, "repo_no": 8, "repository": 30, "snapshot_link": 40, "snapshot_date": 12,
              "repo_facts": 50, "category": 28, "what_it_means": 60, "rating": 9, "notes": 30}
    for j, c in enumerate(cols, 1):
        letter = ws.cell(1, j).column_letter
        ws.column_dimensions[letter].width = widths.get(c, 12)
        ws.cell(1, j).font = Font(bold=True)
    rating_col = ws.cell(1, cols.index("rating") + 1).column_letter
    dv = DataValidation(type="list", formula1='"0,1,2"', allow_blank=True,
                        error="Use 0 (not useful), 1 (possibly useful) or 2 (clearly useful)")
    ws.add_data_validation(dv)
    dv.add(f"{rating_col}2:{rating_col}{len(items) + 1}")
    shade = PatternFill("solid", fgColor="F2F2F2")
    for i, rn in enumerate(items.repo_no, 2):                    # shade every other repository
        for j in range(1, len(cols) + 1):
            if rn % 2 == 0:
                ws.cell(i, j).fill = shade
            ws.cell(i, j).alignment = Alignment(vertical="top", wrap_text=cols[j - 1] in ("what_it_means", "repo_facts"))
        link = ws.cell(i, cols.index("snapshot_link") + 1)
        link.hyperlink = link.value
    ws.freeze_panes = "C2"
    g = wb.create_sheet("Guide")
    for line in (f"Rater: {rater}\n\n" + GUIDE).split("\n"):
        g.append([line])
    for name, desc in DEFS.values():
        g.append([f"{name}: {desc}"])
    g.column_dimensions["A"].width = 120
    wb.save(path)


# --------------------------------------------------------------------------- analysis
def read_ratings(path):
    d = pd.read_excel(path, sheet_name="items") if str(path).endswith(".xlsx") else pd.read_csv(path)
    d["rating"] = pd.to_numeric(d["rating"], errors="coerce")
    bad = d.rating.notna() & ~d.rating.isin([0, 1, 2])
    if bad.any():
        raise SystemExit(f"{path}: ratings must be 0, 1 or 2 (rows {list(d.index[bad] + 2)[:10]})")
    return d[["item_id", "rating"]]


def kappa(a, b, weights=None):
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(a, b, weights=weights) if len(set(a) | set(b)) > 1 else np.nan


def boot(values, n=2000, seed=SEED):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def analyse(args):
    from scipy.stats import wilcoxon
    key = pd.read_csv(OUT / "key.csv")
    sheets = sorted(OUT.glob("sheet_*.xlsx")) + sorted(OUT.glob("sheet_*.csv"))
    if len(sheets) < 2:
        raise SystemExit(f"Need at least two filled sheets in {OUT}")
    names = [p.stem.replace("sheet_", "") for p in sheets]
    r = key.copy()
    for nm, p in zip(names, sheets):
        r = r.merge(read_ratings(p).rename(columns={"rating": f"r_{nm}"}), on="item_id", how="left")
    rc = [f"r_{nm}" for nm in names]
    done = r[rc].notna().all(1)
    full = r.groupby("repo_no").apply(lambda g: done[g.index].all())          # every item rated by everyone
    r = r[r.repo_no.isin(full[full].index)].copy()
    print(f"Repositories fully rated by all {len(names)} raters: {r.repo_no.nunique()} "
          f"({len(r)} items). Partly rated ones are left out.")
    if r.empty:
        return
    res_dir = OUT / "results"
    res_dir.mkdir(exist_ok=True)

    # agreement
    agr = []
    for i in range(len(rc)):
        for j in range(i + 1, len(rc)):
            a, b = r[rc[i]].astype(int), r[rc[j]].astype(int)
            agr.append({"pair": f"{names[i]} vs {names[j]}", "n_items": len(r),
                        "exact_agreement": float((a == b).mean()),
                        "kappa_weighted_0_1_2": kappa(a, b, "linear"),
                        "kappa_useful_yes_no": kappa((a >= 1).astype(int), (b >= 1).astype(int)),
                        "kappa_clearly_useful": kappa((a == 2).astype(int), (b == 2).astype(int))})
    agr = pd.DataFrame(agr)
    agr.to_csv(res_dir / "agreement.csv", index=False)
    print("\n== Agreement (kappa: <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, 0.6-0.8 substantial)")
    print(agr.round(3).to_string(index=False))

    r["mean_rating"] = r[rc].mean(1)
    r["useful_strict"] = (r.mean_rating >= 1.5).astype(int)
    r["useful_lenient"] = (r.mean_rating >= 1.0).astype(int)
    r.to_csv(res_dir / "items_scored.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows, h2h_rows = [], []
    for level in ("strict", "lenient"):
        col = f"useful_{level}"
        per = r.groupby("repo_no").apply(lambda g: pd.Series({
            "ours": g.loc[g.in_ours == 1, col].sum() / 3, "popularity": g.loc[g.in_pop == 1, col].sum() / 3,
            "adopter": g.adopter.iloc[0], "stratum": g.stratum.iloc[0], "weight": g.weight.iloc[0]}))
        for subset, sel in (("all", per.index), ("adopters", per.index[per.adopter == 1]),
                            ("non-adopters", per.index[per.adopter == 0])):
            p = per.loc[sel]
            if len(p) < 4:
                continue
            est = lambda q: pd.Series({"ours": np.average(q.ours, weights=q.weight),
                                       "pop": np.average(q.popularity, weights=q.weight)})
            point = est(p)
            bs = []
            for _ in range(2000):                         # stratified bootstrap: resample inside each stratum
                q = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31)))
                               for _, g in p.groupby("stratum")])
                bs.append(est(q))
            bs = pd.DataFrame(bs)
            d = bs.ours - bs["pop"]
            rows.append({"useful": level, "repos": subset, "n": len(p),
                         "ours_p@3": point.ours, "ours_lo": bs.ours.quantile(.025), "ours_hi": bs.ours.quantile(.975),
                         "pop_p@3": point["pop"], "pop_lo": bs["pop"].quantile(.025), "pop_hi": bs["pop"].quantile(.975),
                         "diff": point.ours - point["pop"], "diff_lo": d.quantile(.025), "diff_hi": d.quantile(.975)})

        # head to head where they disagree: ours' own picks vs popularity's own picks, same repo
        dis = r[r.stratum == "differ"]
        hh = dis.groupby("repo_no").apply(lambda g: pd.Series({
            "ours_only": g.loc[(g.in_ours == 1) & (g.in_pop == 0), "mean_rating"].mean(),
            "pop_only": g.loc[(g.in_pop == 1) & (g.in_ours == 0), "mean_rating"].mean()})).dropna()
        if len(hh) and level == "strict":
            dd = hh.ours_only - hh.pop_only
            nz = dd != 0
            h2h_rows.append({"n_repos": len(hh), "ours_wins": int((dd > 0).sum()), "ties": int((dd == 0).sum()),
                             "pop_wins": int((dd < 0).sum()), "mean_rating_ours_only": hh.ours_only.mean(),
                             "mean_rating_pop_only": hh.pop_only.mean(),
                             "wilcoxon_p": wilcoxon(dd[nz]).pvalue if nz.sum() >= 5 else np.nan})
    prec = pd.DataFrame(rows)
    prec.to_csv(res_dir / "precision.csv", index=False)
    pd.set_option("display.width", 180)
    print("\n== Precision@3 (share of each system's top 3 judged useful), weighted to all test repos, "
          "95% stratified bootstrap CIs")
    print(prec.round(3).to_string(index=False))
    if h2h_rows:
        h2h = pd.DataFrame(h2h_rows)
        h2h.to_csv(res_dir / "head_to_head.csv", index=False)
        print("\n== Head to head where the systems disagree: mean rating (0-2) of the categories only ours "
              "suggested vs only popularity suggested, per repo")
        print(h2h.round(3).to_string(index=False))

    print("\n== Other checks (strict / lenient)")
    def share(sel):
        s = r[sel]
        return f"{s.useful_strict.mean():.0%} / {s.useful_lenient.mean():.0%}  (n={len(s)})" if len(s) else "-"
    print(f"  control items (random category)          useful: {share(r.control == 1)}")
    print(f"  only ours suggested it                   useful: {share((r.in_ours == 1) & (r.in_pop == 0))}")
    print(f"  only popularity suggested it             useful: {share((r.in_pop == 1) & (r.in_ours == 0))}")
    print(f"  both suggested it                        useful: {share((r.in_ours == 1) & (r.in_pop == 1))}")
    print(f"  adopted later (historical label = 1)     useful: {share(r.adopted_later == 1)}")
    print(f"  recommended by ours, never adopted       useful: {share((r.in_ours == 1) & (r.adopted_later == 0))}")
    by_cat = r.groupby("category").agg(n=("useful_strict", "size"), useful_strict=("useful_strict", "mean"),
                                       useful_lenient=("useful_lenient", "mean"), mean_rating=("mean_rating", "mean"))
    print("\n== Per category")
    print(by_cat.round(2).to_string())
    by_cat.to_csv(res_dir / "per_category.csv")
    print(f"\n-> {res_dir}")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--raters", default="rater1,rater2", help="comma list; one sheet each")
    m.add_argument("--n", type=int, default=100, help="repositories")
    m.add_argument("--differ-share", type=float, default=0.6,
                   help="share of sampled repos where ours and popularity disagree on the top 3")
    m.add_argument("--force", action="store_true", help="overwrite existing sheets (loses ratings)")
    m.add_argument("--out-dir", default=str(Path(paths.ROOT) / "labels" / "rq4"))
    a = sub.add_parser("analyse")
    a.add_argument("--out-dir", default=str(Path(paths.ROOT) / "labels" / "rq4"))
    args = ap.parse_args()
    OUT = Path(args.out_dir)
    make(args) if args.cmd == "make" else analyse(args)


if __name__ == "__main__":
    main()
