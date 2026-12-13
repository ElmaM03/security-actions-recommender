"""
check_snapshots.py: sanity checks on the snapshots from fetch_snapshots.py, before anything is trained on them.

Question 1 (leakage): can a single trivial number tell the groups apart?
  If snapshot DATE alone separates adopters from non-adopters, the model can learn "old vs new
  code" instead of "needs security". Same for SIZE: if adopters are simply bigger, the model
  learns "big repo". For each number we report the AUC of using it ALONE to separate two groups:
     0.50 = no signal (good)   0.60 = weak   0.70+ = a shortcut the model will exploit
  (AUC is shown direction-free: 0.30 is reported as 0.70.)

Question 2 (gate): what does a real repo that adopted security actions look like?
  Percentiles of the dependents (true workflow users of a security action) and adopters give a
  minimum-complexity cutoff for "nothing to secure, no recommendation".

Input : snapshots.csv (fetch_snapshots.py)
Output: results/code_model/snapshot_checks/
          leakage_auc.csv         one row per (feature, comparison): AUC, medians, KS test
          group_summary.csv       medians / quartiles per group
          gate_percentiles.csv    p1/p5/p10/p25/p50 of positives, and % of each group below
          snapshot_dates.png      snapshot dates per group
          sizes.png               source lines per group (log scale)

Run:  python src/pipeline/7_code_model/check_snapshots.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py)
import paths  # noqa: E402
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

OUT = Path(paths.code_result("snapshot_checks"))
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ["adopters", "nonadopters", "dependents"]
# positive group vs negative group; the first is what the old model trained on
COMPARISONS = [("adopters", "nonadopters"), ("dependents", "nonadopters"), ("adopters", "dependents")]
COUNT_COLS = ["n_files", "n_source", "n_test", "n_workflow", "n_manifest", "n_lockfile", "n_container",
              "n_iac", "n_security_config", "n_build", "n_docs", "n_config", "n_binary", "n_vendored",
              "n_langs", "lines_source", "lines_test", "bytes_total"]
GATE_COLS = ["lines_source", "n_source", "n_files", "n_manifest", "n_workflow"]


def load():
    s = pd.read_csv(paths.SNAPSHOTS_CSV)
    s = s[s["status"] == "ok"].copy()
    # a repo in two groups (e.g. "adopters+dependents") counts in both
    s["group"] = s["groups"].str.split("+")
    s = s.explode("group")
    s = s[s["group"].isin(GROUPS)]
    date = pd.to_datetime(s["snapshot_date"], utc=True, errors="coerce")
    s["snapshot_year"] = date.dt.year + (date.dt.dayofyear - 1) / 365.25   # e.g. 2022.37
    for c in ["n_container", "n_iac", "n_security_config", "n_lockfile", "n_test"]:
        s["has_" + c[2:]] = (s[c] > 0).astype(int)
    # "nothing to secure": no source, no manifest, no IaC, no container (workflows alone don't count)
    s["nothing_to_secure"] = ((s["n_source"] == 0) & (s["n_manifest"] == 0) & (s["n_iac"] == 0)
                              & (s["n_container"] == 0)).astype(int)
    return s


def single_feature_auc(s):
    feats = ["snapshot_year"] + COUNT_COLS + [c for c in s.columns if c.startswith("has_")] \
        + ["nothing_to_secure"]
    rows = []
    for pos, neg in COMPARISONS:
        a, b = s[s["group"] == pos], s[s["group"] == neg]
        for f in feats:
            x = pd.concat([a[f], b[f]]).astype(float)
            y = np.r_[np.ones(len(a)), np.zeros(len(b))]
            ok = x.notna().to_numpy()
            if ok.sum() < 10 or x[ok].nunique() < 2:
                continue
            auc = roc_auc_score(y[ok], x[ok])
            ks = ks_2samp(a[f].dropna(), b[f].dropna())
            rows.append({"comparison": f"{pos} vs {neg}", "feature": f,
                         "auc": round(max(auc, 1 - auc), 3),
                         "higher_in": pos if auc >= 0.5 else neg,
                         f"median_pos": a[f].median(), f"median_neg": b[f].median(),
                         "ks_stat": round(ks.statistic, 3), "ks_p": ks.pvalue})
    out = pd.DataFrame(rows).sort_values(["comparison", "auc"], ascending=[True, False])
    out["verdict"] = pd.cut(out["auc"], [0, 0.55, 0.6, 0.7, 1.01],
                            labels=["none", "slight", "weak", "SHORTCUT"], right=False)
    return out


def group_summary(s):
    cols = ["snapshot_year", "lines_source", "n_files", "n_source", "n_workflow", "n_manifest",
            "n_container", "n_iac", "nothing_to_secure"]
    q = s.groupby("group")[cols].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = [f"{c}_p{int(p * 100)}" for c, p in q.columns]
    q.insert(0, "n_repos", s.groupby("group").size())
    q["pct_nothing_to_secure"] = (s.groupby("group")["nothing_to_secure"].mean() * 100).round(1)
    return q


def gate_table(s):
    rows = []
    pos = s[s["group"].isin(["dependents", "adopters"])]
    for c in GATE_COLS:
        pct = pos[c].quantile([0.01, 0.05, 0.10, 0.25, 0.5])
        row = {"feature": c, **{f"positives_p{int(p * 100)}": v for p, v in pct.items()}}
        cut = pct[0.05]                                  # proposed cutoff: 5th percentile of positives
        for g in GROUPS:
            row[f"pct_{g}_below_p5"] = round((s.loc[s["group"] == g, c] < cut).mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def plots(s):
    colors = {"adopters": "#2a6fdb", "nonadopters": "#9aa0a6", "dependents": "#e8710a"}
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(np.floor(s["snapshot_year"].min()), np.ceil(s["snapshot_year"].max()) + 0.25, 0.25)
    for g in GROUPS:
        ax.hist(s.loc[s["group"] == g, "snapshot_year"], bins=bins, histtype="step", lw=2,
                density=True, label=g, color=colors[g])
    ax.set_xlabel("snapshot date (year)"); ax.set_ylabel("share of repos"); ax.legend()
    ax.set_title("When were the snapshots taken? (overlap = good)")
    fig.tight_layout(); fig.savefig(OUT / "snapshot_dates.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 7, 50)
    for g in GROUPS:
        ax.hist(np.log10(s.loc[s["group"] == g, "lines_source"] + 1), bins=bins, histtype="step",
                lw=2, density=True, label=g, color=colors[g])
    ax.set_xlabel("source lines (log10, excl. vendored)"); ax.set_ylabel("share of repos"); ax.legend()
    ax.set_title("How big are the repos? (overlap = good)")
    fig.tight_layout(); fig.savefig(OUT / "sizes.png", dpi=150); plt.close(fig)


def main():
    s = load()
    print("snapshots per group:", s["group"].value_counts().to_dict())

    auc = single_feature_auc(s)
    auc.to_csv(OUT / "leakage_auc.csv", index=False)
    pd.set_option("display.width", 160)
    print("\n=== Can ONE number separate the groups?  (0.5 = no, 0.7+ = shortcut) ===")
    for comp, g in auc.groupby("comparison", sort=False):
        print(f"\n{comp}  (top 8)")
        print(g.head(8)[["feature", "auc", "higher_in", "median_pos", "median_neg", "verdict"]]
              .to_string(index=False))

    summ = group_summary(s)
    summ.to_csv(OUT / "group_summary.csv")
    print("\n=== Medians per group ===")
    print(summ[["n_repos", "snapshot_year_p50", "lines_source_p50", "n_files_p50", "n_workflow_p50",
                "n_manifest_p50", "pct_nothing_to_secure"]].to_string())

    gate = gate_table(s)
    gate.to_csv(OUT / "gate_percentiles.csv", index=False)
    print("\n=== Gate: percentiles of positives (adopters + dependents), % of each group below p5 ===")
    print(gate.to_string(index=False))

    plots(s)
    print(f"\nWrote {OUT}/ (leakage_auc.csv, group_summary.csv, gate_percentiles.csv, "
          "snapshot_dates.png, sizes.png)")


if __name__ == "__main__":
    main()
