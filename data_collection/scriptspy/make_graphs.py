#!/usr/bin/env python3
"""
Build the figures for the dependents / usage analysis.

Inputs  (defaults assume you run this from the folder that contains output\\):
    output/dependents.csv         raw dependents (before cleaning)
    output/dependents_usage.csv   cleaned dependents + usage columns from scan_workflows.py export
Outputs: output/graphs/*.png

    python make_graphs.py
    python make_graphs.py --raw output/dependents.csv --usage output/dependents_usage.csv --out output/graphs

Re-run it after every `scan_workflows.py export` so the figures follow the latest labels.
Needs: pandas, matplotlib, numpy  (pip install pandas matplotlib numpy)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL, RED, GREY, BLUE = "#1b9e8f", "#d9593d", "#9aa0a6", "#3b6fb6"
REF_DATE = pd.Timestamp("2026-12-01", tz="UTC")  # snapshot date used for age / recency

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 11, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})


def read_any(path):
    """CSV, or an Excel file saved with a .csv extension."""
    with open(path, "rb") as fh:
        if fh.read(4) == b"PK\x03\x04":
            with open(path, "rb") as xfh:
                return pd.read_excel(xfh, engine="openpyxl")
    return pd.read_csv(path)


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def save(fig, out, name, note=None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=8, color="#666", ha="left", va="bottom")
    if fig.get_layout_engine() is None:
        fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(os.path.join(out, name))
    plt.close(fig)
    print("wrote", name)


def rate_bars(ax, labels, k, n, title, xlabel, color=TEAL, overall=None, rotate=0):
    lo, hi = wilson(k, n)
    r = np.asarray(k) / np.asarray(n)
    x = np.arange(len(labels))
    ax.bar(x, r, color=color, width=0.7)
    ax.errorbar(x, r, yerr=[r - lo, hi - r], fmt="none", ecolor="#333", capsize=3, lw=1)
    if overall is not None:
        ax.axhline(overall, color="#333", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={int(ni):,})" for l, ni in zip(labels, n)], rotation=rotate,
                       ha="right" if rotate else "center", fontsize=8.5)
    ax.set_ylim(0.6, 1.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("share using the action")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=os.path.join("output", "dependents.csv"))
    ap.add_argument("--usage", default=os.path.join("output", "dependents_usage.csv"))
    ap.add_argument("--out", default=os.path.join("output", "graphs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = read_any(args.raw)
    u = read_any(args.usage)
    pre_fix = "via_reusable" not in u.columns
    note = ("Labels from matcher v1: reusable workflows inside the action's own repo were counted as 'not used'. "
            "Re-run scan_workflows.py export, then this script." if pre_fix else None)

    u["label"] = u["uses_action"].astype(str).str.lower().map({"true": True, "false": False})
    sc = u[u.label.notna()].copy()
    sc["used"] = sc.label.astype(bool)
    overall = sc.used.mean()
    n_used, n_not, n_unk = int(sc.used.sum()), int((~sc.used).sum()), int(u.label.isna().sum())

    # ---- 1. cleaning funnel ------------------------------------------------
    steps = [("Raw dependents collected", len(raw))]
    d = raw[raw.found == 1]; steps.append(("Repository found (not-found removed)", len(d)))
    d = d.drop_duplicates(["action_slug", "dep_repo"]); steps.append(("Duplicate pairs removed", len(d)))
    d = d[d.is_fork == 0]; steps.append(("Forks removed", len(d)))
    d = d[d.is_archived == 0]; steps.append(("Archived removed", len(d)))
    d = d[d.stars > 0]; steps.append(("0-star repos removed", len(d)))
    d = d[d.commits >= 10]; steps.append((">=10 commits", len(d)))
    if len(u) != len(d):
        steps.append(("Final cleaned dataset (other checks)", len(u)))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    texts = []
    for i, (_, v) in enumerate(steps):
        texts.append(f"{v:,}" if i == 0 else f"{v:,}   (-{steps[i - 1][1] - v:,})")
    labels = [s[0] for s in steps][::-1]
    vals = [s[1] for s in steps][::-1]
    texts = texts[::-1]
    cols = [BLUE] * len(vals); cols[-1] = GREY; cols[0] = TEAL
    ax.barh(labels, vals, color=cols)
    for i, (v, t) in enumerate(zip(vals, texts)):
        ax.text(v + max(vals) * 0.01, i, t, va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("dependent records remaining after each step")
    ax.set_title("Cleaning funnel: from raw dependents to the analysed dataset")
    save(fig, args.out, "fig1_cleaning_funnel.png")

    # ---- 2. dependents per action -----------------------------------------
    per = raw.groupby("action_slug").size()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bins = np.logspace(0, np.log10(per.max() * 1.1), 30)
    ax.hist(per, bins=bins, color=BLUE, edgecolor="white")
    ax.set_xscale("log")
    ax.axvline(3000, color=RED, ls="--", lw=1.5)
    n_cap = int((per >= 3000).sum())
    ax.text(3000 * 0.9, ax.get_ylim()[1] * 0.92, f"3,000 cap\n{n_cap} actions reached it", color=RED, ha="right", va="top")
    ax.axvline(per.median(), color="#333", ls=":", lw=1.5)
    ax.text(per.median() * 1.1, ax.get_ylim()[1] * 0.78, f"median = {per.median():.0f}", ha="left")
    ax.set_xlabel("dependents collected per action (log scale)")
    ax.set_ylabel("number of actions")
    ax.set_title(f"Most actions have few dependents ({len(per):,} actions with at least one)")
    save(fig, args.out, "fig2_dependents_per_action.png")

    # ---- 3. overall outcome -----------------------------------------------
    tot = n_used + n_not + n_unk
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = 0
    for lab, v, c in (("Uses the action", n_used, TEAL), ("Does not use it", n_not, RED), ("Unknown", n_unk, GREY)):
        ax.barh([0], [v], left=left, color=c, label=f"{lab}: {v:,} ({v / tot:.1%})")
        if v / tot > 0.05:
            ax.text(left + v / 2, 0, f"{v / tot:.1%}", ha="center", va="center", color="white", fontsize=14, fontweight="bold")
        left += v
    ax.set_xlim(0, tot); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("dependent records")
    ax.set_title("Do listed dependents actually use the action?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=9)
    save(fig, args.out, "fig3_usage_overall.png", note)

    # ---- 4. per-action usage rate -----------------------------------------
    pa = sc.groupby("action_slug").used.agg(used="sum", n="size")
    pa["rate"] = pa.used / pa.n
    big = pa[pa.n >= 20]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.hist(big.rate, bins=np.linspace(0, 1, 21), color=TEAL, edgecolor="white")
    ax.axvline(big.rate.median(), color="#333", ls="--")
    ax.text(big.rate.median() - 0.01, ax.get_ylim()[1] * 0.9, f"median {big.rate.median():.0%}", ha="right")
    ax.set_xlabel("share of an action's dependents that actually use it")
    ax.set_ylabel("number of actions")
    ax.set_title(f"Usage rate varies by action (actions with at least 20 scanned dependents, n={len(big)})")
    save(fig, args.out, "fig4_usage_rate_per_action.png", note)

    # ---- 5. outlier actions -----------------------------------------------
    b50 = pa[pa.n >= 50].sort_values("rate").head(12)
    top_nu = (pa.n - pa.used).sort_values(ascending=False).head(12)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.8))
    axs[0].barh(b50.index[::-1], b50.rate[::-1], color=RED)
    for i, (idx, r) in enumerate(b50[::-1].iterrows()):
        axs[0].text(r.rate + 0.01, i, f"{int(r.used)}/{int(r.n)}", va="center", fontsize=8)
    axs[0].set_xlim(0, 1.15); axs[0].set_xlabel("share using the action")
    axs[0].set_title("Lowest usage rate (actions with 50+ dependents)")
    axs[0].tick_params(axis="y", labelsize=8)
    axs[1].barh(top_nu.index[::-1], top_nu[::-1], color=RED)
    for i, v in enumerate(top_nu[::-1]):
        axs[1].text(v + top_nu.max() * 0.01, i, f"{int(v):,}", va="center", fontsize=8)
    axs[1].set_xlim(0, top_nu.max() * 1.12)
    axs[1].set_xlabel("dependents not using the action")
    share = top_nu.head(10).sum() / (~sc.used).sum()
    axs[1].set_title(f"Most 'not used' rows (top 10 = {share:.0%} of all)")
    axs[1].tick_params(axis="y", labelsize=8)
    save(fig, args.out, "fig5_outlier_actions.png", note)

    # ---- 6. usage by repository characteristics -----------------------------
    sc["created"] = pd.to_datetime(sc.created_at, utc=True)
    sc["pushed"] = pd.to_datetime(sc.pushed_at, utc=True)
    sc["age_y"] = (REF_DATE - sc.created).dt.days / 365.25
    sc["since_push"] = (REF_DATE - sc.pushed).dt.days

    def grp(col, edges, labels):
        g = sc.groupby(pd.cut(sc[col], edges, labels=labels), observed=True).used.agg(["sum", "size"])
        return list(g.index.astype(str)), g["sum"].values, g["size"].values

    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5), layout="constrained")
    a = axs.ravel()
    L, k, n = grp("commits", [0, 24, 49, 99, 249, 499, 999, 1e9], ["10-24", "25-49", "50-99", "100-249", "250-499", "500-999", "1000+"])
    rate_bars(a[0], L, k, n, "By number of commits", "commits", overall=overall, rotate=0)
    L, k, n = grp("stars", [0, 1, 4, 9, 49, 99, 499, 1e9], ["1", "2-4", "5-9", "10-49", "50-99", "100-499", "500+"])
    rate_bars(a[1], L, k, n, "By stars", "stars", overall=overall, rotate=0)
    L, k, n = grp("age_y", [-1, .5, 1, 2, 4, 100], ["<6 mo", "6-12 mo", "1-2 y", "2-4 y", "4+ y"])
    rate_bars(a[2], L, k, n, "By repository age", "age at 1 Dec 2026", overall=overall)
    L, k, n = grp("since_push", [-1, 30, 90, 365, 1e5], ["<=30 d", "31-90 d", "91-365 d", ">1 y"])
    rate_bars(a[3], L, k, n, "By time since last push", "days since last push", overall=overall)
    top = sc.language.value_counts().head(10).index
    g = sc[sc.language.isin(top)].groupby("language").used.agg(["sum", "size"]).sort_values("size", ascending=False)
    rate_bars(a[4], list(g.index), g["sum"].values, g["size"].values, "By main language (top 10)", "language", overall=overall, rotate=45)
    rows = []
    for lab, mask in (("different owner", sc.same_owner_as_action == 0), ("same owner as action", sc.same_owner_as_action == 1),
                      ("action not capped", sc.action_capped == 0), ("action capped", sc.action_capped == 1)):
        rows.append((lab, sc[mask].used.sum(), mask.sum()))
    rate_bars(a[5], [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
              "Owner and cap groups", "", overall=overall, rotate=20)
    fig.suptitle("Share of dependents using the action, by repository characteristic (bars = 95% Wilson CI, dashed = overall)", fontsize=12)
    save(fig, args.out, "fig6_usage_by_repo_traits.png", note)

    # ---- 7. why not used ----------------------------------------------------
    nu = sc[~sc.used].copy()
    cat = pd.Series("Has workflows, no security actions at all", index=nu.index)
    cat[nu.n_security_actions_in_repo.fillna(0) > 0] = "Uses other security actions, not this one"
    cat[nu.reusable_unresolved.fillna(0) > 0] = ("Calls reusable workflows (may hide the action)" if not pre_fix
                                                 else "Calls reusable workflows (incl. the action's own, v1 bug)")
    if "owner_mismatch_candidate" in nu.columns:
        cat[nu.owner_mismatch_candidate.astype(str).str.lower().eq("true")] = "Same repo name, different owner (renamed?)"
    cat[nu.scan_status == "no_workflows"] = "No workflow files at all"
    cc = cat.value_counts()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.barh(cc.index[::-1], cc.values[::-1], color=RED)
    for i, v in enumerate(cc.values[::-1]):
        ax.text(v + cc.max() * 0.01, i, f"{v:,} ({v / len(nu):.0%})", va="center", fontsize=9)
    ax.set_xlim(0, cc.max() * 1.2)
    ax.set_xlabel(f"dependents classed as 'not used' (n={len(nu):,})")
    ax.set_title("What do the 'not used' dependents look like?")
    save(fig, args.out, "fig7_why_not_used.png", note)

    # ---- 8. pinning and triggers ---------------------------------------------
    us = sc[sc.used]
    rt = us.ref_type.fillna("").replace("", "unknown").value_counts()
    names = {"sha": "Commit SHA", "tag": "Version tag", "branch_other": "Branch / other", "unknown": "Unknown"}
    trig = us.triggers.fillna("").str.split(";").explode()
    trig = trig[trig != ""].value_counts().head(8) / len(us)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    axs[0].bar([names.get(i, i) for i in rt.index], rt.values / rt.sum(), color=[TEAL, BLUE, RED, GREY][:len(rt)])
    for i, v in enumerate(rt.values / rt.sum()):
        axs[0].text(i, v + 0.01, f"{v:.0%}", ha="center")
    axs[0].set_ylabel("share of repos using the action"); axs[0].set_ylim(0, rt.max() / rt.sum() * 1.15)
    axs[0].set_title("How is the action version pinned?")
    axs[1].barh(trig.index[::-1], trig.values[::-1], color=BLUE)
    for i, v in enumerate(trig.values[::-1]):
        axs[1].text(v + 0.005, i, f"{v:.0%}", va="center", fontsize=9)
    axs[1].set_xlim(0, trig.max() * 1.15)
    axs[1].set_xlabel("share of repos with a workflow trigger containing the action")
    axs[1].set_title("When does it run? (a repo can have several triggers)")
    save(fig, args.out, "fig8_pinning_and_triggers.png", note)

    # ---- 9. how many security actions a repo uses -----------------------------
    rr = sc.drop_duplicates("dep_repo")
    k = rr.n_security_actions_in_repo.fillna(0).clip(upper=8).astype(int).value_counts().sort_index()
    labs = [str(i) if i < 8 else "8+" for i in k.index]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(labs, k.values, color=BLUE)
    for i, v in enumerate(k.values):
        ax.text(i, v + k.max() * 0.01, f"{v:,}", ha="center", fontsize=9)
    ax.set_xlabel("distinct catalogue security actions found in the repo's workflows")
    ax.set_ylabel("number of repositories")
    ax.set_title(f"Most repos use one security action, but many use several (n={len(rr):,} repos)")
    save(fig, args.out, "fig9_actions_per_repo.png", note)

    print(f"\nused={n_used:,} not_used={n_not:,} unknown={n_unk:,}  rate among scanned={overall:.1%}")


if __name__ == "__main__":
    main()