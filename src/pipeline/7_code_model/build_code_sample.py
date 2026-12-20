"""
build_code_sample.py: decide which snapshots are used for training, for the ablation, and as reference repos.

It does not delete anything: every snapshot gets flags, and later steps filter on them. That keeps
the choice "train on Cardoen only" vs "Cardoen + date-matched dependents" open until training.

Rules (from the check_snapshots.py checks):
  in_period     snapshot before --end (default 2026-01-01). After that date there are adopters but
                no non-adopters (Cardoen data ends), so a temporal test split would be all positives.
  passes_gate   the repo has something to secure: NOT (no source, no manifest, no IaC, no container)
                and NOT (fewer than T_lines source lines AND fewer than T_files files), where T_* are
                the 5th percentiles of adopters (in period).
  strict_ok     dependents only: the repo is not in deps_strict_dropped.csv (filter_deps_strict.py), i.e. it had NO
                other security action before the snapshot. Cardoen rows are strict by construction.
  at_creation   dependents only: adopted 0..6 days after the GitHub repo was created, so the snapshot
                is an almost empty skeleton. Negative days = history imported from elsewhere -> kept.

Uses (one column each, 1 = use this row there):
  use_main       Cardoen adopters (label 1) + non-adopters (label 0), in_period, passes_gate
  use_ablation   use_main + dependents (label 1) that are in_period, strict_ok, not at_creation,
                 passes_gate; dependents get date_weight so their dates match the non-adopters'
  use_reference  dependents that are strict_ok, not at_creation, passes_gate (any date):
                 the "true dependents" for likeness and "similar repos that use this"

Input : snapshots.csv, deps_clean.csv, deps_strict_dropped.csv
Output: code_sample.csv   one row per (repository, cutoff_commit, group) with flags + uses + weight

Run:  python src/pipeline/7_code_model/build_code_sample.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py)
import paths  # noqa: E402
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", default="2026-01-01", help="drop snapshots on/after this date from training")
    ap.add_argument("--creation-days", type=int, default=7,
                    help="dependents adopting within this many days of repo creation are skeletons")
    ap.add_argument("--gate-pct", type=float, default=0.05, help="percentile of adopters for the size gate")
    args = ap.parse_args()

    s = pd.read_csv(paths.SNAPSHOTS_CSV)
    s = s[s["status"] == "ok"].copy()
    s["group"] = s["groups"].str.split("+")
    s = s.explode("group").reset_index(drop=True)
    s["date"] = pd.to_datetime(s["snapshot_date"], utc=True, errors="coerce")
    s["label"] = (s["group"] != "nonadopters").astype(int)
    is_dep = s["group"] == "dependents"

    # ---- in_period
    end = pd.Timestamp(args.end, tz="UTC")
    s["in_period"] = (s["date"] < end).astype(int)

    # ---- passes_gate (thresholds from adopters in period)
    ref = s[(s["group"] == "adopters") & (s["in_period"] == 1)]
    t_lines = float(ref["lines_source"].quantile(args.gate_pct))
    t_files = float(ref["n_files"].quantile(args.gate_pct))
    nothing = (s["n_source"] == 0) & (s["n_manifest"] == 0) & (s["n_iac"] == 0) & (s["n_container"] == 0)
    tiny = (s["lines_source"] < t_lines) & (s["n_files"] < t_files)
    s["nothing_to_secure"] = nothing.astype(int)
    s["passes_gate"] = (~nothing & ~tiny).astype(int)

    # ---- strict_ok (dependents that had no other security action before the snapshot)
    dropped = set(pd.read_csv(paths.DEPS_STRICT_DROPPED)["repository"])
    s["strict_ok"] = np.where(is_dep, (~s["repository"].isin(dropped)).astype(int), 1)

    # ---- at_creation (dependents adopted within N days of repo creation; negative = imported history)
    created = (pd.read_csv(paths.DEPS_CLEAN, usecols=["repository", "created_at"])
                 .drop_duplicates("repository").set_index("repository")["created_at"])
    created = pd.to_datetime(s["repository"].map(created), utc=True, errors="coerce")
    s["days_since_creation"] = (s["date"] - created).dt.days
    s["imported_history"] = (is_dep & (s["days_since_creation"] < 0)).astype(int)
    s["at_creation"] = (is_dep & s["days_since_creation"].between(0, args.creation_days - 1)).astype(int)

    # ---- uses
    cardoen = ~is_dep
    clean_dep = is_dep & (s["strict_ok"] == 1) & (s["at_creation"] == 0) & (s["passes_gate"] == 1)
    s["use_main"] = (cardoen & (s["in_period"] == 1) & (s["passes_gate"] == 1)).astype(int)
    s["use_reference"] = clean_dep.astype(int)
    abl_dep = clean_dep & (s["in_period"] == 1)
    s["use_ablation"] = ((s["use_main"] == 1) | abl_dep).astype(int)

    # ---- date_weight: dependents re-weighted per year so their dates look like the non-adopters'
    s["year"] = s["date"].dt.year
    s["date_weight"] = 1.0
    neg_share = s[(s["group"] == "nonadopters") & (s["use_main"] == 1)]["year"].value_counts(normalize=True)
    dep_share = s[abl_dep]["year"].value_counts(normalize=True)
    w = (neg_share / dep_share).reindex(dep_share.index).fillna(0.0).clip(upper=5.0)
    s.loc[abl_dep, "date_weight"] = s.loc[abl_dep, "year"].map(w).fillna(0.0)
    if s.loc[abl_dep, "date_weight"].sum() > 0:          # keep the dependents' total weight = their count
        s.loc[abl_dep, "date_weight"] *= abl_dep.sum() / s.loc[abl_dep, "date_weight"].sum()

    cols = ["repository", "cutoff_commit", "group", "label", "snapshot_commit", "snapshot_date", "year",
            "in_period", "passes_gate", "nothing_to_secure", "strict_ok", "at_creation", "imported_history",
            "days_since_creation", "use_main", "use_ablation", "use_reference", "date_weight",
            "lines_source", "n_files", "top_lang"]
    s[cols].to_csv(paths.CODE_SAMPLE, index=False)

    # ---- report
    print(f"Gate thresholds (p{int(args.gate_pct * 100)} of adopters): "
          f"< {t_lines:.0f} source lines AND < {t_files:.0f} files, or nothing to secure\n")
    flags = s.groupby("group")[["in_period", "passes_gate", "strict_ok", "at_creation", "imported_history"]].sum()
    flags.insert(0, "snapshots", s.groupby("group").size())
    print("Flags per group (counts):")
    print(flags.to_string(), "\n")
    uses = s.groupby("group")[["use_main", "use_ablation", "use_reference"]].sum()
    print("Rows used per group:")
    print(uses.to_string(), "\n")
    if abl_dep.any():
        print("Ablation dependents: date weight per year (1 = average)")
        print(s[abl_dep].groupby("year")["date_weight"].agg(["size", "mean"]).round(2).to_string(), "\n")
    print(f"Wrote {paths.CODE_SAMPLE}")


if __name__ == "__main__":
    main()
