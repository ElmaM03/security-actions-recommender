"""
check_file_cap.py: justify the --max-files cap of embed_files.py (default 256) with numbers.

For every snapshot chosen in build_code_sample.py it runs the same file selection as embed_files.py
(code_embed.select_files) with no cap, then asks what each cap would keep. Files are chosen in
priority order (structure, source, config, tests/docs), so a cap of C keeps exactly the first C
files of the uncapped list. That also means the first 64/128 vectors of a 256 run are the same as
a 64/128 run: smaller caps can be tested later by slicing, without embedding again.

Per cap it reports:
  pct_fully_kept     snapshots whose whole selection fits under the cap
  pct_tier0_kept     share of structure files kept (workflows, manifests, Dockerfiles, IaC, README)
  pct_source_files   share of selectable source files kept
  pct_source_lines   share of selectable source lines kept
  files_to_embed     total files embed_files.py would embed (cost)
The by-label table (use_main rows) shows whether the cap cuts adopters more than non-adopters.

No network, no GPU: it only reads the file lists from fetch_snapshots.py.

Input : code_sample.csv (17c), snapshot_files.jsonl (17)
Output: results/code_model/file_cap_overall.csv    one row per cap
        results/code_model/file_cap_by_label.csv   one row per (cap, label), use_main only
        results/code_model/file_cap_sizes.csv      selectable files per snapshot (percentiles)

Run:  python src/pipeline/7_code_model/check_file_cap.py
      python src/pipeline/7_code_model/check_file_cap.py --caps 64,128,256,512,1024
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, code_embed.py)
import paths  # noqa: E402
import code_embed  # noqa: E402
import argparse
import json

import pandas as pd


def snapshot_row(files, caps):
    """Coverage of one snapshot at every cap."""
    full = code_embed.select_files(files, 10 ** 9)
    n_t0 = sum(f["tier"] == 0 for f in full)
    src = [f for f in full if f["tier"] == 1]
    src_lines = sum(f["lines"] or 0 for f in src)
    row = {"n_selectable": len(full)}
    for c in caps:
        kept = full[:c]
        kept_src = [f for f in kept if f["tier"] == 1]
        row[f"t0_{c}"] = sum(f["tier"] == 0 for f in kept) / n_t0 if n_t0 else 1.0
        row[f"src_{c}"] = len(kept_src) / len(src) if src else 1.0
        row[f"srcl_{c}"] = sum(f["lines"] or 0 for f in kept_src) / src_lines if src_lines else 1.0
        row[f"n_{c}"] = len(kept)
    return row


def summarise(df, caps):
    out = []
    for c in caps:
        out.append({"cap": c,
                    "n_snapshots": len(df),
                    "pct_fully_kept": 100 * (df["n_selectable"] <= c).mean(),
                    "pct_tier0_kept": 100 * df[f"t0_{c}"].mean(),
                    "min_pct_tier0_kept": 100 * df[f"t0_{c}"].min(),
                    "pct_source_files": 100 * df[f"src_{c}"].mean(),
                    "pct_source_lines": 100 * df[f"srcl_{c}"].mean(),
                    "files_to_embed": int(df[f"n_{c}"].sum())})
    return pd.DataFrame(out).round(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps", default="64,128,256,512,1024")
    ap.add_argument("--use", default="main,ablation,reference")
    args = ap.parse_args()
    caps = sorted(int(c) for c in args.caps.split(","))

    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    cs = cs[cs[[f"use_{u.strip()}" for u in args.use.split(",")]].max(axis=1) == 1]
    info = cs.drop_duplicates(["repository", "cutoff_commit"]).set_index(["repository", "cutoff_commit"])
    # a snapshot can be in code_sample under several groups; use_main/label come from its first row
    wanted = set(info.index)

    rows, seen = [], set()
    with open(paths.SNAPSHOT_FILES) as fh:
        for line in fh:
            d = json.loads(line)
            key = (d["repository"], d["cutoff_commit"])
            if key not in wanted or key in seen:
                continue
            seen.add(key)
            r = snapshot_row(d["files"], caps)
            r.update(repository=key[0], cutoff_commit=key[1], label=info.loc[key, "label"],
                     use_main=info.loc[key, "use_main"])
            rows.append(r)
    df = pd.DataFrame(rows)
    print(f"{len(df):,} snapshots with file lists (of {len(wanted):,} selected in code_sample.csv)")

    overall = summarise(df, caps)
    by_label = pd.concat([summarise(g, caps).assign(label=lab)
                          for lab, g in df[df["use_main"] == 1].groupby("label")])
    by_label = by_label[["label"] + [c for c in by_label.columns if c != "label"]]
    sizes = (df["n_selectable"].describe(percentiles=[.25, .5, .75, .9, .95, .99])
             .round(0).rename("selectable_files").to_frame())

    overall.to_csv(paths.code_result("file_cap_overall.csv"), index=False)
    by_label.to_csv(paths.code_result("file_cap_by_label.csv"), index=False)
    sizes.to_csv(paths.code_result("file_cap_sizes.csv"))

    print("\nSelectable files per snapshot (no cap):")
    print(sizes.T.to_string())
    print("\nCoverage per cap (all selected snapshots):")
    print(overall.to_string(index=False))
    print("\nCoverage per cap, use_main only, by label (1 = adopter):")
    print(by_label[["label", "cap", "n_snapshots", "pct_fully_kept", "pct_source_lines"]].to_string(index=False))
    print(f"\nWrote {paths.code_result('file_cap_overall.csv')}\n"
          f"      {paths.code_result('file_cap_by_label.csv')}\n"
          f"      {paths.code_result('file_cap_sizes.csv')}")


if __name__ == "__main__":
    main()
