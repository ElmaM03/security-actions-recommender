#!/usr/bin/env python3
"""
14_label_agreement.py - inter-rater agreement + gold set (Stage 2 / RQ1).

  agree   per-category Cohen's kappa between the two labellers, exact-match rate,
          and adjudication.xlsx listing every disagreement to resolve together
  gold    gold_labels.csv = rows where you agree + your adjudicated decisions

Run:  python 14_label_agreement.py agree --round pilot     after the first 50
      python 14_label_agreement.py agree --round all       after all 300
      (open adjudication.xlsx, fill the yellow cells in sheet 'Final', save)
      python 14_label_agreement.py gold
Input: label_sheet.xlsx (sheets named after the labellers), or one copy per person
       named label_sheet_elma.xlsx / label_sheet_abdul.xlsx (each with its own tab filled)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, repo_features.py)
import paths  # noqa: E402
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

META = ["id", "round", "slug", "title", "repo", "description"]


def read_sheet(name):
    """each labeller may work in their own copy: label_sheet_<name>.xlsx (else label_sheet.xlsx)"""
    own = Path(paths.label_sheet_for(name))
    df = pd.read_excel(own if own.exists() else paths.LABEL_SHEET, sheet_name=name)
    labels = [c for c in df.columns if c not in META + ["readme_excerpt", "inputs", "notes"]]
    for c in labels:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(0, 1).astype(int)
    return df, labels


def cmd_agree(a):
    names = [x.strip() for x in a.labellers.split(",")]
    A, labels = read_sheet(names[0])
    B, _ = read_sheet(names[1])
    if a.round != "all":
        A, B = A[A["round"] == a.round], B[B["round"] == a.round]
    done = (A[labels].sum(axis=1) > 0) & (B[labels].sum(axis=1) > 0)
    if (~done).any():
        print(f"{int((~done).sum())} rows not yet labelled by both (ignored), "
              f"e.g. ids {A.loc[~done, 'id'].head(8).tolist()}")
    A, B = A[done].reset_index(drop=True), B[done].reset_index(drop=True)
    if len(A) == 0:
        raise SystemExit("No rows labelled by both labellers yet.")
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for c in labels:
        x, y = A[c].to_numpy(), B[c].to_numpy()
        both, either = int(((x == 1) & (y == 1)).sum()), int(((x == 1) | (y == 1)).sum())
        k = cohen_kappa_score(x, y) if len(set(x) | set(y)) > 1 else np.nan
        rows.append({"category": c, f"pos_{names[0]}": int(x.sum()), f"pos_{names[1]}": int(y.sum()),
                     "agree_pos": both, "disagree": int((x != y).sum()),
                     "kappa": round(k, 3) if not np.isnan(k) else None})
    t = pd.DataFrame(rows)
    exact = float((A[labels].to_numpy() == B[labels].to_numpy()).all(1).mean())
    valid = t["kappa"].dropna()
    print(f"\n{len(A)} actions labelled by both ({a.round}); exact match on all categories: {exact:.1%}")
    print(t.to_string(index=False))
    print(f"\nmacro kappa over {len(valid)} categories with positives: {valid.mean():.3f}")
    print("guide: <0.40 poor, 0.40-0.60 moderate, 0.60-0.80 substantial, >0.80 almost perfect")
    t.to_csv(paths.agreement(a.round), index=False)

    # adjudication workbook: one row per action with ANY disagreement
    dis = (A[labels].to_numpy() != B[labels].to_numpy()).any(1)
    wb = Workbook()
    ws = wb.active
    ws.title = "Final"
    ws.append(["id", "slug", "title", "repo", "description"] + labels + [f"notes_{names[0]}", f"notes_{names[1]}"])
    yellow, green = PatternFill("solid", fgColor="FFF2CC"), PatternFill("solid", fgColor="E2EFDA")
    for i in np.where(dis)[0]:
        ra, rb = A.iloc[i], B.iloc[i]
        vals = [None if ra[c] != rb[c] else int(ra[c]) for c in labels]
        ws.append([ra["id"], ra["slug"], ra["title"], ra["repo"], ra["description"]] + vals +
                  [ra.get("notes"), rb.get("notes")])
        r = ws.max_row
        for j, c in enumerate(labels):
            cell = ws.cell(row=r, column=6 + j)
            if ra[c] != rb[c]:
                cell.fill = yellow
                cell.comment = None
                ws.cell(row=r, column=6 + j).value = None
            else:
                cell.fill = green
    for c in ws[1]:
        c.font = Font(bold=True)
    for j in range(len(labels)):
        ws.cell(row=1, column=6 + j).alignment = Alignment(text_rotation=90)
    ws.freeze_panes = "F2"
    info = wb.create_sheet("How to use")
    info.append(["Yellow cell = you disagreed. Decide together: type 1 (applies) or 0 (does not)."])
    info.append(["Green cells = you agreed; leave them. Save the file, then run:  python 14_label_agreement.py gold"])
    info.append([f"Who said what: compare sheets '{names[0]}' and '{names[1]}' in label_sheet.xlsx (same id)."])
    out = paths.adjudication(a.round)
    if Path(out).exists() and not a.overwrite:
        out = out.replace(".xlsx", "_new.xlsx")
        print(f"\n{out.replace('_new', '')} already exists (keeping your edits); wrote {out}")
    wb.save(out)
    print(f"Wrote agreement_{a.round}.csv and {out} ({int(dis.sum())} actions to adjudicate)")


def cmd_gold(a):
    names = [x.strip() for x in a.labellers.split(",")]
    A, labels = read_sheet(names[0])
    B, _ = read_sheet(names[1])
    done = (A[labels].sum(axis=1) > 0) & (B[labels].sum(axis=1) > 0)
    A, B = A[done].set_index("id"), B[done].set_index("id")
    gold = A[labels].where(A[labels] == B[labels])               # NaN where they disagree
    for f in [paths.find(a.adjudication)] if a.adjudication else [paths.adjudication("all"), paths.adjudication("pilot")]:
        if f and Path(f).exists():
            adj = pd.read_excel(f, sheet_name="Final").set_index("id")
            for c in labels:
                if c in adj:
                    v = pd.to_numeric(adj[c], errors="coerce")
                    idx = v.dropna().index.intersection(gold.index)
                    gold.loc[idx, c] = gold.loc[idx, c].fillna(v.loc[idx])
            print(f"applied decisions from {f}")
    open_rows = gold.isna().any(axis=1)
    if open_rows.any():
        print(f"{int(open_rows.sum())} actions still have unresolved cells (excluded): "
              f"ids {gold.index[open_rows][:10].tolist()}")
    gold = gold[~open_rows].astype(int)
    out = A.loc[gold.index, ["slug", "title", "repo"]].join(gold).reset_index()
    out["labels"] = [";".join(c for c in labels if r[c]) for _, r in out.iterrows()]
    out.to_csv(paths.GOLD_LABELS, index=False)
    print(f"\nWrote gold_labels.csv: {len(out)} actions")
    print(out[labels].sum().sort_values(ascending=False).to_string())
    multi = (out[labels].sum(axis=1) > 1).mean()
    print(f"\nmulti-category actions: {multi:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labellers", default="Elma,Abdul")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("agree")
    s.add_argument("--round", choices=["pilot", "main", "all"], default="all")
    s.add_argument("--overwrite", action="store_true")
    g = sub.add_parser("gold")
    g.add_argument("--adjudication", default="")
    a = ap.parse_args()
    {"agree": cmd_agree, "gold": cmd_gold}[a.cmd](a)
