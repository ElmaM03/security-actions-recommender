"""
train_final_model.py: train the final transformer on ALL main snapshots and save it for the live recommender (recommend_code.py).

train_transformer.py and explanations.py trained a fresh model per fold and threw it away (that is right for evaluation). The
recommender needs one model to keep, so this trains on every main snapshot, with the same settings as
train_transformer.py (including the [TAB] token and the calibration shift), averaged over --seeds models.

Everything the live recommender needs to build identical inputs is saved next to the weights:
  - the repo-table columns and the mean / sd used to standardise them
  - the 20 file languages used for the per-file features
  - the size gate from build_code_sample.py (5th percentile of adopters' source lines and file count)
  - how common each category is (to say "3x more likely than a typical repo")
  - every training repo's mean file vector + labels (for "similar repos that adopted it")

Output: models/code_model/transformer_final.pt

Run:  python src/pipeline/7_code_model/train_final_model.py              # 3 seeds, about 4 minutes
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/
import paths  # noqa: E402
import code_embed  # noqa: E402
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import code_features as B  # noqa: E402   rows, labels, [TAB] table, metrics (src/lib/code_features.py)
import file_transformer as T  # noqa: E402   the train_transformer.py model and its inputs (src/lib/file_transformer.py)

BUNDLE = str(Path(paths.MODELS_CODE_DIR) / "transformer_final.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--out", default=BUNDLE)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--gate-pct", type=float, default=0.05, help="same as build_code_sample.py")
    ap.add_argument("--device", default=None)
    # the same defaults as train_transformer.py
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--file-drop", type=float, default=0.2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--intent-weight", type=float, default=0.5)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    t0 = time.time()

    cs, Y = B.load_rows(args)
    cs, have, E, dim, raw = B.build_features(cs, emb_dir)
    Y = Y[have]
    Xdf = B.tab_matrix(raw, cs)
    X = Xdf.values.astype(np.float32)
    main_idx = np.flatnonzero(cs.role == "main")
    keys = list(zip(cs.repository, cs.cutoff_commit))
    mkeys = [keys[i] for i in main_idx]

    files = T.load_files(emb_dir, mkeys)
    finds = T.file_findings(mkeys)
    lang_count = pd.Series([f.get("lang") or "" for k in mkeys for f in files[k][1]]).value_counts()
    langs = [l for l in lang_count.index if l][:20]
    mdata, n_meta = T.build_file_inputs(mkeys, files, finds, langs)
    del files, finds
    data = [None] * len(cs)
    for i, d in zip(main_idx, mdata):
        data[i] = d

    mu, sd = np.nanmean(X[main_idx], 0), np.nanstd(X[main_idx], 0)
    sd = np.where(sd > 0, sd, 1).astype(np.float32)
    tab = np.nan_to_num((X - mu) / sd).astype(np.float32)
    ctx = {"Y": Y, "data": data, "tab": tab, "own": cs.owner.values,
           "intent": np.full(len(cs), -1), "n_intent": 0}

    states = []
    for s in range(args.seeds):
        t1 = time.time()
        model = T.train_one(ctx, main_idx, B.SEED + 1000 + s, args, device, lambda m: None)
        states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
        print(f"  model {s + 1}/{args.seeds} trained in {time.time() - t1:.0f}s", flush=True)

    # size gate, exactly as in build_code_sample.py
    c17 = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    end = pd.Timestamp("2025-01-01", tz="UTC")
    if "in_period" in c17:
        ref = c17[(c17.group == "adopters") & (c17.in_period == 1)]
    else:
        ref = c17[(c17.group == "adopters") & (pd.to_datetime(c17.date, utc=True) < end)]
    gate = {"t_lines": float(ref.lines_source.quantile(args.gate_pct)),
            "t_files": float(ref.n_files.quantile(args.gate_pct))}

    bundle = {
        "states": states,
        "config": {"emb_dim": int(mdata[0][0].shape[1]), "meta_dim": int(n_meta), "tab_dim": int(X.shape[1]),
                   "n_out": int(Y.shape[1]), "d": args.d, "layers": args.layers, "p": args.dropout},
        "targets": B.TARGETS, "heads": B.HEADS, "kinds": B.KINDS, "tools": T.TOOLS,
        "tab_cols": list(Xdf.columns), "mu": mu.astype(np.float32), "sd": sd,
        "file_langs": langs, "gate": gate,
        "prevalence": Y[main_idx].mean(0).astype(np.float32),
        "ref": {"repository": cs.repository.values[main_idx].tolist(),
                "owner": cs.owner.values[main_idx].tolist(),
                "E": E[main_idx, :dim].astype(np.float16), "Y": Y[main_idx].astype(np.int8)},
        "embedder": {"model": code_embed.MODELS["codet5p"], "max_files": 256},
        "trained": {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "n_snapshots": int(len(main_idx)), "seeds": args.seeds, "args": vars(args)},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)
    print(f"\nSaved {len(states)} models trained on {len(main_idx):,} snapshots -> {args.out}")
    print(f"Gate: source lines < {gate['t_lines']:.0f} and files < {gate['t_files']:.0f} = too small to judge")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
