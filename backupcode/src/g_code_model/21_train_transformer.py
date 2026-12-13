"""
Step 21: hierarchical transformer over the files of a snapshot.

Step 20 showed that averaging all file vectors into one loses detail: gbm_all was barely better than
gbm_tab (findings + structure only). This model keeps every file separate and lets attention decide
which files matter for which category.

Input per snapshot (the same rows, labels and folds as step 20, so the numbers compare directly):
  one token per selected file (<= 256, step 19):
      CodeT5+ vector (256)  +  kind, tier, language (one-hot)  +  log lines, depth, chunks
      +  step 18 findings IN THAT FILE (count and severity per tool)
  [TAB]  token: step 20's repo-level table (structure + all findings), standardised   (--no-tab drops it)
  [REPO] token: learned; its final state feeds the heads
Model : file MLP -> 2 pre-norm transformer blocks (d=128, 4 heads) -> heads on [REPO]
          adoption + 8 categories (multi-label, BCE with sqrt pos_weight)
          intent (optional, --intent-labels CSV with repository,intent; unlabeled rows are ignored)
Train : AdamW (lr 1e-4, weight decay 0.05, dropout 0.2), file dropout (20% of files hidden per step), early stopping on an owner-grouped 10%
        validation part of the training fold. --seeds N averages N models per fold.
        Defaults were picked on that validation loss (fold 1), never on test scores: with lr 3e-4 and
        dropout 0.1 the model overfit after 2 epochs (best val 0.556); these settings reach 0.548.
Splits: step 20's owner 5-fold and temporal split (identical folds), Cardoen rows only (step 20
        showed the dependents do not help).

Output (results/code_model/transformer[_<tag>]/):
  overall.csv          split, model, metric, value, ci_low, ci_high     (same format as step 20)
  per_category.csv     split, model, target, n_pos, roc_auc, pr_auc
  oof.csv.gz           owner-split out-of-fold scores
  vs_baselines.csv     paired bootstrap: transformer minus gbm_all / gbm_tab (owner split, same repos)
  top_files.csv.gz     per test snapshot: the 5 files the [REPO] token attended to most
                       (a first explanation; step 22 checks them by removing the file)

Run:  python src/g_code_model/21_train_transformer.py --max-folds 1 --epochs 3     # quick test
      python src/g_code_model/21_train_transformer.py                              # owner + temporal
      python src/g_code_model/21_train_transformer.py --no-tab --tag files_only    # ablation
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[1]))   # src/ (paths.py, code_embed.py, detectors.py)
import paths  # noqa: E402
import code_embed  # noqa: E402
import detectors  # noqa: E402
import argparse
import importlib.util
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

# step 20 is reused for rows, labels, the tab table, folds and metrics (its file name starts with a digit)
_spec = importlib.util.spec_from_file_location("baselines20", _Path(__file__).with_name("20_baselines.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

TOOLS = [t.replace("-", "_") for t in detectors.ALL_TOOLS]
N_SPECIAL_MAX = 2                                   # [REPO] and [TAB]


# --------------------------------------------------------------------------- per-file inputs
def load_files(emb_dir, keys):
    """{key: (vectors float16 [n, dim], file meta list)} from the step 19 shards."""
    want, out = set(keys), {}
    for j in sorted(Path(emb_dir).glob("shard_*.json")):
        npz = j.with_suffix(".npz")
        if not npz.exists():
            continue
        V = None
        for e in json.loads(j.read_text()):
            k = (e["repository"], e["cutoff_commit"])
            if k not in want or k in out:
                continue
            if V is None:
                V = np.load(npz)["vectors"]
            out[k] = (V[e["start"]:e["end"]].copy(), e["files"])
    return out


def file_findings(keys):
    """{key: {path: [n, severity-weighted n] per tool}} from step 18."""
    want, out = set(keys), {}
    with open(paths.DETECTOR_FINDINGS) as fh:
        for line in fh:
            r = json.loads(line)
            k = (r["repository"], r["cutoff_commit"])
            if k not in want:
                continue
            d = {}
            for f in r["findings"]:
                v = d.setdefault(f["path"], np.zeros(2 * len(TOOLS), np.float32))
                i = TOOLS.index(f["tool"].replace("-", "_"))
                v[2 * i] += 1
                v[2 * i + 1] += {"high": 1.0, "medium": 0.5}.get(f["severity"], 0.0)
            out[k] = d                                       # last line wins (reruns)
    return out


def build_file_inputs(keys, files, finds, langs):
    """Per snapshot: (emb float16 [n, dim], meta float32 [n, F], paths)."""
    kinds = {k: i for i, k in enumerate(B.KINDS)}
    lang_i = {l: i for i, l in enumerate(langs)}
    n_meta = len(kinds) + 4 + len(langs) + 1 + 3 + 2 * len(TOOLS)
    data = []
    for k in keys:
        V, meta = files[k]
        fd = finds.get(k, {})
        M = np.zeros((len(meta), n_meta), np.float32)
        for r, f in enumerate(meta):
            c = 0
            if f["kind"] in kinds:
                M[r, c + kinds[f["kind"]]] = 1
            c += len(kinds)
            M[r, c + min(int(f.get("tier", 3)), 3)] = 1
            c += 4
            M[r, c + lang_i.get(f.get("lang") or "", len(langs))] = 1
            c += len(langs) + 1
            M[r, c:c + 3] = [np.log1p(f.get("lines") or 0) / 10, (f.get("depth") or 0) / 10,
                             (f.get("n_chunks") or 1) / 4]
            c += 3
            if f["path"] in fd:
                M[r, c:] = np.log1p(fd[f["path"]])
        data.append((V, M, [f["path"] for f in meta]))
    return data, n_meta


def tab_group(col):
    """[TAB] column -> structure (file counts, lines, depth), lang (top-language one-hot) or scanners."""
    if col.startswith("lang_"):
        return "lang"
    if col.startswith(("n_", "lines_")) or col in ("max_depth",):
        return "structure"
    return "scanners"


def filter_files(files, kinds=None, content_kinds=None):
    """Feature ablation. kinds: keep only these file kinds (a repo with none gets one empty placeholder
    token). content_kinds: zero the CodeT5+ vector of every other kind, so those tokens only carry
    name-level inputs (kind, tier, language, size, depth)."""
    keep = set(kinds.split(",")) if kinds else None
    content = set(content_kinds.split(",")) if content_kinds else None
    out = {}
    for k, (V, meta) in files.items():
        if keep is not None:
            idx = [i for i, f in enumerate(meta) if f["kind"] in keep]
            if idx:
                V, meta = V[idx], [meta[i] for i in idx]
            else:
                V = np.zeros((1, V.shape[1]), V.dtype)
                meta = [{"path": "(none)", "kind": "none", "tier": 3, "lang": "", "lines": 0, "depth": 0,
                         "n_chunks": 0}]
        if content is not None:
            V = V.copy()
            V[[f["kind"] not in content for f in meta]] = 0
        out[k] = (V, meta)
    return out


# --------------------------------------------------------------------------- model
class Block(nn.Module):
    """Pre-norm transformer block that can return its attention weights (for explanations)."""

    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, pad, need_weights=False):
        h = self.n1(x)
        a, w = self.att(h, h, h, key_padding_mask=pad, need_weights=need_weights)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.n2(x)))
        return x, w


class FileTransformer(nn.Module):
    def __init__(self, emb_dim, meta_dim, tab_dim, n_out, n_intent, d=128, heads=4, layers=2, ff=256, p=0.1):
        super().__init__()
        self.file_in = nn.Sequential(nn.Linear(emb_dim + meta_dim, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.repo = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.tab_in = nn.Sequential(nn.Linear(tab_dim, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)) \
            if tab_dim else None
        self.blocks = nn.ModuleList(Block(d, heads, ff, p) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_out)
        self.intent = nn.Linear(d, n_intent) if n_intent else None
        # log(pos_weight) per target, set after training. Training with pos_weight w shifts the logits
        # up by log(w); subtracting it gives calibrated probabilities, so categories can be ranked
        # against each other (per-category AUC is unchanged: the shift is the same for every repo)
        self.register_buffer("logit_shift", torch.zeros(n_out))

    @property
    def n_special(self):
        return 1 + (self.tab_in is not None)

    def forward(self, emb, meta, pad, tab=None, need_weights=False):
        b = emb.shape[0]
        toks = [self.repo.expand(b, -1, -1)]
        if self.tab_in is not None:
            toks.append(self.tab_in(tab).unsqueeze(1))
        x = torch.cat(toks + [self.file_in(torch.cat([emb, meta], -1))], 1)
        pad = torch.cat([torch.zeros(b, len(toks), dtype=torch.bool, device=pad.device), pad], 1)
        w = None
        for blk in self.blocks:
            x, w = blk(x, pad, need_weights)
        r = self.norm(x[:, 0])
        return self.head(r), (self.intent(r) if self.intent is not None else None), w


def make_batch(rows, data, tab, device, file_drop=0.0, rng=None):
    sel = []
    for i in rows:
        n = len(data[i][0])
        keep = np.arange(n)
        if file_drop > 0 and n > 1:
            keep = keep[rng.random(n) >= file_drop]
            if len(keep) == 0:
                keep = np.array([rng.integers(n)])
        sel.append(keep)
    L = max(len(s) for s in sel)
    dim, F = data[rows[0]][0].shape[1], data[rows[0]][1].shape[1]
    emb = np.zeros((len(rows), L, dim), np.float32)
    meta = np.zeros((len(rows), L, F), np.float32)
    pad = np.ones((len(rows), L), bool)
    for b, (i, s) in enumerate(zip(rows, sel)):
        emb[b, :len(s)] = data[i][0][s]
        meta[b, :len(s)] = data[i][1][s]
        pad[b, :len(s)] = False
    t = torch.from_numpy(tab[rows]).to(device) if tab is not None else None
    return (torch.from_numpy(emb).to(device), torch.from_numpy(meta).to(device),
            torch.from_numpy(pad).to(device), t, sel)


# --------------------------------------------------------------------------- training
def train_one(ctx, tr, seed, args, device, log):
    """Train on rows tr (owner-grouped 10% held out for early stopping); returns the best model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Y, data, tab, own, intent = ctx["Y"], ctx["data"], ctx["tab"], ctx["own"], ctx["intent"]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, groups=own[tr]))
    fit, val = tr[a], tr[b]
    pos = Y[fit].sum(0)
    pw = torch.tensor(np.clip(np.sqrt((len(fit) - pos) / np.maximum(pos, 1)), 1, 10), dtype=torch.float32,
                      device=device)
    d0 = next(d for d in data if d is not None)          # rows outside the main set have no tokens
    model = FileTransformer(d0[0].shape[1], d0[1].shape[1], 0 if tab is None else tab.shape[1],
                            Y.shape[1], ctx["n_intent"], d=args.d, layers=args.layers, p=args.dropout).to(device)
    model.logit_shift.copy_(torch.log(pw))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    Yt = torch.tensor(Y, dtype=torch.float32)
    It = torch.tensor(intent, dtype=torch.long)

    def loss_on(rows, train):
        e, m, p, t, _ = make_batch(rows, data, tab, device, args.file_drop if train else 0.0, rng)
        out, out_i, _ = model(e, m, p, t)
        loss = bce(out, Yt[rows].to(device))
        if out_i is not None and (It[rows] >= 0).any():
            loss = loss + args.intent_weight * ce(out_i, It[rows].to(device))
        return loss

    best, best_state, bad = np.inf, None, 0
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(fit)
        tot = 0.0
        for s in range(0, len(order), args.batch):
            opt.zero_grad()
            loss = loss_on(order[s:s + args.batch], True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(order[s:s + args.batch])
        model.eval()
        with torch.no_grad():
            vl = sum(loss_on(val[s:s + 64], False).item() * len(val[s:s + 64])
                     for s in range(0, len(val), 64)) / len(val)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"      epoch {ep + 1:2d}  train {tot / len(fit):.4f}  val {vl:.4f}" + ("  *" if bad == 0 else ""))
        if bad >= args.patience:
            break
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def predict(model, rows, ctx, device):
    """Probabilities [len(rows), n_targets] and, per row, the [REPO] token's attention over its files."""
    data, tab = ctx["data"], ctx["tab"]
    probs, att = [], []
    for s in range(0, len(rows), 64):
        r = rows[s:s + 64]
        e, m, p, t, sel = make_batch(r, data, tab, device)
        out, _, w = model(e, m, p, t, need_weights=True)
        probs.append(torch.sigmoid(out - model.logit_shift).cpu().numpy())
        w = w[:, 0, model.n_special:].cpu().numpy()           # [REPO] -> files, averaged over heads
        for b, ss in enumerate(sel):
            att.append(w[b, :len(ss)])
    return np.concatenate(probs), att


# --------------------------------------------------------------------------- comparison with step 20
def paired_vs_baselines(oof_t, n_boot=300):
    f = Path(paths.code_result("baselines")) / "oof.csv.gz"
    if not f.exists():
        return pd.DataFrame()
    b = pd.read_csv(f, dtype={"cutoff_commit": str})
    b = b[(b.setting == "main") & b.model.isin(["gbm_all", "gbm_tab", "popularity"])]
    b = b.pivot_table(index=["repository", "cutoff_commit", "target"], columns="model", values="score")
    t = oof_t.set_index(["repository", "cutoff_commit", "target"])[["y", "score"]].rename(columns={"score": "transformer"})
    w = t.join(b, how="inner").reset_index()
    keys = w[["repository", "cutoff_commit"]].drop_duplicates().reset_index(drop=True)
    w = w.set_index(["repository", "cutoff_commit"])
    rng = np.random.default_rng(B.SEED)

    def stats(df):
        res = {}
        for m in ("transformer", "gbm_all", "gbm_tab"):
            a = df[df.target == "adoption"]
            res[("adopt_roc_auc", m)] = roc_auc_score(a.y, a[m])
            aucs = [roc_auc_score(g.y, g[m]) for _, g in df[df.target.isin(B.CORE)].groupby("target")
                    if 0 < g.y.sum() < len(g)]
            res[("core_macro_roc_auc", m)] = np.mean(aucs)
        return res

    full = stats(w.reset_index())
    draws = defaultdict(list)
    for _ in range(n_boot):
        s = keys.iloc[rng.integers(0, len(keys), len(keys))]
        st = stats(w.loc[pd.MultiIndex.from_frame(s)].reset_index())
        for metric in ("adopt_roc_auc", "core_macro_roc_auc"):
            for m in ("gbm_all", "gbm_tab"):
                draws[(metric, m)].append(st[(metric, "transformer")] - st[(metric, m)])
    rows = []
    for (metric, m), v in draws.items():
        rows.append({"metric": metric, "vs": m, "transformer": full[(metric, "transformer")],
                     "baseline": full[(metric, m)], "diff": full[(metric, "transformer")] - full[(metric, m)],
                     "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=paths.REPO_CATEGORY_MATRIX_SETFIT)
    ap.add_argument("--emb-dir", default=None)
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. files_only")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-tab", action="store_true", help="files only, without the [TAB] token")
    ap.add_argument("--kinds", default=None,
                    help="feature ablation: keep only file tokens of these kinds, e.g. readme or readme,manifest")
    ap.add_argument("--content-kinds", default=None,
                    help="feature ablation: keep the CodeT5+ vector only for these kinds; other files keep their "
                         "name-level inputs (kind, language, size, depth) but no content")
    ap.add_argument("--tab-groups", default=None,
                    help="feature ablation: [TAB] columns to keep, any of structure,lang,scanners (default all)")
    ap.add_argument("--drop-early-days", type=int, default=None,
                    help="sensitivity: drop adopters whose snapshot is 0..N days after the repo was created")
    ap.add_argument("--max-files", type=int, default=None,
                    help="use only the first N files per repo (tests smaller caps than step 19's 256)")
    ap.add_argument("--no-file-findings", action="store_true", help="drop per-file findings from file tokens")
    ap.add_argument("--intent-labels", default=None, help="CSV with repository,intent (optional)")
    ap.add_argument("--splits", default="owner,temporal")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-folds", type=int, default=None, help="only the first N owner folds (testing)")
    ap.add_argument("--seeds", type=int, default=1, help="models per fold, averaged")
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
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    ap.add_argument("--no-ci", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="don't print every epoch")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    emb_dir = args.emb_dir or code_embed.out_dir_for("codet5p", 256)
    out_dir = Path(args.out_dir or paths.code_result("transformer" + (f"_{args.tag}" if args.tag else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    log = (lambda s: None) if args.quiet else (lambda s: print(s, flush=True))
    t_start = time.time()

    # rows, labels and the tab table exactly as in step 20 (so the folds are identical)
    cs, Y = B.load_rows(args)
    cs, have, _E, _dim, raw = B.build_features(cs, emb_dir)
    Y = Y[have]
    Xdf = B.tab_matrix(raw, cs)
    if args.tab_groups:
        want_g = {g.strip() for g in args.tab_groups.split(",")}
        Xdf = Xdf[[c for c in Xdf.columns if tab_group(c) in want_g]]
        print(f"[TAB] groups {sorted(want_g)}: {Xdf.shape[1]} columns")
    X = Xdf.values.astype(np.float32)
    main_idx = np.flatnonzero(cs.role == "main")
    if args.drop_early_days is not None:
        age = {}
        with open(paths.REPO_FEATURES) as fh:
            for line in fh:
                d = json.loads(line)
                age[d["repository"]] = d.get("f_age_days_at_snapshot")
        a = pd.to_numeric(cs.repository.map(age), errors="coerce").values
        early = (Y[:, 0] == 1) & (a >= 0) & (a <= args.drop_early_days)
        print(f"dropping {int(early[main_idx].sum())} adopters snapshotted 0-{args.drop_early_days} days after creation")
        main_idx = main_idx[~early[main_idx]]
    keys = list(zip(cs.repository, cs.cutoff_commit))
    own = cs.owner.values
    date = pd.to_datetime(cs.snapshot_date, utc=True)
    date_num = (date.dt.year + date.dt.dayofyear / 366).values.astype(float)

    # per-file tokens for the main rows (other rows get empty placeholders; never used)
    t0 = time.time()
    mkeys = [keys[i] for i in main_idx]
    files = load_files(emb_dir, mkeys)
    if args.max_files:          # files are stored in priority order, so the first k = what a cap of k keeps
        files = {k: (V[:args.max_files], meta[:args.max_files]) for k, (V, meta) in files.items()}
    if args.kinds or args.content_kinds:
        files = filter_files(files, args.kinds, args.content_kinds)
    finds = {} if args.no_file_findings else file_findings(mkeys)
    lang_count = pd.Series([f.get("lang") or "" for k in mkeys for f in files[k][1]]).value_counts()
    langs = [l for l in lang_count.index if l][:20]
    mdata, n_meta = build_file_inputs(mkeys, files, finds, langs)
    del files
    data = [None] * len(cs)
    for i, d in zip(main_idx, mdata):
        data[i] = d
    print(f"file tokens: {len(main_idx):,} snapshots, {sum(len(d[0]) for d in mdata):,} files, "
          f"{mdata[0][0].shape[1]} + {n_meta} inputs per file ({time.time() - t0:.0f}s); device {device}")

    intent = np.full(len(cs), -1)
    classes = []
    if args.intent_labels:
        il = pd.read_csv(args.intent_labels).dropna(subset=["intent"]).drop_duplicates("repository")
        classes = sorted(il.intent.unique())
        m = dict(zip(il.repository, il.intent.map({c: i for i, c in enumerate(classes)})))
        intent = np.array([m.get(r, -1) for r in cs.repository])
        print(f"intent labels: {int((intent[main_idx] >= 0).sum())} main rows, classes {classes}")

    # same folds as step 20
    sgk = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=B.SEED)
    splits = {}
    wanted = [s.strip() for s in args.splits.split(",")]
    if "owner" in wanted:
        folds = [(main_idx[a], main_idx[b]) for a, b in sgk.split(main_idx, Y[main_idx, 0], own[main_idx])]
        splits["owner"] = folds[:args.max_folds] if args.max_folds else folds
    if "temporal" in wanted and not args.max_folds:
        thr = np.quantile(date_num[main_idx], 0.8)
        te = main_idx[date_num[main_idx] >= thr]
        tr = main_idx[(date_num[main_idx] < thr) & ~np.isin(own[main_idx], own[te])]
        splits["temporal"] = [(tr, te)]

    rows_all, rows_cat, oof_rows, top_rows = [], [], [], []
    for split, folds in splits.items():
        S = np.full((len(cs), Y.shape[1]), np.nan)
        test_all = []
        for f, (tr, te) in enumerate(folds, 1):
            t0 = time.time()
            # standardise the tab table on the training rows only
            if args.no_tab:
                tab = None
            else:
                mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0)
                tab = np.nan_to_num((X - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
            ctx = {"Y": Y, "data": data, "tab": tab, "own": own, "intent": intent, "n_intent": len(classes)}
            probs, att = 0, None
            for s in range(args.seeds):
                log(f"  [{split}] fold {f}/{len(folds)}  seed {s + 1}/{args.seeds}  (train {len(tr):,}, test {len(te):,})")
                model = train_one(ctx, tr, B.SEED + 100 * f + s, args, device, log)
                p, a = predict(model, te, ctx, device)
                probs = probs + p / args.seeds
                att = a if att is None else [x + y for x, y in zip(att, a)]
            S[te] = probs
            test_all.append(te)
            for i, a in zip(te, att):
                paths_i = data[i][2]
                top = np.argsort(-a)[:5]
                top_rows.append({"split": split, "repository": cs.repository[i], "cutoff_commit": cs.cutoff_commit[i],
                                 "top_files": json.dumps([[paths_i[j], round(float(a[j] / args.seeds), 4)] for j in top])})
            fold_auc = B._auc(Y[te, 0], S[te, 0], roc_auc_score)
            print(f"  [{split}] fold {f}/{len(folds)} done in {time.time() - t0:.0f}s  "
                  f"(adoption AUC this fold {fold_auc:.3f})", flush=True)

        te = np.concatenate(test_all)
        pop = Y[main_idx, 1:].mean(0)
        res = B.overall(S[te], Y[te], pop)
        ci = B.bootstrap(S[te], Y[te], pop) if (split == "owner" and not args.no_ci) else {}
        for k, v in res.items():
            lo, hi = ci.get(k, (np.nan, np.nan))
            rows_all.append({"split": split, "model": "transformer", "metric": k, "value": v,
                             "ci_low": lo, "ci_high": hi})
        for j, t in enumerate(B.TARGETS):
            y = Y[te, j]
            rows_cat.append({"split": split, "model": "transformer", "target": t, "n_pos": int(y.sum()),
                             "roc_auc": B._auc(y, S[te, j], roc_auc_score),
                             "pr_auc": B._auc(y, S[te, j], B.average_precision_score)})
            if split == "owner":
                oof_rows.append(pd.DataFrame({"repository": cs.repository.values[te],
                                              "cutoff_commit": cs.cutoff_commit.values[te], "model": "transformer",
                                              "target": t, "y": Y[te, j], "score": S[te, j]}))

    ov = pd.DataFrame(rows_all)
    ov.to_csv(out_dir / "overall.csv", index=False)
    pc = pd.DataFrame(rows_cat)
    pc.to_csv(out_dir / "per_category.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out_dir / "top_files.csv.gz", index=False)
    with open(out_dir / "run_config.json", "w") as fh:
        json.dump({**vars(args), "device": device, "langs": langs, "intent_classes": classes}, fh, indent=1)

    # side by side with step 20 (same rows and folds)
    base = Path(paths.code_result("baselines")) / "overall.csv"
    cols = ["adopt_roc_auc", "core_macro_roc_auc", "mrr", "hit@1", "hit@3", "recall@3"]
    for split in splits:
        t = ov[ov.split == split].pivot(index="model", columns="metric", values="value")
        if base.exists() and not args.max_folds:
            b = pd.read_csv(base)
            b = b[(b.setting == "main") & (b.split == split) & b.model.isin(["popularity", "gbm_tab", "gbm_all"])]
            t = pd.concat([b.pivot(index="model", columns="metric", values="value"), t])
        print(f"\n== {split}" + ("  (partial: only some folds)" if args.max_folds else ""))
        print(t[cols].round(3).to_string())
    print("\n== per-category ROC-AUC (transformer)")
    print(pc.pivot(index="split", columns="target", values="roc_auc")[B.TARGETS].round(3).to_string())

    if "owner" in splits and not args.max_folds:
        oof = pd.concat(oof_rows)
        oof.to_csv(out_dir / "oof.csv.gz", index=False)
        vs = paired_vs_baselines(oof)
        if len(vs):
            vs.to_csv(out_dir / "vs_baselines.csv", index=False)
            print("\n== transformer minus baseline (owner split, same repos; 95% CI)")
            print(vs.round(3).to_string(index=False))
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
