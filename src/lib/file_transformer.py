"""The file-level transformer of the code model (trained in train_transformer.py), shared by the later code-model steps and the live
recommender (src/lib/code_recommender.py).

  per-file inputs   load_files (embed_files.py vectors), file_findings (run_detectors.py), build_file_inputs, filter_files
  model             FileTransformer: [REPO] + [TAB] + one token per file -> torch.nn.TransformerEncoder
  training          make_batch (with file dropout), train_one (early stopping), predict

See train_transformer.py (src/pipeline/7_code_model/train_transformer.py) for the design and the settings.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupShuffleSplit

import code_features as B
import detectors
import paths

TOOLS = [t.replace("-", "_") for t in detectors.ALL_TOOLS]
N_SPECIAL_MAX = 2                                   # [REPO] and [TAB]


# --------------------------------------------------------------------------- per-file inputs
def load_files(emb_dir, keys):
    """{key: (vectors float16 [n, dim], file meta list)} from the embed_files.py shards."""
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
    """{key: {path: [n, severity-weighted n] per tool}} from run_detectors.py."""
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
def upgrade_state_dict(state):
    """Rename the weights of models saved before the switch to torch.nn.TransformerEncoder.

    The old hand-written blocks (blocks.N.att / n1 / n2 / ff.0 / ff.3) computed exactly what
    nn.TransformerEncoderLayer(norm_first=True, activation="gelu") computes, so the weights carry over
    one to one; only their names change. New-style state dicts pass through unchanged.
    """
    ren = {".att.": ".self_attn.", ".n1.": ".norm1.", ".n2.": ".norm2.", ".ff.0.": ".linear1.",
           ".ff.3.": ".linear2."}
    out = {}
    for k, v in state.items():
        if k.startswith("blocks."):
            k = "encoder.layers." + k[len("blocks."):]
            for a, b in ren.items():
                k = k.replace(a, b)
        out[k] = v
    return out


class FileTransformer(nn.Module):
    """[REPO] (+ [TAB]) + one token per file -> pre-norm transformer encoder -> heads on the [REPO] token.

    The encoder is PyTorch's built-in nn.TransformerEncoder (pre-norm, GELU, multi-head self-attention
    with a key-padding mask for repos with fewer files).
    """

    def __init__(self, emb_dim, meta_dim, tab_dim, n_out, n_intent, d=128, heads=4, layers=2, ff=256, p=0.1):
        super().__init__()
        self.file_in = nn.Sequential(nn.Linear(emb_dim + meta_dim, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.repo = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.tab_in = nn.Sequential(nn.Linear(tab_dim, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)) \
            if tab_dim else None
        # nn.TransformerEncoder deep-copies one layer, so every layer would start from the same weights.
        # Initialise each layer on its own instead (same random-number order as the original hand-written
        # blocks, so a given seed still gives the same model and the reported results reproduce exactly).
        own = [nn.TransformerEncoderLayer(d, heads, dim_feedforward=ff, dropout=p, activation="gelu",
                                          batch_first=True, norm_first=True) for _ in range(layers)]
        self.encoder = nn.TransformerEncoder(own[0], layers, enable_nested_tensor=False)
        self.encoder.layers = nn.ModuleList(own)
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

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return super().load_state_dict(upgrade_state_dict(state_dict), strict=strict, assign=assign)

    def forward(self, emb, meta, pad, tab=None, need_weights=False):
        """Logits [b, n_out], intent logits (or None) and, with need_weights, the last layer's
        attention [b, tokens, tokens] averaged over heads (None otherwise)."""
        b = emb.shape[0]
        toks = [self.repo.expand(b, -1, -1)]
        if self.tab_in is not None:
            toks.append(self.tab_in(tab).unsqueeze(1))
        x = torch.cat(toks + [self.file_in(torch.cat([emb, meta], -1))], 1)
        pad = torch.cat([torch.zeros(b, len(toks), dtype=torch.bool, device=pad.device), pad], 1)
        w = None
        if need_weights:
            # the built-in layers do not return attention weights: run the layers one by one and
            # read the last layer's self-attention on the same (normalised) input it sees
            layers = self.encoder.layers
            for layer in layers[:-1]:
                x = layer(x, src_key_padding_mask=pad)
            h = layers[-1].norm1(x)
            _, w = layers[-1].self_attn(h, h, h, key_padding_mask=pad, need_weights=True)
            x = layers[-1](x, src_key_padding_mask=pad)
        else:
            x = self.encoder(x, src_key_padding_mask=pad)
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
    """Train on rows tr (owner-grouped 10% held out for early stopping); returns the best model.

    Optional, for --with-deps: ctx["extra"] = rows added to training only (never to the validation part),
    ctx["weights"] = per-row, per-target loss weights (0 = this target does not count for this row).
    Without them the code path is the original one."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Y, data, tab, own, intent = ctx["Y"], ctx["data"], ctx["tab"], ctx["own"], ctx["intent"]
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, groups=own[tr]))
    fit, val = tr[a], tr[b]
    Wr = ctx.get("weights")
    if ctx.get("extra") is not None and len(ctx["extra"]):
        fit = np.concatenate([fit, ctx["extra"]])
    if Wr is None:
        pos = Y[fit].sum(0)
        neg = len(fit) - pos
    else:                                   # count only the rows where a target counts
        m = Wr[fit] > 0
        pos = (Y[fit] * m).sum(0)
        neg = m.sum(0) - pos
    pw = torch.tensor(np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1, 10), dtype=torch.float32,
                      device=device)
    d0 = next(d for d in data if d is not None)          # rows outside the main set have no tokens
    model = FileTransformer(d0[0].shape[1], d0[1].shape[1], 0 if tab is None else tab.shape[1],
                            Y.shape[1], ctx["n_intent"], d=args.d, layers=args.layers, p=args.dropout).to(device)
    model.logit_shift.copy_(torch.log(pw))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    bce = nn.BCEWithLogitsLoss(pos_weight=pw)
    bce_each = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    Wt = None if Wr is None else torch.tensor(Wr, dtype=torch.float32)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    Yt = torch.tensor(Y, dtype=torch.float32)
    It = torch.tensor(intent, dtype=torch.long)

    def loss_on(rows, train):
        e, m, p, t, _ = make_batch(rows, data, tab, device, args.file_drop if train else 0.0, rng)
        out, out_i, _ = model(e, m, p, t)
        if Wt is None:
            loss = bce(out, Yt[rows].to(device))
        else:
            w = Wt[rows].to(device)
            loss = (bce_each(out, Yt[rows].to(device)) * w).sum() / w.sum().clamp(min=1e-6)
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
