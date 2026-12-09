"""Pick the files of a snapshot that matter, and turn each one into a vector with a frozen code encoder.

Shared by g_code_model/19_embed_files.py (local test runs) and 19_embed_modal.py (GPU runs on
Modal), so both produce exactly the same output.

1) select_files(): at most --max-files files per repo (default 256), in this order
     tier 0  security-relevant structure: workflows, manifests, Dockerfiles/compose, IaC, other CI,
             security configs, build files, the root README
     tier 1  source code (not vendored/binary/huge/minified), spread over top-level folders,
             entry points (main, app, server, routes, api, auth, ...) first, then larger files
     tier 2  config files and up to 4 lockfiles
     tier 3  up to 16 tests and 16 docs
   Inside a tier, files closer to the repo root come first.

2) Embedder: each file's text, prefixed with its path ("path: api/routes.py"), is split into windows
   of 512 tokens (at most --max-chunks per file); the window vectors are averaged, weighted by length.
   Default model: Salesforce/codet5p-110m-embedding (256-dim, L2-normalised, made for embeddings).
   Alternative: microsoft/unixcoder-base (768-dim, mean pooling).

3) process_snapshot(): fetch (snapshot.py) -> select -> read -> embed -> delete the code.
   Returns float16 vectors [n_files, dim] plus one metadata dict per file.
"""
import os
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

import snapshot

MODELS = {
    "codet5p": "Salesforce/codet5p-110m-embedding",
    "unixcoder": "microsoft/unixcoder-base",
}
# Exact model versions (Hugging Face commit). Pinned so every run, local or Modal, uses the same weights
# and the same model code (codet5p runs its own 53-line model file via trust_remote_code; checked).
REVISIONS = {
    "Salesforce/codet5p-110m-embedding": "d9f3a534af4252f04b10cd9f78e05037542d10f6",
    "microsoft/unixcoder-base": "5604afdc964f6c53782a6813140ade5216b99006",
}
TIER0 = {"workflow", "manifest", "container", "iac", "other_ci", "security_config", "build"}
ENTRY = re.compile(r"(^|/)(main|app|server|index|cli|__main__|wsgi|asgi|manage|routes?|urls|views|api|"
                   r"handlers?|controllers?|auth\w*|login|security|crypto|config|settings|middleware|"
                   r"models?|db|database|upload|admin)\.[a-z]+$", re.I)


def _depth(path):
    return path.count("/")


def select_files(files, max_files=256):
    """files: step-17 file dicts. Returns the chosen ones (in order) with an added 'tier'."""
    ok = [f for f in files if not f["large"] and not f["binary"] and f["kind"] not in ("symlink", "binary")
          and not f["vendored"] and (f["size"] or 0) > 0]
    by_kind = defaultdict(list)
    for f in ok:
        by_kind[f["kind"]].append(f)
    for v in by_kind.values():
        v.sort(key=lambda f: (_depth(f["path"]), f["path"]))

    chosen = []

    def take(items, tier, cap=None):
        for f in items[:cap] if cap else items:
            if len(chosen) >= max_files:
                return
            chosen.append({**f, "tier": tier})

    # tier 0: structure; root README first
    readmes = by_kind.get("readme", [])
    take(readmes[:1], 0)
    take(sorted([f for k in TIER0 for f in by_kind.get(k, [])],
                key=lambda f: (_depth(f["path"]), f["path"])), 0)

    # tier 1: source, round-robin over top-level folders so one huge folder can't take every slot
    src = [f for f in by_kind.get("source", []) if not _minified(f)]
    groups = defaultdict(list)
    for f in src:
        top = f["path"].split("/", 1)[0] if "/" in f["path"] else "."
        groups[top].append(f)
    for g in groups.values():
        g.sort(key=lambda f: (not ENTRY.search(f["path"]), _depth(f["path"]), -(f["lines"] or 0)))
    queues = sorted(groups.values(), key=len, reverse=True)
    i = 0
    while any(queues) and len(chosen) < max_files:
        q = queues[i % len(queues)]
        if q:
            take([q.pop(0)], 1)
        i += 1

    # tier 2/3: config, a few lockfiles, a few tests and docs
    take(by_kind.get("config", []), 2, 32)
    take(by_kind.get("lockfile", []), 2, 4)
    take(by_kind.get("test", []), 3, 16)
    take(readmes[1:] + by_kind.get("docs", []), 3, 16)
    return chosen


def _minified(f):
    """Generated/minified code: very long average line length."""
    return (f["lines"] or 0) > 0 and (f["size"] or 0) / f["lines"] > 300


class Embedder:
    def __init__(self, model="codet5p", device=None, max_chunks=4, batch_size=32):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.name = MODELS.get(model, model)
        self.kind = "codet5p" if "codet5p" in self.name else "mean"
        if device is None:
            device = "cuda" if torch.cuda.is_available() else \
                "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        rev = REVISIONS.get(self.name)
        self.tok = AutoTokenizer.from_pretrained(self.name, revision=rev, trust_remote_code=True)
        self.tok.model_max_length = 10 ** 9          # we cut 512-token windows ourselves; silence the warning
        self.model = AutoModel.from_pretrained(self.name, revision=rev, trust_remote_code=True).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.max_len = 512
        self.max_chunks = max_chunks
        self.batch_size = batch_size
        with torch.no_grad():
            self.dim = int(self._encode([[self.tok.cls_token_id or 0]])[0].shape[-1])

    def _encode(self, id_lists):
        """id_lists: list of token-id lists (each <= max_len). Returns float32 [n, dim]."""
        torch = self.torch
        pad = self.tok.pad_token_id or 0
        n = max(len(x) for x in id_lists)
        ids = torch.full((len(id_lists), n), pad, dtype=torch.long)
        mask = torch.zeros((len(id_lists), n), dtype=torch.long)
        for i, x in enumerate(id_lists):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        if self.kind == "codet5p":
            out = self.model(input_ids=ids, attention_mask=mask)            # already L2-normalised
            vec = out if isinstance(out, torch.Tensor) else out[0]
        else:
            h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            vec = (h * m).sum(1) / m.sum(1).clamp(min=1)
            vec = torch.nn.functional.normalize(vec, dim=-1)
        return vec.float().cpu().numpy()

    def chunks(self, path, text):
        """Token windows for one file (path prefix + text), each <= 512 tokens incl. special tokens."""
        body = self.max_len - 2
        text = text[: self.max_chunks * body * 8]              # don't tokenise megabytes we'd drop anyway
        ids = self.tok.encode(f"path: {path}\n{text}", add_special_tokens=False)
        wins = [ids[i:i + body] for i in range(0, max(len(ids), 1), body)][: self.max_chunks]
        bos = self.tok.cls_token_id if self.tok.cls_token_id is not None else self.tok.bos_token_id
        eos = self.tok.sep_token_id if self.tok.sep_token_id is not None else self.tok.eos_token_id
        return [[t for t in (bos,) if t is not None] + w + [t for t in (eos,) if t is not None] for w in wins]

    def embed_texts(self, items):
        """items: list of (path, text). Returns float32 [len(items), dim] and chunks per file."""
        torch = self.torch
        all_chunks, owner = [], []
        for i, (path, text) in enumerate(items):
            for c in self.chunks(path, text):
                all_chunks.append(c)
                owner.append(i)
        order = sorted(range(len(all_chunks)), key=lambda k: len(all_chunks[k]))   # less padding
        vecs = np.zeros((len(all_chunks), self.dim), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                vecs[idx] = self._encode([all_chunks[k] for k in idx])
        out = np.zeros((len(items), self.dim), dtype=np.float32)
        weight = np.zeros(len(items), dtype=np.float32)
        n_chunks = [0] * len(items)
        for k, i in enumerate(owner):
            w = len(all_chunks[k])
            out[i] += w * vecs[k]
            weight[i] += w
            n_chunks[i] += 1
        out /= np.maximum(weight, 1)[:, None]
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
        return out, n_chunks


def process_snapshot(repo, cutoff_commit, embedder, max_files=256, timeout=600):
    """Fetch, select, embed. Returns (vectors float16 [n, dim], meta list, info) or raises SnapshotError."""
    tmp = tempfile.mkdtemp(prefix="emb_")
    try:
        root = Path(tmp).resolve() / "repo"
        info, files = snapshot.fetch_snapshot(repo, cutoff_commit, timeout=timeout, keep_dir=root)
        chosen = select_files(files, max_files)
        items, meta = [], []
        for f in chosen:
            p = root.joinpath(*PurePosixPath(f["path"]).parts)
            try:
                text = p.read_bytes().decode("utf-8", "replace")
            except OSError:
                continue
            items.append((f["path"], text))
            meta.append({"path": f["path"], "kind": f["kind"], "lang": f["lang"], "lines": f["lines"],
                         "depth": _depth(f["path"]), "tier": f["tier"]})
        if not items:
            raise snapshot.SnapshotError("no_text_files", "nothing left after selection")
        vecs, n_chunks = embedder.embed_texts(items)
        for m, n in zip(meta, n_chunks):
            m["n_chunks"] = n
        info = {**info, "n_files_total": len(files), "n_selected": len(items)}
        return vecs.astype(np.float16), meta, info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def pack_shard(results):
    """results: list of dicts {repository, cutoff_commit, vectors, meta, info} ->
    (npz bytes, index list). The npz holds all vectors stacked; index rows say which rows are whose."""
    import io
    import json
    vecs, index, start = [], [], 0
    for r in results:
        n = len(r["vectors"])
        vecs.append(r["vectors"])
        index.append({"repository": r["repository"], "cutoff_commit": r["cutoff_commit"],
                      "start": start, "end": start + n, "files": r["meta"], **r["info"]})
        start += n
    buf = io.BytesIO()
    np.savez_compressed(buf, vectors=np.concatenate(vecs) if vecs else np.zeros((0, 1), np.float16))
    return buf.getvalue(), json.dumps(index)


# --------------------------------------------------------------------------- shards on disk
# out_dir/shard_<name>.npz   vectors of all snapshots in the shard
# out_dir/shard_<name>.json  one entry per snapshot: rows start..end, file metadata, fetch info
# out_dir/failures.csv       snapshots that could not be embedded (status, detail)
def out_dir_for(model, max_files):
    import paths
    d = Path(paths.EMBEDDINGS_DIR) / f"{model}_{max_files}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def todo_list(out_dir, uses=("main", "ablation", "reference"), repos=None, limit=None, retry_failed=False):
    """Snapshots from code_sample.csv (17c) not yet embedded in out_dir."""
    import json
    import pandas as pd
    import paths
    cs = pd.read_csv(paths.CODE_SAMPLE, dtype={"cutoff_commit": str})
    cs = cs[cs[[f"use_{u}" for u in uses]].max(axis=1) == 1]
    if repos:
        cs = cs[cs["repository"].isin(repos)]
    cs = cs.drop_duplicates(["repository", "cutoff_commit"]).sort_values("repository")
    done = set()
    for j in Path(out_dir).glob("shard_*.json"):
        if j.with_suffix(".npz").exists():
            done |= {(e["repository"], e["cutoff_commit"]) for e in json.loads(j.read_text())}
    fail = Path(out_dir) / "failures.csv"
    if fail.exists() and not retry_failed:
        f = pd.read_csv(fail, dtype=str)
        f = f[f["status"].isin(snapshot.FINAL_STATUSES | {"no_text_files"})]
        done |= set(zip(f["repository"], f["cutoff_commit"]))
    todo = [(r.repository, r.cutoff_commit) for r in cs.itertuples() if (r.repository, r.cutoff_commit) not in done]
    return todo[:limit] if limit else todo, len(cs)


def save_shard(out_dir, name, npz_bytes, index_json, failures):
    """npz first, json second: a shard only counts as done when both exist."""
    import csv
    out_dir = Path(out_dir)
    if index_json and index_json != "[]":
        (out_dir / f"shard_{name}.npz").write_bytes(npz_bytes)
        (out_dir / f"shard_{name}.json").write_text(index_json)
    if failures:
        fail = out_dir / "failures.csv"
        new = not fail.exists()
        with open(fail, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["repository", "cutoff_commit", "status", "detail"])
            if new:
                w.writeheader()
            w.writerows(failures)


def embed_batch(pairs, embedder, max_files):
    """Embed a list of (repository, cutoff_commit). Returns (npz bytes, index json, failures, stats)."""
    import time
    results, failures, t0 = [], [], time.time()
    for repo, sha in pairs:
        try:
            vecs, meta, info = process_snapshot(repo, sha, embedder, max_files)
            results.append({"repository": repo, "cutoff_commit": sha, "vectors": vecs, "meta": meta, "info": info})
        except snapshot.SnapshotError as e:
            failures.append({"repository": repo, "cutoff_commit": sha, "status": e.status,
                             "detail": e.detail[:200].replace("\n", " ")})
        except Exception as e:
            failures.append({"repository": repo, "cutoff_commit": sha, "status": "error",
                             "detail": f"{type(e).__name__}: {e}"[:200].replace("\n", " ")})
    npz, index = pack_shard(results)
    n_files = sum(len(r["vectors"]) for r in results)
    return npz, index, failures, {"ok": len(results), "failed": len(failures), "files": n_files,
                                  "seconds": round(time.time() - t0, 1)}
