"""
embed_files_modal.py: embed the selected files of every snapshot on Modal GPUs.

Same work and same output files as embed_files.py (see src/lib/code_embed.py), but spread over
several GPU containers. Each container fetches its snapshots straight from GitHub (public repos, no
token), picks the files, embeds them, deletes the code and sends back only the vectors. No code is
uploaded from your Mac.

Run it with .venv-modal (like 4_categorizer/setfit_categorizer_modal.py); credentials come from .env
(MODAL_TOKEN_ID / MODAL_TOKEN_SECRET) or ~/.modal.toml:
    .venv-modal/bin/python src/pipeline/7_code_model/embed_files_modal.py --limit 20             # test
    .venv-modal/bin/python src/pipeline/7_code_model/embed_files_modal.py --containers 10        # everything
    .venv-modal/bin/python src/pipeline/7_code_model/embed_files_modal.py --model unixcoder      # other encoder

Resumable: snapshots already in data/embeddings/<model>_<max_files>/ are skipped. The model download
is cached in the Modal Volume "code-embed-hf-cache", so it happens once.
"""
import sys as _sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve()
SRC = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent   # project src/ (in the Modal container: /root)
LIB = SRC / "lib"
_sys.path.insert(1, str(LIB))                                   # src/lib/ (paths.py, snapshot.py, code_embed.py)
import os
import sys
import time
from pathlib import Path


def get_opt(name, default=None, cast=str):
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return cast(argv[i + 1])
        if a.startswith(name + "="):
            return cast(a.split("=", 1)[1])
    return default


def load_env():
    """Copy MODAL_* values from .env into the environment (never printed)."""
    p = SRC.parent / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        if k.startswith("MODAL_") and k not in os.environ:
            os.environ[k] = v.strip().strip('"').strip("'")


if __name__ == "__main__":
    load_env()

import modal  # noqa: E402

CONTAINERS = get_opt("--containers", 10, int)
GPU = get_opt("--gpu", "T4")

app = modal.App("code-embed")
hf_vol = modal.Volume.from_name("code-embed-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # same versions as the local .venv, so local tests and Modal runs give the same vectors
    .pip_install("torch==2.8.0", "transformers==4.57.6", "huggingface_hub==0.36.2", "numpy==2.0.2")
    .env({"PYTHONPATH": "/root"})
    .add_local_file(str(LIB / "snapshot.py"), "/root/snapshot.py")
    .add_local_file(str(LIB / "code_embed.py"), "/root/code_embed.py")
)


@app.cls(image=image, gpu=GPU, volumes={"/root/.cache/huggingface": hf_vol}, timeout=2 * 60 * 60,
         max_containers=CONTAINERS, retries=1)
class Worker:
    model: str = modal.parameter(default="codet5p")
    max_files: int = modal.parameter(default=256)
    max_chunks: int = modal.parameter(default=4)

    @modal.enter()
    def load(self):
        import code_embed
        self.ce = code_embed
        self.emb = code_embed.Embedder(self.model, max_chunks=self.max_chunks)
        hf_vol.commit()                                    # keep the downloaded model for next time
        print(f"[modal] {self.emb.name} on {self.emb.device}, {self.emb.dim}-dim", flush=True)

    @modal.method()
    def run(self, pairs):
        return self.ce.embed_batch(pairs, self.emb, self.max_files)


def main():
    import argparse
    import code_embed
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="codet5p", choices=sorted(code_embed.MODELS))
    ap.add_argument("--max-files", type=int, default=256)
    ap.add_argument("--max-chunks", type=int, default=4)
    ap.add_argument("--use", default="main,ablation,reference")
    ap.add_argument("--repos", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=20, help="snapshots per container call / shard")
    ap.add_argument("--containers", type=int, default=10, help="GPU containers at the same time")
    ap.add_argument("--gpu", default="T4", help="T4 (default), L4, A10G")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")) \
            and not (Path.home() / ".modal.toml").exists():
        raise SystemExit("Modal credentials not found (.env MODAL_TOKEN_ID / MODAL_TOKEN_SECRET or ~/.modal.toml).")

    out = code_embed.out_dir_for(args.model, args.max_files)
    todo, n_sel = code_embed.todo_list(out, [u.strip() for u in args.use.split(",")],
                                       args.repos.split(",") if args.repos else None, args.limit,
                                       args.retry_failed)
    print(f"{n_sel:,} snapshots selected, {len(todo):,} to embed -> {out}")
    if not todo:
        return
    batches = [todo[i:i + args.shard_size] for i in range(0, len(todo), args.shard_size)]
    run_id = time.strftime("%Y%m%d%H%M%S")
    print(f"{len(batches)} batches of <= {args.shard_size} on up to {args.containers} x {args.gpu}")

    t0, n_ok, n_fail, n_files = time.time(), 0, 0, 0
    with modal.enable_output(), app.run():
        worker = Worker(model=args.model, max_files=args.max_files, max_chunks=args.max_chunks)
        for k, res in enumerate(worker.run.map(batches, order_outputs=False, return_exceptions=True), 1):
            if isinstance(res, BaseException):            # whole batch lost: it stays in the todo list
                print(f"[{k}/{len(batches)}] batch FAILED: {type(res).__name__}: {str(res)[:120]}  "
                      "(rerun the command to retry)")
                continue
            npz, index, failures, st = res
            code_embed.save_shard(out, f"modal_{run_id}_{k:05d}", npz, index, failures)
            n_ok, n_fail, n_files = n_ok + st["ok"], n_fail + st["failed"], n_files + st["files"]
            eta = (time.time() - t0) / k * (len(batches) - k) / 60
            print(f"[{k}/{len(batches)}] ok={st['ok']} failed={st['failed']} files={st['files']} "
                  f"{st['seconds']}s  (eta {eta:.0f} min)", flush=True)

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {n_ok:,} snapshots, {n_files:,} files embedded, "
          f"{n_fail} failed -> {out}")


if __name__ == "__main__":
    main()
