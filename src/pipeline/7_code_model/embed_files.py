"""
embed_files.py (local): embed the selected files of each snapshot on THIS computer.

Meant for testing (a few snapshots, on the Mac's CPU/GPU). The full run (~3,600 snapshots) goes to
Modal with embed_files_modal.py; both write the same files, so you can mix them and resume either way.

What happens per snapshot (src/lib/code_embed.py):
  fetch the code at the snapshot commit -> pick up to --max-files files (structure, then source,
  then config/tests/docs) -> embed each file with a frozen code encoder -> delete the code.

Input : code_sample.csv (17c)
Output: data/embeddings/<model>_<max_files>/shard_*.npz   vectors (float16, one row per file)
        data/embeddings/<model>_<max_files>/shard_*.json  which rows belong to which snapshot + file info
        data/embeddings/<model>_<max_files>/failures.csv  snapshots that could not be embedded

Run:  python src/pipeline/7_code_model/embed_files.py --limit 3                 # quick test
      python src/pipeline/7_code_model/embed_files.py --limit 3 --model unixcoder
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(1, str(_Path(__file__).resolve().parents[2] / "lib"))   # src/lib/ (paths.py, snapshot.py, code_embed.py)
import paths  # noqa: E402,F401
import code_embed  # noqa: E402
import argparse
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="codet5p", choices=sorted(code_embed.MODELS))
    ap.add_argument("--max-files", type=int, default=256)
    ap.add_argument("--max-chunks", type=int, default=4, help="512-token windows per file")
    ap.add_argument("--use", default="main,ablation,reference")
    ap.add_argument("--repos", default=None, help="only these repos (comma list OWNER/REPO)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=10, help="snapshots per output shard")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    out = code_embed.out_dir_for(args.model, args.max_files)
    todo, n_sel = code_embed.todo_list(out, [u.strip() for u in args.use.split(",")],
                                       args.repos.split(",") if args.repos else None, args.limit,
                                       args.retry_failed)
    print(f"{n_sel:,} snapshots selected, {len(todo):,} to embed -> {out}")
    if not todo:
        return
    emb = code_embed.Embedder(args.model, device=args.device, max_chunks=args.max_chunks)
    print(f"model {emb.name} on {emb.device}, {emb.dim}-dim vectors")

    t0 = time.time()
    for s in range(0, len(todo), args.shard_size):
        batch = todo[s:s + args.shard_size]
        npz, index, failures, st = code_embed.embed_batch(batch, emb, args.max_files)
        code_embed.save_shard(out, f"local_{time.strftime('%Y%m%d%H%M%S')}_{s:05d}", npz, index, failures)
        done = s + len(batch)
        eta = (time.time() - t0) / done * (len(todo) - done) / 60
        print(f"[{done}/{len(todo)}] ok={st['ok']} failed={st['failed']} files={st['files']} "
              f"{st['seconds']}s  (eta {eta:.0f} min)", flush=True)
        for f in failures:
            print(f"    {f['status']}: {f['repository']}  {f['detail'][:80]}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
