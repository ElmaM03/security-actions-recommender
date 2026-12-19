"""Run setfit_categorizer.py on Modal GPUs instead of the local CPU.

Run it with .venv-modal (Python 3.14 + current modal client; the old .venv's Python 3.9 can only
install modal 1.2.6, which is too old for the workspace's image builder):
    source .venv-modal/bin/activate        # or call .venv-modal/bin/python directly

Usage (same arguments as setfit_categorizer.py, plus --gpu; run from any folder):
    python src/pipeline/4_categorizer/setfit_categorizer_modal.py evaluate --models setfit --iterations 10
    python src/pipeline/4_categorizer/setfit_categorizer_modal.py evaluate --models setfit --iterations 10 --lora --tag _lora
    python src/pipeline/4_categorizer/setfit_categorizer_modal.py tune --models tfidf,setfit,setfit_lora
    python src/pipeline/4_categorizer/setfit_categorizer_modal.py predict --models setfit --hybrid --iterations 10
    python src/pipeline/4_categorizer/setfit_categorizer_modal.py evaluate --models setfit --gpu L4   # other GPUs: T4 (default), L4, A10G

What happens:
  * Modal credentials are read from .env (MODAL_TOKEN_ID and MODAL_TOKEN_SECRET).
  * The script, paths.py and its input files are uploaded to a Modal Volume ("setfit-runs"), one folder per run.
  * evaluate: each cross-validation fold trains on its own GPU at the same time, then a small CPU job
    merges the folds and prints the results. keywords/tfidf (no GPU needed) run in a CPU job.
  * predict: one GPU job trains the final model on all gold actions and labels the catalogue.
  * tune: a CPU job (no training, takes seconds).
  * The container runs 15 in "flat" mode (SOFTENG_FLAT=1: every file in one folder). Every output is
    downloaded back to where a local run of 15 would put it (results/categorizer/, data/interim/,
    models/setfit/).
  * The Hugging Face model download is cached in a second Volume ("setfit-hf-cache"), so it happens once.

relabel stays local (python src/pipeline/4_categorizer/setfit_categorizer.py relabel): it only needs pandas and big local files.
"""
import sys as _sys
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve()
if len(_HERE.parents) > 2:     # local run; inside the Modal container this file sits alone in /root
    _sys.path.insert(1, str(_HERE.parents[2] / "lib"))   # src/lib/ (paths.py)
try:
    import paths  # noqa: E402
except ImportError:    # inside the Modal container: only this file is shipped, paths are not needed there
    paths = None
import os
import sys
import time
from pathlib import Path

SCRIPT = "setfit_categorizer.py"                       # name inside the container
SCRIPT_LOCAL = _Path(__file__).resolve().parent / SCRIPT
PATHS_LOCAL = _HERE.parents[2] / "lib" / "paths.py" if len(_HERE.parents) > 2 else None


def inputs():
    """Input files to upload (local side only: inside the container `paths` is None)."""
    return [paths.GOLD_LABELS, paths.ACTIONS_DATASET_CSV, paths.REPO_METADATA]   # oof_*.csv added in upload()


GPU_DEFAULT = "T4"
TIMEOUT = 8 * 60 * 60          # seconds per job (Modal allows up to 24 h)


# ------------------------------------------------------------------ credentials (.env)
def load_env(path=None):
    """Copy MODAL_* values from .env into the environment (never printed)."""
    p = Path(path or paths.ENV_FILE)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip('"').strip("'")
        if k.startswith("MODAL_") and k not in os.environ:
            os.environ[k] = v


if __name__ == "__main__":     # credentials must be in place before modal connects
    load_env()

import modal  # noqa: E402

app = modal.App("setfit-categorizer")
runs_vol = modal.Volume.from_name("setfit-runs", create_if_missing=True)
hf_vol = modal.Volume.from_name("setfit-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    # pinned to the versions in the local .venv so Modal and local runs use the same libraries
    # (peft is not installed locally; 0.17.1 is compatible with transformers 4.57)
    .pip_install("torch==2.8.0", "setfit==1.2.0", "sentence-transformers==5.1.2",
                 "transformers==4.57.6", "huggingface_hub==0.36.2", "datasets==4.5.0", "peft==0.17.1",
                 "scikit-learn==1.6.1", "pandas==2.3.3", "numpy==2.0.2")
)
VOLUMES = {"/runs": runs_vol, "/root/.cache/huggingface": hf_vol}


def _run_in_container(run_id: str, argv: list) -> dict:
    """Copy the run folder to local disk, run 15 there, return the files it created or changed."""
    import shutil
    import subprocess
    import tempfile

    runs_vol.reload()
    src = Path("/runs") / run_id
    work = Path(tempfile.mkdtemp())
    for f in src.iterdir():
        if f.is_file():
            shutil.copy2(f, work / f.name)
    before = {f.name: f.stat().st_mtime for f in work.iterdir()}

    try:
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    except Exception:
        dev = "unknown"
    print(f"[modal] device: {dev} | running: python {SCRIPT} {' '.join(argv)}", flush=True)

    t0 = time.time()
    env = {**os.environ, "SOFTENG_FLAT": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-u", SCRIPT, *argv], cwd=work, env=env)
    print(f"[modal] finished in {(time.time() - t0) / 60:.1f} min (exit code {proc.returncode})", flush=True)
    hf_vol.commit()                                     # keep the downloaded model for next time
    if proc.returncode != 0:
        raise RuntimeError(f"{SCRIPT} {' '.join(argv)} failed with exit code {proc.returncode}")

    out = {}
    for f in work.rglob("*"):
        if not f.is_file():
            continue
        rel = str(f.relative_to(work))
        if "__pycache__" in rel:
            continue
        if rel in before and f.stat().st_mtime == before[rel]:
            continue                                    # unchanged input
        if rel.startswith("setfit_categorizer/"):        # the saved model is large: keep it in the Volume
            dest = src / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            out[rel] = None
        else:
            out[rel] = f.read_bytes()
    if any(v is None for v in out.values()):
        runs_vol.commit()
    return out


@app.function(image=image, gpu=GPU_DEFAULT, volumes=VOLUMES, timeout=TIMEOUT, retries=1)
def run_gpu(run_id: str, argv: list) -> dict:
    return _run_in_container(run_id, argv)


@app.function(image=image, volumes=VOLUMES, timeout=60 * 60)
def run_cpu(run_id: str, argv: list) -> dict:
    return _run_in_container(run_id, argv)


# ------------------------------------------------------------------ local side
def get_opt(argv, name, default=None):
    if name in argv:
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else default
    for a in argv:
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def drop_opt(argv, name):
    out, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a == name:
            skip = True
            continue
        if a.startswith(name + "="):
            continue
        out.append(a)
    return out


def upload(run_id):
    oofs = sorted(str(p) for p in Path(paths.RESULTS_CATEGORIZER_DIR).glob("oof_*.csv"))
    files = [str(SCRIPT_LOCAL), str(PATHS_LOCAL)] + [f for f in inputs() if Path(f).exists()] + oofs
    missing = [f for f in [str(SCRIPT_LOCAL), str(PATHS_LOCAL), paths.GOLD_LABELS, paths.ACTIONS_DATASET_CSV]
               if not Path(f).exists()]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}")
    with runs_vol.batch_upload(force=True) as batch:
        for f in files:
            batch.put_file(f, f"/{run_id}/{Path(f).name}")
    size = sum(Path(f).stat().st_size for f in files) / 1e6
    print(f"[local] uploaded {len(files)} files ({size:.1f} MB) to Modal volume setfit-runs/{run_id}")


def stack_csv(first: bytes, second: bytes) -> bytes:
    """Rows of `first` followed by rows of `second`, columns aligned (missing ones left empty)."""
    import io
    import pandas as pd
    df = pd.concat([pd.read_csv(io.BytesIO(first)), pd.read_csv(io.BytesIO(second))], ignore_index=True)
    return df.to_csv(index=False).encode()


def local_dest(rel: str) -> Path:
    """Where a file the container wrote (flat name) belongs in the project."""
    if rel.startswith("setfit_categorizer/"):
        return Path(paths.MODELS_SETFIT_DIR) / rel
    if rel == Path(paths.ACTIONS_SETFIT).name:
        return Path(paths.ACTIONS_SETFIT)
    return Path(paths.categorizer_result(rel))              # oof_*, thresholds_*, categorizer_*, logs


def save(outputs, run_id):
    n = 0
    for rel, data in outputs.items():
        dest = local_dest(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if data is None:                                # stored in the Volume: download it
            with open(dest, "wb") as fh:
                for chunk in runs_vol.read_file(f"/{run_id}/{rel}"):
                    fh.write(chunk)
        else:
            dest.write_bytes(data)
        n += 1
    return n


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("evaluate", "tune", "predict"):
        raise SystemExit(__doc__)
    if not (os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET")) \
            and not (Path.home() / ".modal.toml").exists():
        raise SystemExit("Modal credentials not found. Put MODAL_TOKEN_ID=ak-... and MODAL_TOKEN_SECRET=as-... "
                         "in .env (create a token at modal.com/settings/tokens).")
    cmd = argv[0]
    gpu = get_opt(argv, "--gpu", GPU_DEFAULT)
    argv = drop_opt(argv, "--gpu")
    models = [m.strip() for m in (get_opt(argv, "--models", "keywords,tfidf,setfit") or "").split(",")]
    folds = int(get_opt(argv, "--folds", 5))
    tag = get_opt(argv, "--tag", "")
    run_id = time.strftime("%Y%m%d-%H%M%S")
    upload(run_id)

    t0 = time.time()
    with modal.enable_output(), app.run():
        gpu_fn = run_gpu.with_options(gpu=gpu)
        outputs = {}
        if cmd == "evaluate":
            light = [m for m in models if m in ("keywords", "tfidf")]
            calls = []
            if light:                                   # keywords/tfidf: no GPU needed
                calls.append(run_cpu.spawn(run_id, ["evaluate"] + drop_opt(argv[1:], "--models")
                                           + ["--models", ",".join(light)]))
            if "setfit" in models:                      # one GPU per fold, all at once
                base = drop_opt(argv[1:], "--models") + ["--models", "setfit"]
                print(f"[local] training {folds} folds in parallel on {folds} x {gpu}")
                for i, res in enumerate(gpu_fn.map([run_id] * folds,
                                                   [["evaluate", *base, "--only-fold", str(k)]
                                                    for k in range(folds)])):
                    outputs.update(res)
                    print(f"[local] fold result {i + 1}/{folds} received")
                save(outputs, run_id)
                with runs_vol.batch_upload(force=True) as batch:   # give the parts to the merge job
                    for rel in outputs:
                        if rel.startswith(("oofpart_", "trainlogpart")):
                            batch.put_file(str(local_dest(rel)), f"/{run_id}/{rel}")
                merged = run_cpu.remote(run_id, ["merge", "--models", "setfit", "--folds", str(folds)]
                                        + (["--tag", tag] if tag else []))
                outputs.update(merged)
            for c in calls:
                for rel, data in c.get().items():
                    # both the CPU job and the merge job write categorizer_overall/per_category:
                    # stack them (keywords/tfidf rows first, then setfit) instead of overwriting
                    if rel.startswith("categorizer_") and rel.endswith(".csv") \
                            and outputs.get(rel) is not None and data is not None:
                        data = stack_csv(data, outputs[rel])
                    outputs[rel] = data
        elif cmd == "predict":
            outputs = gpu_fn.remote(run_id, argv)
        else:                                           # tune
            outputs = run_cpu.remote(run_id, argv)

    n = save(outputs, run_id)
    res_dir = Path(paths.RESULTS_CATEGORIZER_DIR)
    for f in [*res_dir.glob("oofpart_*.csv"), *res_dir.glob("trainlogpart*.csv")]:   # merged; tidy up
        f.unlink()
    print(f"[local] done in {(time.time() - t0) / 60:.1f} min; {n} output files saved "
          f"(results/categorizer/, data/interim/, models/setfit/)")


if __name__ == "__main__":
    main()
