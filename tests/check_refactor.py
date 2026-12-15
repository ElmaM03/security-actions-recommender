"""Check that the reorganised code still does what the original code did.

One command, one results table. The checks are grouped by what they need and what they touch:

  offline   (default) no network, writes nothing to the project. About 3 minutes.
            - every script's imports resolve from its new folder
            - the PyTorch built-in transformer gives the same output as the original hand-written one
            - the saved final model (models/code_model/transformer_final.pt) loads and scores the same
            - baselines.py and train_transformer.py reproduce the original code's numbers (tests/reference/)
            - the Streamlit app loads and makes an offline recommendation
  live      reads public GitHub repos; writes only to a temporary folder.
            - the code recommender (recommend_code.py) on a live repo: snapshot fetch, scanners, embedding, model
            - live features match the stored training features (recommend_code.py --check)
            - the metadata recommender (recommend_metadata.py) on a live repo            (needs GITHUB_TOKEN)
  sandbox   steps that WRITE data, run in a temporary copy of the project (code + the few input files
            they read), so data/ is never touched. Long-running steps (scrapers) only have to start
            cleanly: they are stopped after --startup-seconds if no error has appeared.
            - the Marketplace scripts, fetch_repo_features.py (needs GITHUB_TOKEN), fetch_snapshots.py,
              run_detectors.py, embed_files.py
  modal     the two Modal runners, in the same temporary copy. Uses a little Modal credit.
            - embed_files_modal.py (1 snapshot), setfit_categorizer_modal.py (SetFit, 1 iteration)

Run with the project's .venv:
  .venv/bin/python tests/check_refactor.py                 # offline
  .venv/bin/python tests/check_refactor.py --live --sandbox
  .venv/bin/python tests/check_refactor.py --all
"""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "src" / "lib"
PIPE = ROOT / "src" / "pipeline"
REF = ROOT / "tests" / "reference"
PY = sys.executable
PY_MODAL = ROOT / ".venv-modal" / "bin" / "python"
LIVE_REPO = "python-attrs/attrs"

sys.path.insert(0, str(LIB))
warnings.filterwarnings("ignore")

RESULTS = []          # (group, check, status, detail)


class Skip(Exception):
    pass


def check(group, name):
    """Decorator: run the function, record PASS / FAIL / SKIP and a one-line detail."""
    def wrap(fn):
        def run(*a):
            t0 = time.time()
            print(f"[{group}] {name} ...", flush=True)
            try:
                detail = fn(*a) or ""
                status = "PASS"
            except Skip as e:
                status, detail = "SKIP", str(e)
            except Exception as e:
                status, detail = "FAIL", f"{type(e).__name__}: {e}"
                traceback.print_exc()
            RESULTS.append((group, name, status, f"{detail} ({time.time() - t0:.0f}s)"))
        return run
    return wrap


def script(rel):
    return str(PIPE / rel)


def run_cmd(cmd, cwd=None, env=None, timeout=900):
    """Run to completion; raise with the last output lines if it fails."""
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
        raise RuntimeError(f"exit {p.returncode}: " + " | ".join(tail))
    return p.stdout + p.stderr


def last_lines(text, n=4):
    return " | ".join(text.strip().splitlines()[-n:])


def run_startup(cmd, seconds, cwd=None, env=None):
    """For long jobs: pass if it finishes OK, or is still running without a traceback after `seconds`."""
    with tempfile.TemporaryFile("w+") as out:
        p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=out, stderr=subprocess.STDOUT, text=True)
        try:
            code = p.wait(seconds)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            code = None
        out.seek(0)
        text = out.read()
    if "Traceback" in text or (code not in (None, 0)):
        raise RuntimeError(f"exit {code}: " + " | ".join(text.strip().splitlines()[-6:]))
    return "finished" if code == 0 else f"started cleanly, stopped after {seconds}s"


def same_csv(a, b, extra_models=()):
    """b must equal a. Rows of models added after the refactor (extra_models) are left out of b first."""
    import pandas as pd
    x, y = pd.read_csv(a), pd.read_csv(b)
    if extra_models:
        y = y[~y.model.isin(extra_models)].reset_index(drop=True)
    if not x.equals(y):
        raise AssertionError(f"{Path(a).name} differs from the original code's result")


# ============================================================================ offline
@check("offline", "imports resolve in every script")
def check_imports():
    import importlib
    optional = {"modal", "peft", "docx"}            # installed only where they are needed
    files = sorted(ROOT.glob("src/**/*.py")) + [ROOT / "app" / "app.py"]
    bad, n = [], 0
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [(a.name, None) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [(node.module, a.name) for a in node.names]
            for mod, attr in names:
                if mod.split(".")[0] in optional:
                    continue
                n += 1
                try:
                    m = importlib.import_module(mod)
                    if attr and not hasattr(m, attr):
                        importlib.import_module(f"{mod}.{attr}")
                except Exception as e:
                    bad.append(f"{f.relative_to(ROOT)}: {mod}{'.' + attr if attr else ''} ({e})")
    if bad:
        raise AssertionError("; ".join(bad[:5]))
    return f"{len(files)} files, {n} imports"


def old_file_transformer():
    """The original hand-written model (before the switch to nn.TransformerEncoder), kept as a reference."""
    import torch
    from torch import nn

    class Block(nn.Module):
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
            return x + self.drop(self.ff(self.n2(x))), w

    class Old(nn.Module):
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
            self.register_buffer("logit_shift", torch.zeros(n_out))

        def forward(self, emb, meta, pad, tab=None, need_weights=False):
            b = emb.shape[0]
            toks = [self.repo.expand(b, -1, -1)] + ([self.tab_in(tab).unsqueeze(1)] if self.tab_in is not None else [])
            x = torch.cat(toks + [self.file_in(torch.cat([emb, meta], -1))], 1)
            pad = torch.cat([torch.zeros(b, len(toks), dtype=torch.bool), pad], 1)
            w = None
            for blk in self.blocks:
                x, w = blk(x, pad, need_weights)
            return self.head(self.norm(x[:, 0])), None, w

    return Old


def random_inputs(emb_dim, meta_dim, tab_dim, b=6, L=40):
    import torch
    g = torch.Generator().manual_seed(1)
    emb, meta = torch.randn(b, L, emb_dim, generator=g), torch.randn(b, L, meta_dim, generator=g)
    pad = torch.zeros(b, L, dtype=torch.bool)
    for i, n in enumerate([L, 3, 17, 1, 25, L - 1][:b]):
        pad[i, n:] = True                            # repos with fewer files
    tab = torch.randn(b, tab_dim, generator=g) if tab_dim else None
    return emb, meta, pad, tab


@check("offline", "built-in transformer = original transformer")
def check_transformer_equivalence():
    import torch
    import file_transformer as T
    Old = old_file_transformer()
    for tab_dim in (37, 0):
        torch.manual_seed(0)
        old = Old(256, 60, tab_dim, 9, 0, p=0.2).eval()
        torch.manual_seed(0)
        new = T.FileTransformer(256, 60, tab_dim, 9, 0, p=0.2).eval()
        new.load_state_dict(old.state_dict())      # original weights, renamed on load
        x = random_inputs(256, 60, tab_dim)
        with torch.no_grad():
            o1, _, w1 = old(*x, need_weights=True)
            o2, _, w2 = new(*x, need_weights=True)
            o3, _, _ = new(*x)
        diff = max((o1 - o2).abs().max().item(), (o1 - o3).abs().max().item(), (w1 - w2).abs().max().item())
        if diff > 1e-6:
            raise AssertionError(f"outputs differ by {diff:.2e} (tab_dim={tab_dim})")
    return "same logits and attention, with and without the [TAB] token"


@check("offline", "same seed gives the same starting weights")
def check_same_init():
    import torch
    import file_transformer as T
    Old = old_file_transformer()
    torch.manual_seed(42)
    old = Old(256, 60, 37, 9, 0)
    torch.manual_seed(42)
    new = T.FileTransformer(256, 60, 37, 9, 0)
    a = T.upgrade_state_dict(old.state_dict())   # original weights under the new names
    b = new.state_dict()
    bad = [k for k in b if not torch.equal(a[k], b[k])]
    if bad:
        raise AssertionError(f"{len(bad)} tensors differ, e.g. {bad[0]}")
    return f"{len(b)} tensors identical"


@check("offline", "saved final model loads and scores the same")
def check_saved_model():
    import torch
    import code_recommender as CR
    if not Path(CR.BUNDLE).exists():
        raise Skip(f"{CR.BUNDLE} not found (run train_final_model.py)")
    bundle = torch.load(CR.BUNDLE, map_location="cpu", weights_only=False)
    rec = CR.CodeRecommender()                     # the live recommender's own loading code
    cfg = bundle["config"]
    Old = old_file_transformer()
    x = random_inputs(cfg["emb_dim"], cfg["meta_dim"], cfg["tab_dim"])
    worst = 0.0
    for state, new in zip(bundle["states"], rec.models):
        old = Old(cfg["emb_dim"], cfg["meta_dim"], cfg["tab_dim"], cfg["n_out"], 0,
                  d=cfg["d"], layers=cfg["layers"], p=cfg["p"]).eval()
        old.load_state_dict(state)
        new = new.cpu()
        with torch.no_grad():
            p_old = torch.sigmoid(old(*x)[0] - old.logit_shift)
            p_new = torch.sigmoid(new(*x)[0] - new.logit_shift)
        worst = max(worst, (p_old - p_new).abs().max().item())
    if worst > 1e-6:
        raise AssertionError(f"probabilities differ by {worst:.2e}")
    return f"{len(rec.models)} models, identical probabilities"


@check("offline", "baselines.py reproduces the original results")
def check_baselines(tmp):
    out = tmp / "baselines"
    run_cmd([PY, script("7_code_model/baselines.py"), "--quick", "--no-ci", "--out-dir", out], timeout=1800)
    for f in ("overall.csv", "per_category.csv"):
        same_csv(REF / "baselines_quick" / f, out / f, extra_models=("gbm_meta", "gbm_meta_snap"))
    return "identical overall.csv and per_category.csv (--quick; gbm_meta models are new)"


@check("offline", "train_transformer.py reproduces the original results")
def check_transformer_run(tmp):
    out = tmp / "transformer"
    run_cmd([PY, script("7_code_model/train_transformer.py"), "--max-folds", "1", "--epochs", "2",
             "--device", "cpu", "--no-ci", "--quiet", "--out-dir", out], timeout=1800)
    for f in ("overall.csv", "per_category.csv"):
        same_csv(REF / "transformer_1fold" / f, out / f)
    return "identical overall.csv and per_category.csv (1 fold, 2 epochs, CPU)"


@check("offline", "web app loads and recommends offline")
def check_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=300).run()
    if at.exception:
        raise AssertionError(at.exception[0].value)
    for r in at.radio:
        offline = [o for o in r.options if "offline" in o.lower()]
        if offline:
            r.set_value(offline[0])
            at.run()
    at.button[0].click().run()
    if at.exception:
        raise AssertionError(at.exception[0].value)
    if not any("score" in m.value.lower() for m in at.markdown):
        raise AssertionError("no recommendation shown")
    return f"tabs {[t.label for t in at.tabs]}"


# ============================================================================ live
@check("live", "code recommender on a live repo (recommend_code.py)")
def check_live_code():
    out = run_cmd([PY, script("7_code_model/recommend_code.py"), LIVE_REPO], timeout=1800)
    return f"{LIVE_REPO}: {len(out.splitlines())} lines of output"


@check("live", "live features match training features (recommend_code.py --check)")
def check_live_vs_training(tmp):
    import pandas as pd
    out = tmp / "recommend_check"
    run_cmd([PY, script("7_code_model/recommend_code.py"), "--check", "3", "--out-dir", out], timeout=3600)
    df = pd.read_csv(out / "feature_check.csv")
    return f"{len(df)} snapshots rebuilt live and compared"


@check("live", "metadata recommender on a live repo (recommend_metadata.py)")
def check_live_metadata():
    if not os.environ.get("GITHUB_TOKEN"):
        raise Skip("set GITHUB_TOKEN to run")
    run_cmd([PY, script("5_metadata_model/recommend_metadata.py"), LIVE_REPO], timeout=900)
    return LIVE_REPO


# ============================================================================ sandbox
SANDBOX_INPUTS = [          # the only data files the sandbox steps read
    "data/config",
    "data/raw/marketplace_security.json", "data/raw/marketplace_verified.json",
    "data/raw/listing_details.jsonl", "data/raw/repo_metadata.jsonl",
    "data/interim/repos.csv", "data/interim/deps_repos.csv", "data/interim/code_sample.csv",
    "data/interim/actions_dataset.csv", "labels/gold_labels.csv", ".env",
]


def make_sandbox(tmp):
    box = tmp / "project"
    shutil.copytree(ROOT / "src", box / "src", ignore=shutil.ignore_patterns("__pycache__"))
    for rel in SANDBOX_INPUTS:
        src = ROOT / rel
        if src.is_dir():
            shutil.copytree(src, box / rel)
        elif src.exists():
            (box / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, box / rel)
    return box


def box_script(box, rel):
    return str(box / "src" / "pipeline" / rel)


def first_main_repo(box):
    import pandas as pd
    cs = pd.read_csv(box / "data/interim/code_sample.csv")
    return cs[cs.use_main == 1].repository.iloc[0]


def embedded_snapshots(box):
    """Snapshots in the sandbox's embedding shards (embed_files*.py with --max-files 8)."""
    import json
    d = box / "data" / "embeddings" / "codet5p_8"
    return sum(len(json.loads(j.read_text())) for j in d.glob("shard_*.json")) if d.exists() else 0


def sandbox_checks(box, seconds):
    token = bool(os.environ.get("GITHUB_TOKEN"))

    @check("sandbox", "scrape_security_actions.py (start-up)")
    def scrape_list():
        return run_startup([PY, box_script(box, "1_marketplace/scrape_security_actions.py")], seconds, cwd=box)

    @check("sandbox", "scrape_listing_details.py (start-up)")
    def scrape_listings():
        return run_startup([PY, box_script(box, "1_marketplace/scrape_listing_details.py")], seconds, cwd=box)

    @check("sandbox", "fix_verified.py")
    def fix_verified():
        return run_startup([PY, box_script(box, "1_marketplace/fix_verified.py")], seconds, cwd=box)

    @check("sandbox", "fetch_repo_metadata.py (start-up)")
    def repo_metadata():
        if not token:
            raise Skip("set GITHUB_TOKEN to run")
        return run_startup([PY, box_script(box, "1_marketplace/fetch_repo_metadata.py")], seconds, cwd=box)

    @check("sandbox", "build_actions_dataset.py")
    def actions_dataset():
        run_cmd([PY, box_script(box, "1_marketplace/build_actions_dataset.py")], cwd=box)
        return "wrote " + ", ".join(p.name for p in (box / "data/interim").glob("actions_dataset.*"))

    @check("sandbox", "fetch_repo_features.py (3 repos)")
    def repo_features():
        if not token:
            raise Skip("set GITHUB_TOKEN to run")
        import pandas as pd
        repos = pd.read_csv(box / "data/interim/repos.csv", dtype={"cutoff_commit": str})
        few = pd.concat([repos[repos.n_security_actions > 0].head(2), repos[repos.n_security_actions == 0].head(1)])
        few.to_csv(box / "few_repos.csv", index=False)            # 2 adopters + 1 non-adopter
        out = box / "few_features.jsonl"
        log = run_cmd([PY, box_script(box, "2_usage_data/fetch_repo_features.py"), "--repos", box / "few_repos.csv",
                       "--out", out, "--negatives", "1"], cwd=box)
        n = len(out.read_text().splitlines()) if out.exists() else 0
        if n != 3:
            raise AssertionError(f"expected features for 3 repos, got {n}. Script output: {last_lines(log)}")
        return "features for 2 adopters + 1 non-adopter"

    @check("sandbox", "fetch_snapshots.py (1 repo)")
    def snapshots():
        import pandas as pd
        repo = first_main_repo(box)
        run_cmd([PY, box_script(box, "7_code_model/fetch_snapshots.py"), "--repos", repo], cwd=box)
        rows = pd.read_csv(box / "data/interim/snapshots.csv")
        row = rows[rows.repository == repo]
        if row.empty or row.status.iloc[-1] != "ok":
            raise AssertionError(f"{repo}: status {row.status.iloc[-1] if len(row) else 'missing'}")
        return f"{repo}: status ok, {int(row.n_files.iloc[-1])} files listed"

    @check("sandbox", "run_detectors.py (1 snapshot)")
    def scanners():
        import pandas as pd
        run_cmd([PY, box_script(box, "7_code_model/run_detectors.py"), "--limit", "1", "--workers", "1",
                 "--skip-missing"], cwd=box, timeout=1800)
        runs = pd.read_csv(box / "data/interim/detector_runs.csv")
        st = runs.iloc[-1][[c for c in runs.columns if c.endswith("_status") and c != "status"]]
        bad = st[st.isin(["error", "timeout"])]
        if len(bad):
            raise AssertionError(f"tools failed: {', '.join(bad.index)}")
        n = int(runs.iloc[-1][[c for c in runs.columns if c.endswith("_n")]].fillna(0).sum())
        return f"{runs.repository.iloc[-1]}: {len(st)} tools ran, {n} findings"

    @check("sandbox", "embed_files.py (1 snapshot)")
    def embeddings():
        run_cmd([PY, box_script(box, "7_code_model/embed_files.py"), "--max-files", "8", "--limit", "1"],
                cwd=box, timeout=1800)
        n = embedded_snapshots(box)
        if n < 1:
            raise AssertionError("no embedded snapshot written")
        return f"{n} snapshot embedded (8 files max)"

    for c in (scrape_list, scrape_listings, fix_verified, repo_metadata, actions_dataset,
              repo_features, snapshots, scanners, embeddings):
        c()


def modal_checks(box):
    @check("modal", "embed_files_modal.py (1 snapshot)")
    def modal_embed():
        if not PY_MODAL.exists():
            raise Skip(f"{PY_MODAL} not found")
        before = embedded_snapshots(box)
        run_cmd([PY_MODAL, box_script(box, "7_code_model/embed_files_modal.py"), "--max-files", "8",
                 "--limit", "1", "--containers", "1"], cwd=box, timeout=3600)
        if embedded_snapshots(box) <= before:
            raise AssertionError("no new embedded snapshot came back from Modal")
        return "1 snapshot embedded on Modal and downloaded"

    @check("modal", "setfit_categorizer_modal.py (1 iteration)")
    def modal_setfit():
        if not PY_MODAL.exists():
            raise Skip(f"{PY_MODAL} not found")
        run_cmd([PY_MODAL, box_script(box, "4_categorizer/setfit_categorizer_modal.py"), "evaluate",
                 "--models", "setfit", "--iterations", "1"], cwd=box, timeout=3 * 3600)
        out = box / "results" / "categorizer" / "oof_setfit.csv"
        if not out.exists():
            raise AssertionError(f"{out.name} was not downloaded from Modal")
        return "oof_setfit.csv computed on Modal and downloaded"

    modal_embed()
    modal_setfit()


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="add the live GitHub checks")
    ap.add_argument("--sandbox", action="store_true", help="add the data-writing steps (temporary copy)")
    ap.add_argument("--modal", action="store_true", help="add the Modal runners (temporary copy; costs credit)")
    ap.add_argument("--all", action="store_true", help="every group")
    ap.add_argument("--skip-offline", action="store_true", help="only the groups you name")
    ap.add_argument("--startup-seconds", type=int, default=60, help="how long a long job must run without error")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder (printed at the end)")
    args = ap.parse_args()
    if args.all:
        args.live = args.sandbox = args.modal = True

    tmp = Path(tempfile.mkdtemp(prefix="check_refactor_"))
    try:
        if not args.skip_offline:
            check_imports()
            check_transformer_equivalence()
            check_same_init()
            check_saved_model()
            check_baselines(tmp)
            check_transformer_run(tmp)
            check_app()
        if args.live:
            check_live_code()
            check_live_vs_training(tmp)
            check_live_metadata()
        if args.sandbox or args.modal:
            box = make_sandbox(tmp)
            if args.sandbox:
                sandbox_checks(box, args.startup_seconds)
            if args.modal:
                modal_checks(box)
    finally:
        if args.keep:
            print(f"\ntemporary folder kept: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "=" * 100)
    w = max(len(r[1]) for r in RESULTS)
    for group, name, status, detail in RESULTS:
        print(f"{status:4s}  {group:8s} {name:{w}s}  {detail}")
    counts = {s: sum(r[2] == s for r in RESULTS) for s in ("PASS", "FAIL", "SKIP")}
    print("=" * 100 + f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
