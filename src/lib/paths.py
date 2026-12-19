"""Every data, model and result path used by the pipeline, in one place.

Scripts do `import paths as P` and use e.g. `P.DEPS_CLEAN`. Paths are absolute (anchored to the
project root), so scripts work from any working directory.

All constants are plain strings, so they work with open(), pandas, Path(...) and string methods.

Flat mode: when SOFTENG_FLAT=1 (set by setfit_categorizer_modal.py inside the Modal container) every path is just
the bare file name in the current directory, the way the scripts worked before the restructure.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # src/lib/paths.py -> project root
FLAT = os.environ.get("SOFTENG_FLAT") == "1"


def _dir(p: Path) -> str:
    """A directory constant (created on first import, except in flat mode)."""
    if FLAT:
        return "."
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def _f(directory: str, name: str) -> str:
    return name if FLAT else str(Path(directory) / name)


# ------------------------------------------------------------------ directories
DATA = ROOT / "data"
RAW_DIR = _dir(DATA / "raw")                  # scraped/downloaded inputs, never edited by hand
CACHE_DIR = _dir(DATA / "cache")              # API caches, safe to delete (rebuilt on next run)
INTERIM_DIR = _dir(DATA / "interim")          # built by the pipeline, read by later steps
CONFIG_DIR = _dir(DATA / "config")            # hand-maintained inputs

LABELS_DIR = _dir(ROOT / "labels")
LABEL_SHEETS_DIR = _dir(ROOT / "labels" / "sheets")

MODELS_CARDOEN_DIR = _dir(ROOT / "models" / "cardoen")
MODELS_COMBINED_DIR = _dir(ROOT / "models" / "combined")
MODELS_SETFIT_DIR = _dir(ROOT / "models" / "setfit")
MODELS_CODE_DIR = _dir(ROOT / "models" / "code_model")   # train_final_model.py: final transformer bundle

RESULTS_CARDOEN_DIR = _dir(ROOT / "results" / "cardoen_model")
RESULTS_COMBINED_DIR = _dir(ROOT / "results" / "combined_model" / "latest")
RESULTS_CATEGORIZER_DIR = _dir(ROOT / "results" / "categorizer")
RESULTS_RQ3_DIR = _dir(ROOT / "results" / "rq3_associations")
RESULTS_SHAP_DIR = _dir(ROOT / "results" / "shap")
RESULTS_CODE_DIR = _dir(ROOT / "results" / "code_model")

DEBUG_DIR = _dir(ROOT / "archive" / "debug")  # scraper screenshots of pages that failed
BACKUPS_DIR = _dir(ROOT / "archive" / "backups")

ENV_FILE = str(ROOT / ".env")

# ------------------------------------------------------------------ raw
WORKFLOWS_CSV = _f(RAW_DIR, "workflows.csv.gz")
WORKFLOWS_TAR = _f(RAW_DIR, "workflows.tar.gz")
MARKETPLACE_SECURITY = _f(RAW_DIR, "marketplace_security.json")
MARKETPLACE_VERIFIED = _f(RAW_DIR, "marketplace_verified.json")
LISTING_DETAILS = _f(RAW_DIR, "listing_details.jsonl")
REPO_METADATA = _f(RAW_DIR, "repo_metadata.jsonl")
PARTNER_ACTIONS = _f(RAW_DIR, "actions1.csv")
PARTNER_DEPENDENTS = _f(RAW_DIR, "dependents1.csv")
CS_DEPENDENTS = _f(RAW_DIR, "cs_dependents.csv")
CS_SUMMARY = _f(RAW_DIR, "cs_summary.csv")
CS_REPO_META = _f(RAW_DIR, "cs_repo_meta.jsonl")

# ------------------------------------------------------------------ cache
CS_CACHE = _f(CACHE_DIR, "cs_cache")
DEPS_ADOPT_CACHE = _f(CACHE_DIR, "deps_adopt_cache.jsonl")
DEPS_PATHS_CACHE = _f(CACHE_DIR, "deps_paths_cache.json")
SCANNER_EVIDENCE = _f(CACHE_DIR, "scanner_evidence.jsonl")

# ------------------------------------------------------------------ config
EXTRA_ACTIONS = _f(CONFIG_DIR, "extra_actions.json")
CATEGORY_OVERRIDES = _f(CONFIG_DIR, "category_overrides.json")

# ------------------------------------------------------------------ interim
ACTIONS_DATASET_CSV = _f(INTERIM_DIR, "actions_dataset.csv")
ACTIONS_DATASET_JSONL = _f(INTERIM_DIR, "actions_dataset.jsonl")
ACTIONS_SETFIT = _f(INTERIM_DIR, "actions_setfit.csv")
REPOS = _f(INTERIM_DIR, "repos.csv")
USAGE_EVENTS = _f(INTERIM_DIR, "usage_events.csv")
REPO_ACTION_MATRIX = _f(INTERIM_DIR, "repo_action_matrix.csv")
REPO_CATEGORY_MATRIX = _f(INTERIM_DIR, "repo_category_matrix.csv")
REPO_CATEGORY_MATRIX_SETFIT = _f(INTERIM_DIR, "repo_category_matrix_setfit.csv")
REPO_FEATURES = _f(INTERIM_DIR, "repo_features.jsonl")
CS_DEPENDENTS_ENRICHED = _f(INTERIM_DIR, "cs_dependents_enriched.csv")
DEPENDENTS_MERGED = _f(INTERIM_DIR, "dependents_merged.csv")
DEPS_CLEAN = _f(INTERIM_DIR, "deps_clean.csv")
DEPS_REPOS = _f(INTERIM_DIR, "deps_repos.csv")
DEPS_USAGE_EVENTS = _f(INTERIM_DIR, "deps_usage_events.csv")
DEPS_USAGE_EVENTS_SETFIT = _f(INTERIM_DIR, "deps_usage_events_setfit.csv")
DEPS_STRICT_DROPPED = _f(INTERIM_DIR, "deps_strict_dropped.csv")
DEPS_REPO_FEATURES = _f(INTERIM_DIR, "deps_repo_features.jsonl")
DEPS_REPO_FEATURES_STRICT = _f(INTERIM_DIR, "deps_repo_features_strict.jsonl")
NEED_SCORES = _f(INTERIM_DIR, "need_scores.csv")
NEED_EVIDENCE = _f(INTERIM_DIR, "need_evidence.jsonl")
NEED_VALIDATION = _f(INTERIM_DIR, "need_validation.csv")

# ------------------------------------------------------------------ code snapshots (7_code_model/)
SNAPSHOTS_DIR = _dir(DATA / "snapshots")      # checked-out trees, only kept with --keep (large)
SNAPSHOTS_CSV = _f(INTERIM_DIR, "snapshots.csv")              # one row per fetch attempt (status, counts)
SNAPSHOT_FILES = _f(INTERIM_DIR, "snapshot_files.jsonl")      # one line per fetched repo: its file list
CODE_SAMPLE = _f(INTERIM_DIR, "code_sample.csv")              # build_code_sample.py: which snapshot is used where
DETECTOR_RUNS = _f(INTERIM_DIR, "detector_runs.csv")          # run_detectors.py: one row per snapshot, per-tool status
DETECTOR_FINDINGS = _f(INTERIM_DIR, "detector_findings.jsonl")  # run_detectors.py: findings with file paths
SEMGREP_RULES = _f(CONFIG_DIR, "semgrep_rules.yml")           # pinned Semgrep ruleset (downloaded once)
EMBEDDINGS_DIR = _dir(DATA / "embeddings")    # embed_files.py: <model>_<max_files>/shard_*.npz + .json

# ------------------------------------------------------------------ backups (written by scripts)
LISTING_DETAILS_BACKUP = _f(BACKUPS_DIR, "listing_details.backup.jsonl")
REPOS_BACKUP = _f(BACKUPS_DIR, "repos.backup.csv")

# ------------------------------------------------------------------ labels
LABEL_SHEET = _f(LABEL_SHEETS_DIR, "label_sheet.xlsx")
LABEL_SAMPLE = _f(LABEL_SHEETS_DIR, "label_sample.csv")
GOLD_LABELS = _f(LABELS_DIR, "gold_labels.csv")


def label_sheet_for(name: str) -> str:
    """A labeller's own copy of the sheet: labels/sheets/label_sheet_<name>.xlsx"""
    return _f(LABEL_SHEETS_DIR, f"label_sheet_{name.lower()}.xlsx")


def agreement(round_: str) -> str:
    return _f(LABELS_DIR, f"agreement_{round_}.csv")


def adjudication(round_: str) -> str:
    return _f(LABELS_DIR, f"adjudication_{round_}.xlsx")


# ------------------------------------------------------------------ models
MODEL = _f(MODELS_CARDOEN_DIR, "model.joblib")
MODEL_TRAIN_ONLY = _f(MODELS_CARDOEN_DIR, "model_train_only.joblib")
MODEL_WITHOUT = _f(MODELS_CARDOEN_DIR, "model_without.joblib")
MODEL_COMBINED = _f(MODELS_COMBINED_DIR, "model_combined.joblib")
MODEL_COMBINED_TRAIN_ONLY = _f(MODELS_COMBINED_DIR, "model_combined_train_only.joblib")
SETFIT_MODEL = _f(MODELS_SETFIT_DIR, "setfit_categorizer")

# ------------------------------------------------------------------ results
RESULTS_OVERALL = _f(RESULTS_CARDOEN_DIR, "results_overall.csv")
RESULTS_PER_CATEGORY = _f(RESULTS_CARDOEN_DIR, "results_per_category.csv")
TEST_REPOS = _f(RESULTS_CARDOEN_DIR, "test_repos.csv")

RESULTS_OVERALL_COMBINED = _f(RESULTS_COMBINED_DIR, "results_overall_combined.csv")
RESULTS_PER_CATEGORY_COMBINED = _f(RESULTS_COMBINED_DIR, "results_per_category_combined.csv")
RESULTS_CALIBRATION = _f(RESULTS_COMBINED_DIR, "results_calibration.csv")
RESULTS_SIGNIFICANCE = _f(RESULTS_COMBINED_DIR, "results_significance.csv")
TEST_REPOS_COMBINED = _f(RESULTS_COMBINED_DIR, "test_repos_combined.csv")


def categorizer_result(name: str) -> str:
    """Any output of setfit_categorizer.py (oof_*, thresholds_*, categorizer_*, ...)."""
    return _f(RESULTS_CATEGORIZER_DIR, name)


def rq3_result(name: str) -> str:
    """Any output of adoption_regression.py."""
    return _f(RESULTS_RQ3_DIR, name)


def shap_result(name: str) -> str:
    """Any output of 5_metadata_model/shap_importance.py."""
    return _f(RESULTS_SHAP_DIR, name)


def code_result(name: str) -> str:
    """Any output of the code-model steps (7_code_model: snapshot checks, baselines, transformer, ...)."""
    return _f(RESULTS_CODE_DIR, name)


# ------------------------------------------------------------------ helpers
_SEARCH = [INTERIM_DIR, RAW_DIR, CONFIG_DIR, LABELS_DIR, LABEL_SHEETS_DIR, MODELS_CARDOEN_DIR,
           MODELS_COMBINED_DIR, RESULTS_CARDOEN_DIR, RESULTS_COMBINED_DIR, RESULTS_CATEGORIZER_DIR]


def find(path: str) -> str:
    """Resolve a user-supplied file argument: as given if it exists, else look the bare file name
    up in the project folders (so `--cardoen-labels repo_category_matrix_setfit.csv` still works)."""
    if path is None or Path(path).exists() or FLAT:
        return path
    for d in _SEARCH:
        cand = Path(d) / Path(path).name
        if cand.exists():
            return str(cand)
    return path
