# Replication package

This guide maps each result in the report, *A Pilot Study of a CI/CD Recommendation Tool for GitHub
Security Actions*, to the script that produces it and the file it writes. The project
[README](../README.md) describes the folder layout and the full pipeline; this file covers only what you
need to reproduce the report.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GITHUB_TOKEN=...   # needed only for steps that call the GitHub API (marked "API" below)
```

All scripts use absolute paths from `src/lib/paths.py`, so they can be run from any folder. Paths in the
tables below are relative to `src/pipeline/` (scripts) or the project root (outputs).

## What the package contains

| Folder | Contents | In the package? |
|---|---|---|
| `src/`, `app/`, `tests/` | all code | yes |
| `labels/` | the 300 hand-labelled actions, both annotators' sheets, agreement and adjudication | yes |
| `data/config/` | hand-maintained inputs (category overrides, extra actions, Semgrep rules) | yes |
| `data/raw/` | scraped Marketplace catalogue, dependents, workflow histories (1.7 GB) | yes |
| `data/interim/` | tables built by the pipeline (4.5 GB); lets you skip the API steps | yes |
| `data/embeddings/` | CodeT5+ file vectors (2.1 GB); lets you skip `embed_files.py` (GPU) | yes |
| `models/` | trained categorizer, metadata and code models | yes |
| `results/` | every table and figure behind the report | yes |
| `data/cache/`, `data/fallback_*`, `archive/`, `backupcode/` | API caches and backups | no |

The Cardoen et al. workflow dataset (`data/raw/workflows.*`) is the 2026-05-22 Zenodo release
(https://zenodo.org/records/20340547). Download it from there if it is not included.

## Report section to script

### RQ1: adoption and actual use (Section III, Figs. 1 to 8)

> TODO (Abdul): the RQ1 usage check and figure scripts are not in this repository yet. Add them under
> `src/pipeline/3_dependents/` and fill in this table after the RQ1 re-run.

| Result | Script | Output |
|---|---|---|
| Marketplace catalogue (API) | `1_marketplace/scrape_security_actions.py`, `scrape_listing_details.py`, `fetch_repo_metadata.py`, `build_actions_dataset.py` | `data/interim/actions_dataset.csv` |
| Dependents (API) | `3_dependents/code_search_dependents.py`, `build_dependents_dataset.py` | `data/interim/deps_clean.csv` |
| Usage check, Figs. 1 to 8 | TODO | TODO |

### RQ2: categories (Section IV)

| Result | Script | Output |
|---|---|---|
| Label sheets | `4_categorizer/make_label_sheet.py` | `labels/sheets/` |
| Cohen's κ, agreement, reference set | `4_categorizer/label_agreement.py agree`, then `gold` | `labels/agreement_all.csv`, `labels/gold_labels.csv` |
| Keyword baseline, TF-IDF + keywords, SetFit (5-fold) | `4_categorizer/setfit_categorizer.py evaluate`, `tune` | `results/categorizer/categorizer_tuned_overall.csv`, `categorizer_bootstrap.csv` |
| Labelled catalogue | `4_categorizer/setfit_categorizer.py predict` | `data/interim/actions_setfit.csv` |

### RQ3: repository characteristics (Section V)

| Result | Script | Output |
|---|---|---|
| Snapshots and features (API) | `2_usage_data/build_usage_table.py`, `pick_negative_cutoffs.py`, `fetch_repo_features.py` | `data/interim/repos.csv`, `repo_features.jsonl` |
| Mixed-effects and owner-clustered models, odds-ratio heatmap figure | `6_rq3_associations/adoption_regression.py` | `results/rq3_associations/` (`odds_ratio_heatmap.png` is copied to `docs/rq3_odds_ratio_heatmap.png`) |
| Keyword-label robustness check | `6_rq3_associations/adoption_regression.py --labels repo_category_matrix.csv` | `results/rq3_associations/` (move to `rq3_associations_keywords/`) |

The script always writes to `results/rq3_associations/`, so back up the main run before the keyword run, then move the keyword output to `rq3_associations_keywords/` and restore the main run. Use a backup folder name that does not exist yet: `cp -r` into an existing folder nests the copy inside it.

The report's RQ3 numbers come from the 17 December run on all 26,337 repositories in
`data/interim/repo_features.jsonl` (the 10,000 random non-adopters plus the RQ4 code sample's date-matched
non-adopters). `results/rq3_associations_dec2/` and `rq3_associations_keywords_dec2/` keep the earlier runs on 23,065 repositories (`rq3_associations_tfidf/` is an identical copy of the former), before the code
sample's non-adopters were added; the report's sampling threat compares the two. The mixed model does not fully
converge for every category, so repeated runs can differ slightly (139 to 143 significant associations); the
owner-clustered model is exactly reproducible.
### RQ4: code-based recommender (Sections VI and VII)

All RQ4 numbers in the report come from the 70/20/10 holdout, written to
`results/code_model/bigger_set_take2/`.

| Result | Script | Output |
|---|---|---|
| Code snapshots (API) | `7_code_model/fetch_snapshots.py`, `check_snapshots.py`, `build_code_sample.py` | `data/interim/snapshots.csv`, `code_sample.csv` |
| Six scanners | `7_code_model/run_detectors.py` | `data/interim/detector_findings.jsonl` |
| File cap pilot (Section VI-C) | `7_code_model/check_file_cap.py` | `results/code_model/file_cap_overall.csv` |
| CodeT5+ embeddings (GPU) | `7_code_model/embed_files.py` (or `embed_files_modal.py`) | `data/embeddings/codet5p_256/` |
| Baselines (Table I) | `7_code_model/baselines.py --splits holdout` | `bigger_set_take2/baselines/overall.csv` |
| Transformer (Tables I to III) | `7_code_model/train_transformer.py --splits holdout --seeds 3` | `bigger_set_take2/transformer/overall.csv`, `per_category.csv`, `vs_baselines.csv` |
| Feature ablation (Table IV) | `7_code_model/feature_ablation.py run --holdout`, then `summary --holdout` | `bigger_set_take2/ablation/ablation_summary.md` |
| Learning curve (Section VII-D) | `7_code_model/baselines.py --learning-curve` and `train_transformer.py --splits holdout --learning-curve` | `bigger_set_take2/learning_curve/` |
| Dependents experiment (Section VII-D) | `7_code_model/train_transformer.py --with-deps --splits holdout --seeds 3` | `bigger_set_take2/transformer_with_deps/vs_cardoen_only.csv` |
| Explanations (Section VII-E) | `7_code_model/explanations.py --holdout` | `bigger_set_take2/explanations/faithfulness_by_split.csv`, `kind_importance.csv` |
| Final model for the tool | `7_code_model/train_final_model.py` | `models/code_model/transformer_final.pt` |

Training uses three seeds on a laptop GPU (Apple `mps`). Results on other hardware can differ in the
third decimal place.

## The recommender tool

```bash
.venv/bin/streamlit run app/app.py                                   # web demo
python src/pipeline/7_code_model/recommend_code.py owner/repo        # terminal (API)
```

The tool scores a public repository at its latest commit, or at a commit you give. It drops categories the
repository already covers or that score below 0.05, shows the top three, and picks an action in each
category by the trust ranking. It never runs the repository's code.

## Checking the code

```bash
.venv/bin/python tests/check_refactor.py          # offline: imports, models, reproduced results, app (~3 min)
```
