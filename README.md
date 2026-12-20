# Security GitHub Actions: adoption and recommendation pipeline

Code and data for the report *A Pilot Study of a CI/CD Recommendation Tool for GitHub Security Actions*.

**To reproduce the report's results, start with [docs/REPLICATION.md](docs/REPLICATION.md).** It maps each table and
figure in the report to the script that produces it and the file it writes. This README describes the folder layout,
the full pipeline, the data and the web demo.

## Layout

The pipeline scripts are grouped into stage folders, numbered in the order the stages run. Within a
stage, the run order is the order of the table under "Pipeline". Code that more than one script needs
lives in `src/lib/` as ordinary importable modules.

```
src/
  lib/                     shared modules (scripts add src/lib/ to the import path)
    paths.py               single source of truth for every data, model and result path
    repo_features.py       GitHub snapshot -> metadata features (`fetch_repo_features.py`, `recommend_metadata.py`)
    recommender.py         metadata recommender, shared by `recommend_metadata.py` and the web app
    explain.py             SHAP explanations of the GBM model (recommender and `shap_importance.py`)
    snapshot.py            fetch a repo's code at a commit and label its files (snapshot, scanner and embedding scripts)
    detectors.py           the six security scanners (`run_detectors.py` and the live code recommender)
    code_embed.py          file selection + CodeT5+ embeddings (`check_file_cap.py`, `embed_files*.py`)
    code_features.py       code-model rows, labels, repo table and metrics (`baselines.py` onwards)
    file_transformer.py    the file-level transformer (torch.nn.TransformerEncoder) + training (`train_transformer.py` onwards)
    code_recommender.py    live code-based recommender (`recommend_code.py` and the web app)
  pipeline/
    1_marketplace/         scrape the Marketplace security category, build the action catalogue
    2_usage_data/          usage table from the workflow dataset, snapshot dates, repo features
    3_dependents/          code-search dependents dataset
    4_categorizer/         hand labelling and SetFit categorizer (+ *_modal.py for GPUs)
    5_metadata_model/      metadata models: Cardoen GBM, need scores, combined model, SHAP, recommender
    6_rq3_associations/    RQ3 regression: repo characteristics vs adoption per category
    7_code_model/          code-based model: snapshots, scanners, embeddings, baselines, transformer,
                           explanations, final model, live recommender, human judgment study
data/
  raw/               scraped or downloaded inputs; never edit by hand
  cache/             API caches (cs_cache/, deps_*_cache, scanner_evidence); safe to delete
  interim/           built by the pipeline and read by later steps
  config/            hand-maintained: extra_actions.json, category_overrides.json, semgrep_rules.yml
  embeddings/        `embed_files.py` output (file vectors)
labels/              gold_labels.csv, adjudication/agreement files; sheets/ = labelling workbooks; rq4/ = `human_judgment.py`
models/              cardoen/, combined/, setfit/, code_model/ (`train_final_model.py`)
results/
  cardoen_model/     `train_cardoen_model.py` output (results_overall*.csv, test_repos.csv)
  combined_model/    latest/ = most recent `train_combined_model.py` run; runs/<name>/ = saved experiment runs
  categorizer/       `setfit_categorizer.py` output (oof_*, thresholds_*, categorizer_*)
  rq3_associations/  `adoption_regression.py` output (odds_ratios.csv, model_summary.csv, odds_ratio_heatmap.png)
  shap/              `shap_importance.py` output (shap_importance.csv, shap_heatmap.png, shap_beeswarm_*.png, shap_vs_rq3.csv)
  code_model/        code-model outputs; bigger_set_take2/ = the 70/20/10 holdout runs behind the report
app/app.py           Streamlit web demo (Recommend + Backtest + Code model tabs)
docs/REPLICATION.md  replication guide: report result -> script -> output file
docs/examples/       saved repo snapshots for offline demos (*_features.json)
archive/             backups, exact duplicates and scraper debug pages; not used by any script
tests/               check_refactor.py: one script that checks the code (see "Checking the code")
```

Scripts use absolute paths from `src/lib/paths.py`, so you can run them from any folder:

```bash
source .venv/bin/activate
python src/pipeline/5_metadata_model/train_combined_model.py --split time
```

A bare file name given as an argument is looked up in the project folders, so
`--cardoen-labels repo_category_matrix_setfit.csv` finds `data/interim/repo_category_matrix_setfit.csv`.

**Saving an experiment run:** `train_combined_model.py` always writes to `results/combined_model/latest/`. To keep a run,
copy that folder to `results/combined_model/runs/<name>/`.

## Data

`data/`, `models/` and `results/` are not in the repository, except for the training and testing tables listed below.

**Raw workflow data.** The models are trained on the workflow-history dataset of Cardoen, Mens and Decan (MSR 2024),
2026-05-22 release: https://zenodo.org/records/20340547. Download `workflows.csv.gz` and `workflows.tar.gz` from
there into `data/raw/`. They are too large for GitHub (297 MB and 1.3 GB).

**Training and testing tables in the repository.** These are built from the Cardoen data by the pipeline and define
which repositories, snapshots and labels each model uses:

| File | What it holds |
|---|---|
| `data/interim/repos.csv` | one row per repository: workflow dates, first security adoption, snapshot (cutoff) commit |
| `data/interim/repo_action_matrix.csv` | which security Actions each repository adopted (0/1) |
| `data/interim/repo_category_matrix_setfit.csv` | which security categories each repository adopted (0/1); the labels for the code model |
| `data/interim/code_sample.csv` | the code-model sample: snapshot commit, label and group per repository; the 70/20/10 train/test/backtest split is drawn from it with a fixed seed (`holdout_splits` in `src/lib/code_features.py`) |
| `results/cardoen_model/test_repos.csv` | the test repositories of the metadata (Cardoen) model and their adopted categories |

The code model also needs the repository snapshots and file embeddings (about 6 GB), which are rebuilt by
`7_code_model/fetch_snapshots.py` and `embed_files.py`. See [docs/REPLICATION.md](docs/REPLICATION.md).

## Pipeline (run order, with main inputs and outputs)

Rows are in run order. Paths are relative to `src/pipeline/`; every script's docstring explains its options.

| Script | Reads | Writes |
|---|---|---|
| `1_marketplace/scrape_security_actions.py` | Marketplace website | `raw/marketplace_security.json` |
| `1_marketplace/scrape_listing_details.py` | `raw/marketplace_security.json` | `raw/listing_details.jsonl` |
| `1_marketplace/fix_verified.py` | `raw/marketplace_verified.json` | updates `raw/listing_details.jsonl` (backup in `archive/backups/`) |
| `1_marketplace/fetch_repo_metadata.py` | `raw/listing_details.jsonl` | `raw/repo_metadata.jsonl` |
| `1_marketplace/build_actions_dataset.py` | raw marketplace files, `config/category_overrides.json` | `interim/actions_dataset.{csv,jsonl}` |
| `2_usage_data/build_usage_table.py` | `raw/workflows.*`, actions dataset | `interim/usage_events.csv`, `repos.csv`, `repo_*_matrix.csv` |
| `2_usage_data/pick_negative_cutoffs.py` | `interim/repos.csv`, `raw/workflows.csv.gz` | updates `interim/repos.csv` |
| `2_usage_data/fetch_repo_features.py` | `interim/repos.csv` (or `--repos deps_repos.csv --out deps_repo_features.jsonl` after `build_dependents_dataset.py`) | `interim/repo_features.jsonl` |
| `3_dependents/code_search_dependents.py search/enrich/merge` | `raw/actions1.csv`, `raw/dependents1.csv` | `raw/cs_*`, `interim/dependents_merged.csv` |
| `3_dependents/build_dependents_dataset.py clean/adopt` | `interim/dependents_merged.csv` | `interim/deps_clean.csv`, `deps_usage_events.csv`, `deps_repos.csv` |
| `3_dependents/filter_deps_strict.py` | `interim/deps_repo_features.jsonl` | `interim/deps_repo_features_strict.jsonl` |
| `4_categorizer/make_label_sheet.py` | actions dataset | `labels/sheets/label_sheet.xlsx` |
| `4_categorizer/label_agreement.py agree/gold` | `labels/sheets/label_sheet_*.xlsx` | `labels/agreement_*.csv`, `adjudication_*.xlsx`, `gold_labels.csv` |
| `4_categorizer/setfit_categorizer.py evaluate/tune/predict/relabel` | `labels/gold_labels.csv` | `results/categorizer/`, `interim/actions_setfit.csv`, `*_setfit.csv` |
| `5_metadata_model/train_cardoen_model.py` | repo features, category matrix | `models/cardoen/`, `results/cardoen_model/` |
| `5_metadata_model/train_cardoen_without.py` | same as `train_cardoen_model.py` | `models/cardoen/model_without.joblib` |
| `5_metadata_model/need_scores.py scan/rules` | repo features, `cache/scanner_evidence.jsonl` | `interim/need_scores.csv`, `need_evidence.jsonl` |
| `5_metadata_model/train_combined_model.py` | features, labels, need scores | `models/combined/`, `results/combined_model/latest/` |
| `5_metadata_model/shap_importance.py` | `models/combined/model_combined_train_only.joblib`, test repos | `results/shap/` |
| `5_metadata_model/recommend_metadata.py owner/repo` | `models/combined/` (falls back to `models/cardoen/`), `interim/actions_setfit.csv` | prints recommendations |
| `6_rq3_associations/adoption_regression.py` | repo features, `interim/repo_category_matrix_setfit.csv` | `results/rq3_associations/` |
| `7_code_model/fetch_snapshots.py` | `interim/repos.csv`, `deps_repos.csv` | `interim/snapshots.csv` |
| `7_code_model/check_snapshots.py` | snapshots | `results/code_model/snapshot_checks/` |
| `7_code_model/build_code_sample.py` | snapshots, strict filter (`filter_deps_strict.py`) | `interim/code_sample.csv` |
| `7_code_model/run_detectors.py` (local) or `run_detectors_modal.py` (Modal CPUs) | code sample | `interim/detector_runs.csv`, `detector_findings.jsonl` |
| `7_code_model/check_file_cap.py` | snapshot file lists | file-cap table in `results/code_model/` |
| `7_code_model/embed_files.py` (local) or `embed_files_modal.py` (Modal GPUs) | code sample | `data/embeddings/<model>_<max_files>/` |
| `7_code_model/baselines.py --splits holdout` | code sample, findings, embeddings, labels | `results/code_model/bigger_set_take2/baselines/` (default owner/temporal splits: `results/code_model/baselines/`; `--learning-curve`: `bigger_set_take2/learning_curve/`) |
| `7_code_model/train_transformer.py --splits holdout --seeds 3` | same as `baselines.py` | `results/code_model/bigger_set_take2/transformer/` (`--with-deps`: `transformer_with_deps/`; default owner/temporal splits: `results/code_model/transformer[_<tag>]/`) |
| `7_code_model/feature_ablation.py run/summary --holdout` | runs `train_transformer.py` with fewer inputs | `results/code_model/bigger_set_take2/ablation/` (without `--holdout`: `results/code_model/ablation/`) |
| `7_code_model/explanations.py --holdout` | same as `train_transformer.py` | `results/code_model/bigger_set_take2/explanations/` (without `--holdout`: `results/code_model/explanations/`) |
| `7_code_model/train_final_model.py` | same as `train_transformer.py` | `models/code_model/transformer_final.pt` |
| `7_code_model/recommend_code.py owner/repo` | final model, live repo code | prints recommendations |
| `7_code_model/human_judgment.py make/analyse` | `train_transformer.py` out-of-fold scores | `labels/rq4/` |

The RQ4 numbers in the report come from the 70/20/10 holdout runs (`--splits holdout` / `--holdout`), written to
`results/code_model/bigger_set_take2/`. The default owner-CV and temporal runs are earlier experiments.

`need_scores.py` (`rules`) must run before `train_combined_model.py` when you use `--pu-level`.

## Checking the code

One script checks that the reorganised code still does what the original code did, and prints a
pass/fail table. Groups are added with flags; none of them changes `data/`, `models/` or `results/`.

```bash
.venv/bin/python tests/check_refactor.py                  # offline: imports, model, reproduced results, app (~3 min)
.venv/bin/python tests/check_refactor.py --live           # + live GitHub repo through scanners, embedding, model
.venv/bin/python tests/check_refactor.py --sandbox        # + steps that write data, run in a temporary copy
.venv/bin/python tests/check_refactor.py --modal          # + the two Modal runners (temporary copy; uses credit)
```

`GITHUB_TOKEN` enables the checks that need it; without it they are reported as skipped. The original
code's results that the check compares against are in `tests/reference/`.

## Demo: recommending actions for a repo

`recommend_metadata.py` uses the combined model from `train_combined_model.py` (trained on the TF-IDF + keywords hybrid labels) and
picks actions using the same hybrid catalogue labels. Hand-curated actions in
`data/config/extra_actions.json` keep their curated categories.

Each recommended category is explained with SHAP (`src/lib/explain.py`): the features of that repo that pushed
its score up. `--explain` also lists the features pushing it down. Without `shap` installed, the reasons fall
back to fixed rules. For overall feature importance per category, run `shap_importance.py`.

```bash
python src/pipeline/5_metadata_model/recommend_metadata.py python-attrs/attrs --features-json docs/examples/demo_attrs_features.json   # offline
python src/pipeline/5_metadata_model/recommend_metadata.py python-attrs/attrs --features-json docs/examples/demo_attrs_features.json --explain
GITHUB_TOKEN=... python src/pipeline/5_metadata_model/recommend_metadata.py owner/repo                                                # live
GITHUB_TOKEN=... python src/pipeline/5_metadata_model/recommend_metadata.py owner/repo --before-adoption                              # backtest
```

Pick backtest repos from `results/combined_model/latest/test_repos_combined.csv` (held out from training).
The old Cardoen-only demo: add `--bundle model.joblib --catalog-labels keyword`.

### Web app

```bash
.venv/bin/streamlit run app/app.py
```

Opens at http://localhost:8501.
- **Recommend tab:** type `owner/repo`; this needs a GitHub token, entered in the sidebar or set as
  `GITHUB_TOKEN`. Or pick a saved example, which works offline. After a live lookup, "Save as an
  offline example" writes the snapshot to `docs/examples/`, so you can prepare demo repos in advance.
- **Backtest tab:** pick one of about 2,500 held-out repos. The app shows what the model would have
  recommended just before the repo's first security action, next to what the repo actually adopted.
  It runs offline from saved snapshots.

The app and `recommend_metadata.py` use the same code (`src/lib/recommender.py`), so they always give the same answers.
Run it on your own machine only; don't host it publicly with your token.

## Running `setfit_categorizer.py` on Modal GPUs

```bash
.venv-modal/bin/python src/pipeline/4_categorizer/setfit_categorizer_modal.py evaluate --models setfit --iterations 10
```

Credentials come from `.env` (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`). The container runs the script in
"flat" mode (`SOFTENG_FLAT=1`, every file in one folder), and outputs are downloaded to the folders listed above.

## Environments

- `.venv` (Python 3.9): everything except Modal. `pip install -r requirements.txt`
- `.venv-modal` (Python 3.14): only `setfit_categorizer_modal.py`. See `requirements-modal.txt`.
