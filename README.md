# Security GitHub Actions: adoption and recommendation pipeline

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
  tools/                   one-off helpers, not part of the pipeline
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
  code_model/        code-model outputs (snapshot_checks/, baselines/, transformer*/, ablation/, explanations/, ...)
app/app.py           Streamlit web demo (Recommend + Backtest + Code model tabs)
docs/examples/       saved repo snapshots for offline demos (*_features.json)
archive/             backups, exact duplicates and scraper debug pages; not used by any script
backupcode/          copy of the code before the December 2026 reorganisation (see "Old file names")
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
| `7_code_model/run_detectors.py` | code sample | `interim/detector_runs.csv`, `detector_findings.jsonl` |
| `7_code_model/check_file_cap.py` | snapshot file lists | file-cap table in `results/code_model/` |
| `7_code_model/embed_files.py` (local) or `embed_files_modal.py` (Modal GPUs) | code sample | `data/embeddings/<model>_<max_files>/` |
| `7_code_model/baselines.py` | code sample, findings, embeddings, labels | `results/code_model/baselines/` |
| `7_code_model/train_transformer.py` | same as `baselines.py` | `results/code_model/transformer[_<tag>]/` |
| `7_code_model/feature_ablation.py run/summary` | runs `train_transformer.py` with fewer inputs | `results/code_model/ablation/` |
| `7_code_model/explanations.py` | same as `train_transformer.py` | `results/code_model/explanations/` |
| `7_code_model/train_final_model.py` | same as `train_transformer.py` | `models/code_model/transformer_final.pt` |
| `7_code_model/recommend_code.py owner/repo` | final model, live repo code | prints recommendations |
| `7_code_model/human_judgment.py make/analyse` | `train_transformer.py` out-of-fold scores | `labels/rq4/` |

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

## Old file names

Before the December 2026 reorganisation the scripts were numbered in the order they were written,
not the order they run, and lived in different folders. The original code is kept unchanged in `backupcode/` (to go back, copy
`backupcode/src` and `backupcode/app` over `src` and `app`; it expects to be at the project root).

| Old file | New file |
|---|---|
| `a_marketplace/00_scrape_security_actions.py` | `1_marketplace/scrape_security_actions.py` |
| `a_marketplace/01_scrape_listing_details.py` | `1_marketplace/scrape_listing_details.py` |
| `a_marketplace/01b_fix_verified.py` | `1_marketplace/fix_verified.py` |
| `a_marketplace/02_fetch_repo_metadata.py` | `1_marketplace/fetch_repo_metadata.py` |
| `a_marketplace/03_build_dataset.py` | `1_marketplace/build_actions_dataset.py` |
| `b_cardoen_model/04_build_usage_table.py` | `2_usage_data/build_usage_table.py` |
| `b_cardoen_model/04b_pick_negative_cutoffs.py` | `2_usage_data/pick_negative_cutoffs.py` |
| `b_cardoen_model/05_fetch_repo_features.py` | `2_usage_data/fetch_repo_features.py` |
| `c_dependents/08_code_search_dependents.py` | `3_dependents/code_search_dependents.py` |
| `c_dependents/09_build_dependents_dataset.py` | `3_dependents/build_dependents_dataset.py` |
| `c_dependents/10_filter_deps_strict.py` | `3_dependents/filter_deps_strict.py` |
| `e_categorizer/13_make_label_sheet.py` | `4_categorizer/make_label_sheet.py` |
| `e_categorizer/14_label_agreement.py` | `4_categorizer/label_agreement.py` |
| `e_categorizer/15_setfit_categorizer.py` | `4_categorizer/setfit_categorizer.py` |
| `e_categorizer/modal_run.py` | `4_categorizer/setfit_categorizer_modal.py` |
| `b_cardoen_model/06_train_model.py` | `5_metadata_model/train_cardoen_model.py` |
| `b_cardoen_model/06b_train_without.py` | `5_metadata_model/train_cardoen_without.py` |
| `d_combined_model/12_need_scores.py` | `5_metadata_model/need_scores.py` |
| `d_combined_model/11_train_combined.py` | `5_metadata_model/train_combined_model.py` |
| `d_combined_model/11b_shap_importance.py` | `5_metadata_model/shap_importance.py` |
| `b_cardoen_model/07_recommend.py` | `5_metadata_model/recommend_metadata.py` |
| `f_associations/16_adoption_regression.py` | `6_rq3_associations/adoption_regression.py` |
| `g_code_model/17_fetch_snapshots.py` | `7_code_model/fetch_snapshots.py` |
| `g_code_model/17b_check_snapshots.py` | `7_code_model/check_snapshots.py` |
| `g_code_model/17c_build_code_sample.py` | `7_code_model/build_code_sample.py` |
| `g_code_model/18_run_detectors.py` | `7_code_model/run_detectors.py` |
| `g_code_model/19b_check_file_cap.py` | `7_code_model/check_file_cap.py` |
| `g_code_model/19_embed_files.py` | `7_code_model/embed_files.py` |
| `g_code_model/19_embed_modal.py` | `7_code_model/embed_files_modal.py` |
| `g_code_model/20_baselines.py` | `7_code_model/baselines.py` |
| `g_code_model/21_train_transformer.py` | `7_code_model/train_transformer.py` |
| `g_code_model/21b_feature_ablation.py` | `7_code_model/feature_ablation.py` |
| `g_code_model/22_explanations.py` | `7_code_model/explanations.py` |
| `g_code_model/23a_train_final.py` | `7_code_model/train_final_model.py` |
| `g_code_model/23_recommend.py` | `7_code_model/recommend_code.py` |
| `g_code_model/26_human_judgment.py` | `7_code_model/human_judgment.py` |

The file-level transformer now uses PyTorch's built-in `nn.TransformerEncoder` instead of hand-written
blocks. The maths are identical; models saved before the change (`transformer_final.pt`) load as they are,
because `FileTransformer.load_state_dict` renames the old weights.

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
