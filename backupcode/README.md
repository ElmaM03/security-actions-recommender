# Security GitHub Actions: adoption and recommendation pipeline

## Layout

```
src/                 code (every data path lives in src/paths.py)
  paths.py           single source of truth for file locations
  recommender.py     recommendation logic shared by step 07 and the web app
  explain.py         SHAP explanations of the GBM model (shared by the recommender and step 11b)
  repo_features.py   shared GitHub snapshot -> feature code (used by 05, 07)
  a_marketplace/     00-03  scrape the Marketplace security category, build the action catalogue
  b_cardoen_model/   04-07  usage table from the workflow dataset, first model, recommender
  c_dependents/      08-10  code-search dependents dataset
  d_combined_model/  11-12  need scores and combined model
  e_categorizer/     13-15  hand labelling and SetFit categorizer (+ modal_run.py for GPUs)
  f_associations/    16     RQ3 regression: repo characteristics vs adoption per category
data/
  raw/               scraped or downloaded inputs; never edit by hand
  cache/             API caches (cs_cache/, deps_*_cache, scanner_evidence); safe to delete
  interim/           built by the pipeline and read by later steps
  config/            hand-maintained: extra_actions.json, category_overrides.json
labels/              gold_labels.csv, adjudication/agreement files; sheets/ = labelling workbooks
models/              cardoen/, combined/, setfit/
results/
  cardoen_model/     step 06 output (results_overall*.csv, test_repos.csv)
  combined_model/    latest/ = most recent step 11 run; runs/<name>/ = saved experiment runs
  categorizer/       step 15 output (oof_*, thresholds_*, categorizer_*)
  rq3_associations/  step 16 output (odds_ratios.csv, model_summary.csv, odds_ratio_heatmap.png)
  shap/              step 11b output (shap_importance.csv, shap_heatmap.png, shap_beeswarm_*.png, shap_vs_rq3.csv)
app/app.py           Streamlit web demo (Recommend + Backtest tabs)
docs/examples/       saved repo snapshots for offline demos (*_features.json)
archive/             backups, exact duplicates and scraper debug pages; not used by any script
```

Scripts use absolute paths from `src/paths.py`, so you can run them from any folder:

```bash
source .venv/bin/activate
python src/d_combined_model/11_train_combined.py --split time
```

A bare file name given as an argument is looked up in the project folders, so
`--cardoen-labels repo_category_matrix_setfit.csv` finds `data/interim/repo_category_matrix_setfit.csv`.

**Saving an experiment run:** step 11 always writes to `results/combined_model/latest/`. To keep a run,
copy that folder to `results/combined_model/runs/<name>/`.

## Pipeline (run order, with main inputs and outputs)

| Step | Script | Reads | Writes |
|---|---|---|---|
| 00 | `a_marketplace/00_scrape_security_actions.py` | Marketplace website | `raw/marketplace_security.json` |
| 01 | `a_marketplace/01_scrape_listing_details.py` | `raw/marketplace_security.json` | `raw/listing_details.jsonl` |
| 01b | `a_marketplace/01b_fix_verified.py` | `raw/marketplace_verified.json` | updates `raw/listing_details.jsonl` (backup in `archive/backups/`) |
| 02 | `a_marketplace/02_fetch_repo_metadata.py` | `raw/listing_details.jsonl` | `raw/repo_metadata.jsonl` |
| 03 | `a_marketplace/03_build_dataset.py` | raw marketplace files, `config/category_overrides.json` | `interim/actions_dataset.{csv,jsonl}` |
| 04 | `b_cardoen_model/04_build_usage_table.py` | `raw/workflows.*`, actions dataset | `interim/usage_events.csv`, `repos.csv`, `repo_*_matrix.csv` |
| 04b | `b_cardoen_model/04b_pick_negative_cutoffs.py` | `interim/repos.csv`, `raw/workflows.csv.gz` | updates `interim/repos.csv` |
| 05 | `b_cardoen_model/05_fetch_repo_features.py` | `interim/repos.csv` | `interim/repo_features.jsonl` |
| 06 | `b_cardoen_model/06_train_model.py` | repo features, category matrix | `models/cardoen/`, `results/cardoen_model/` |
| 06b | `b_cardoen_model/06b_train_without.py` | same as 06 | `models/cardoen/model_without.joblib` |
| 07 | `b_cardoen_model/07_recommend.py owner/repo` | `models/combined/` (falls back to `models/cardoen/`), `interim/actions_setfit.csv` | prints recommendations |
| 08 | `c_dependents/08_code_search_dependents.py search/enrich/merge` | `raw/actions1.csv`, `raw/dependents1.csv` | `raw/cs_*`, `interim/dependents_merged.csv` |
| 09 | `c_dependents/09_build_dependents_dataset.py clean/adopt` | `interim/dependents_merged.csv` | `interim/deps_clean.csv`, `deps_usage_events.csv`, `deps_repos.csv` |
| 10 | `c_dependents/10_filter_deps_strict.py` | `interim/deps_repo_features.jsonl` | `interim/deps_repo_features_strict.jsonl` |
| 12 | `d_combined_model/12_need_scores.py` | repo features, `cache/scanner_evidence.jsonl` | `interim/need_scores.csv`, `need_evidence.jsonl` |
| 11 | `d_combined_model/11_train_combined.py` | features, labels, need scores | `models/combined/`, `results/combined_model/latest/` |
| 11b | `d_combined_model/11b_shap_importance.py` | `models/combined/model_combined_train_only.joblib`, test repos | `results/shap/` |
| 13 | `e_categorizer/13_make_label_sheet.py` | actions dataset | `labels/sheets/label_sheet.xlsx` |
| 14 | `e_categorizer/14_label_agreement.py agree/gold` | `labels/sheets/label_sheet_*.xlsx` | `labels/agreement_*.csv`, `adjudication_*.xlsx`, `gold_labels.csv` |
| 15 | `e_categorizer/15_setfit_categorizer.py evaluate/tune/predict/relabel` | `labels/gold_labels.csv` | `results/categorizer/`, `interim/actions_setfit.csv`, `*_setfit.csv` |
| 16 | `f_associations/16_adoption_regression.py` | repo features, `interim/repo_category_matrix_setfit.csv` | `results/rq3_associations/` |

Step 12 (`rules`) must run before step 11 when you use `--pu-level`.

## Demo: recommending actions for a repo

Step 07 uses the combined model from step 11 (trained on the TF-IDF + keywords hybrid labels) and
picks actions using the same hybrid catalogue labels. Hand-curated actions in
`data/config/extra_actions.json` keep their curated categories.

Each recommended category is explained with SHAP (`src/explain.py`): the features of that repo that pushed
its score up. `--explain` also lists the features pushing it down. Without `shap` installed, the reasons fall
back to fixed rules. For overall feature importance per category, run step 11b.

```bash
python src/b_cardoen_model/07_recommend.py python-attrs/attrs --features-json docs/examples/demo_attrs_features.json   # offline
python src/b_cardoen_model/07_recommend.py python-attrs/attrs --features-json docs/examples/demo_attrs_features.json --explain
GITHUB_TOKEN=... python src/b_cardoen_model/07_recommend.py owner/repo                                                # live
GITHUB_TOKEN=... python src/b_cardoen_model/07_recommend.py owner/repo --before-adoption                              # backtest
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

The app and step 07 use the same code (`src/recommender.py`), so they always give the same answers.
Run it on your own machine only; don't host it publicly with your token.

## Running step 15 on Modal GPUs

```bash
.venv-modal/bin/python src/e_categorizer/modal_run.py evaluate --models setfit --iterations 10
```

Credentials come from `.env` (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`). The container runs the script in
"flat" mode (`SOFTENG_FLAT=1`, every file in one folder), and outputs are downloaded to the folders listed above.

## Environments

- `.venv` (Python 3.9): everything except Modal. `pip install -r requirements.txt`
- `.venv-modal` (Python 3.14): only `modal_run.py`. See `requirements-modal.txt`.
