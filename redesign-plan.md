# Redesign plan: GitHub security Actions recommender (Elma + Abdul)

Written 2026-12-08. Replaces the old Stage 0/1/2 design described in claude/project-state.md once agreed.

## Why we're redesigning
Prof's criticisms of the old model (58 metadata features → per-category HistGradientBoosting → trust ranker):
- It never reads code. `7_recommend.py` turns a repo into one row of 58 numbers (`x = np.array([[float(f.get(c) or 0) for c in fcols]])`), so explanations can only say things like "~0 stars".
- Recommendations are generic. Popularity alone gets MRR 0.640 vs GBM 0.748, so mostly it suggests "what everyone adopts". Also Stage 0 in 7_recommend only outputs need level 0 or 2 (`"level": 2 if applies else 0`), so scanner evidence (level 3) never reaches the tool.
- Empty repos still get recommendations. Missing features become 0 and look like a tiny real repo; `--min-score 0.05` is too low.
- Stars/forks skew results. They predict adoption, not need, and the dependents set was filtered to ≥10 stars, so 0-star repos are out of distribution.
- Same runtime for every repo, because fetch makes a fixed set of API calls and never reads code.
- The 58 features were hand-picked for being cheap to fetch; RQ2 was meant to justify them but isn't done.
- No intent recognition (web app vs library vs CLI vs infra vs homework).
- Core issue: it was trained on "who adopts", not "who needs".

## Cardoen dataset (MSR 2024, Cardoen, Mens, Decan; Zenodo 10.5281/zenodo.10259013)
- Workflow-file commit histories only (160K+ histories, 32K+ repos, 1.5M+ versions) plus workflows.csv.gz metadata.
- No source code, README, Dockerfiles or manifests. Only repos that use GitHub Actions at all.
- Several versions exist (incl. 2026-05-22); check which one we used.

## Decided direction (we can drop the old model; slow is fine if strongly tailored)
1. **Data steps** (mostly built; extend):
   - Action features → actions.csv (1_scrape_listing_details, 2_fetch_repo_metadata; add contributors and issue/PR counts).
   - Dependents → 4 CSVs: all / true (has `uses: action` in a workflow) / false / unknown (8, 9, 10 do most of this).
   - NEW: for false dependents, walk history to find when the action was added and removed. Note ~25% of listed dependents are package users, not workflow users.
   - Categories: 300-action gold set; report κ 0.55 blind / 0.88 post-reconciliation. Categorise with the TF-IDF+keywords hybrid (F1 0.677), not Marketplace tags.
2. **Gate:** no recommendation if there's nothing to secure (no real source, manifests, IaC or workflows) or the repo is less complex than real true dependents. Don't refuse just because the README is missing; infer intent from code.
3. **Fetch repo content ourselves at the right snapshot:** adopters at the parent of the first-adoption commit, non-adopters at `cutoff_commit` from 4b_pick_negative_cutoffs.py (matched_date / random_commit). Never the current HEAD, or the model learns snapshot date. Shallow fetch:
   ```bash
   git init -q
   git remote add origin https://github.com/OWNER/REPO.git
   git fetch -q --depth 1 --filter=blob:limit=1m origin <sha>
   git checkout -q FETCH_HEAD
   ```
   Log missing/renamed/private repos (attrition). Keep only derived features and delete checkouts. Check how many "non-adopters" adopted later.
4. **Model: hierarchical transformer.**
   - Each file → frozen code encoder (CodeT5+ embedding or UniXcoder, not raw CodeBERT, which is 512 tokens and not an embedding model) + file type + detector findings in that file (osv-scanner limited to snapshot-dated advisories, gitleaks, Semgrep, hadolint/checkov, zizmor).
   - [REPO] token + file vectors → small transformer (2–4 layers), cap ~256–512 files (manifests, configs, workflows, README first).
   - Two heads trained together: intent (web app/API, library, CLI, mobile, infra/IaC, ML/data, docs, config/learning) and security categories (multi-label).
   - Optional masked-file pretraining on unlabelled repos (the useful form of the autoencoder idea).
   - Optional import-graph attention bias (graph transformer). A pure GNN was considered; a transformer is more flexible and doesn't depend on fragile edge extraction.
   - No stars/forks.
5. **Likeness:** for each category, average cosine similarity between the repo vector and its 10 nearest true dependents in that category. Final rank = model score blended with likeness. Likeness also supplies "similar repos that use this".
6. **Stage 2 action choice:** keep 16_action_ranker (trust features), rerun on the new category output.
7. **Explanations:** attention to files ("mainly because of api/routes.py, Dockerfile, deploy.yml"), checked by removing the top file and seeing whether the score drops, plus detector findings with file paths.

## Evaluation / ablation
Old GBM (58 features) → keyword likeness score (hand formula: README keywords + language + actions used + code similarity) → GBM on mean-pooled file vectors + findings → transformer → + masked pretraining → + graph bias.
Same splits (owner, temporal), plus RQ4 human relevance judgments (~100 repos, both authors, blind). Also plot runtime vs lines of code.

## Open items
- Project deadline not yet stated; it decides how much of the transformer work fits.
- Intent labels: hand-label ~300 repos (both authors, blind κ), with code rules as weak labels.
- Training target is still "adopted later"; RQ4 measures need.
- Scale: stratified sample of ~3–5k repos, run on Modal (setfit_categorizer_modal.py).

## Next step
Write fetch_snapshots.py: read cutoff_commit for adopters, non-adopters and dependents (repos.csv, deps_repos.csv), shallow-fetch each commit, extract file list/types, log failures, resumable. Then add embeddings and detector findings per file.

## Constraints
Public repos only. Never put the GitHub token or Elma's email in any file, script or message (token is only exported in Terminal). Give exact Mac Terminal commands in run order. Explain plainly and show the code being explained.
