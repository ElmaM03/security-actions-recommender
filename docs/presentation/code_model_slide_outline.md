# Code-model presentation: slide outline

Rough layout, ~22 main slides plus backup. All RQ4 numbers come from `docs/report.tex`, which matches `results/code_model/bigger_set_take2/`.
At about 1 minute per slide this runs 20–25 minutes. To cut time, merge slides 12+13 and slides 19+20.

---

## Part 1: Problem and research questions

### 1. Title
- *A Pilot Study of a CI/CD Recommendation Tool for GitHub Security Actions*: names, Trent University
- Optional subtitle: "Can a repository's code tell us which security Actions it needs?"

### 2. Problem statement
- GitHub Actions workflows are a supply-chain attack target (tj-actions/changed-files, 2025).
- The Marketplace Security category has ~3,150 actions. 60% have no known dependents, and many repos use none.
- A developer can't tell *which kind* of security tool fits *their* repo, and popularity sort doesn't answer that.
- Goal (one line): given a public repo, recommend the missing security **categories**, one trustworthy action per category, and the evidence behind each. Never run the repo's code.
- Visual: a repo goes in, three recommended categories come out, each with "why".

### 3. Research questions
- RQ1: Are listed dependents actually using security actions? (adoption vs. real use)
- RQ2: What kinds of security actions exist, and can we classify them automatically?
- RQ3: Which repo characteristics are associated with adopting each category?
- **RQ4 (focus of this talk): How well does a code-based model predict the categories a repo later adopts, compared with popularity, rules, similarity and metadata baselines?**
- Say out loud: RQ1–3 feed RQ4. RQ2 gives the label space and RQ3 shows that tailoring is worthwhile.

---

## Part 2: Related work (keep to 2 slides)

### 4. What others have done
Use a 3-column table: *area | examples | what's missing for us*
- Workflow security: Chembakottu & Robillard, Ma et al. (WorkflowBP), Fares et al. (9 scanners), Kubo et al. (338K repos, adoption barriers). These **detect problems or measure adoption** but don't say which tools suit a repo.
- Library recommenders: CrossRec, LibSeek, GRec, PyRec, plus popularity-bias work (Nguyen et al., Di Sipio et al.). These **rely on interaction history** and are prone to popularity bias.
- GitHub Action recommendation and classification: CIGAR, FLOWSTEP (workflow steps), Gavel (Action categorisation, where Security was hard), topic recommenders (MNB, HybridRec, LEGION). These are **general-purpose or step-level, not security-specific per repository**.

### 5. How our work differs
- We recommend from **repository context** (files, structure, scanner evidence), not from workflow-step text or co-usage history.
- **Security-specific** taxonomy (14 categories, κ = 0.88).
- **Temporal evaluation**: we predict what a repo *later* adopts from a snapshot taken *before* adoption, including a backtest on the newest repos.
- **Explanations** come from removal effects and scanner findings.
- We test popularity directly as a baseline, because prior work warns about popularity bias.

---

## Part 3: Background from RQ1–RQ3 (1 slide each, quick)

### 6. RQ1 in one slide: dependents ≠ users
- 28,814 dependent records. 84.4% actually reference the action, 15.2% don't.
- Takeaway: confirm adoption from workflow YAML, not the dependency graph.
- ⚠ The RQ1 numbers are provisional until the re-run. Check them before the talk.

### 7. RQ2 in one slide: the category space
- 14 security categories plus non-security. Two annotators labelled 300 actions, macro κ = 0.88.
- TF-IDF + keyword rules reach macro F1 0.68 vs. 0.62 for keywords alone. SetFit didn't help.
- This is why the model predicts **categories, not individual actions**: thousands of sparse actions, but a few well-defined needs.

### 8. RQ3 in one slide: adoption depends on what the repo is
- Show `docs/rq3_odds_ratio_heatmap.png`.
- Dockerfile gives OR 3.1 for container scanning. Releases give OR 1.44 for provenance/signing. Cloud deploy gives OR 2.8 for credential helpers. SECURITY.md is significant in 7 of 9 categories.
- Link to the next part: if visible repo traits predict adoption, a model that reads the repo should too.

---

## Part 4: The pipeline, in order, with the reason for each choice

Show one pipeline diagram (from `system_overview.excalidraw`) on slide 9, then highlight one box per slide.

### 9. Pipeline overview
Snapshot → gate → file selection → embed + scan → set Transformer → scores → filter + rank → pick action + explain

### 10. Step 1: Define the task as "predict later adoption"
- Snapshot = the **parent of the first commit that adds a security action**, so the adopted tool is never visible to the model.
- Non-adopters are snapshotted at **date-matched** commits (95% matched) so time can't stand in for the label.
- Targets: "will adopt anything" plus 8 categories (6 core, 2 low-data).
- Why exclude the others: IaC is handled by a Checkov rule, credential helpers are deployment plumbing rather than a security need, and malware and DAST have too few adopters.

### 11. Step 2: Data source, and why we ended up using only Cardoen et al.
- Chronology to tell: we also collected dependents for the whole security catalogue (~1,900 actions) and tried them as training data.
- Cardoen et al. (MSR'24, 2026-05-22 release) is the **only source that dates the first security action AND contains comparable non-adopters**.
- Why the dependents were dropped:
  1. They are all adopters, so they can't teach "adopt vs. not".
  2. Per-action caps distort the category mix (CodeQL: ~195K reported, ~4.3K kept). SAST is 24% of eligible dependents vs. 67% of Cardoen adopters.
  3. Only 355 pass our filters, about 1.7% of the training set.
  4. The experiment showed no consistent gain: core AUC changed by −0.001 on test and +0.005 on backtest, and backtest adoption AUC dropped 0.008.
- Final sample: 24,991 snapshots (12,261 adopters, 12,730 non-adopters, 17,887 owners, 2015–2025).
- Why 2026 is dropped: the partial last quarter is skewed toward adopters, so the date would act as a proxy for the label.

### 12. Step 3: Gate and file selection
- **Gate** (prof's request): no recommendation if the repo has no source, manifest, IaC or container files, or is tiny (below the adopters' 5th percentile in both LOC and file count).
- At most **256 files**, chosen by priority tier: (0) README, workflows, manifests, Dockerfiles, IaC and security config; (1) source files, round-robin across folders; (2) config and lockfiles; (3) a few tests and docs.
- Why: a pilot on 3,612 snapshots kept 99.4% of tier-0 files and 89% of source lines. Note that the ablation later showed 64 files is enough.

### 13. Step 4: Represent each file
- **Frozen CodeT5+ 110M** embedding (code and text share one space), with length-weighted averaging over 512-token windows.
  - Why frozen: with ~15K training repos, fine-tuning a 110M encoder would overfit and cost too much. Freezing keeps the trainable model small.
- Per-file metadata: kind, tier, language, size, depth.
- **Six static scanners**: Gitleaks, Semgrep, Hadolint, Checkov, zizmor, OSV-Scanner.
  - Why: each one provides evidence for a specific category, and none executes repo code.
  - Leakage control: OSV advisories published after the snapshot are discarded, and secrets are redacted.
- Plus one **repo-level table token** of 100 features (file/line counts by kind, language mix, findings by tool and severity).

### 14. Step 5: The model, a set Transformer
- Tokens: [REPO summary] + [TABLE] + up to 256 file tokens. Two Transformer layers, 4 heads, d = 128.
- **No positional encoding**: a repo is an unordered set of files.
- Why not just average the file vectors: one Dockerfile among 500 source files should be able to matter for container scanning. Pooled-embedding baselines (GBM-all) test whether this helps.
- Multi-label sigmoid heads read the summary token.

### 15. Step 6: Training choices
- Positively weighted BCE with w = clip(√(neg/pos), 1, 10). The square root boosts rare categories without the instability of full inverse frequency.
- **Logit shift of −log w** at inference, so probabilities are comparable across categories, which ranking needs. AUC is unchanged.
- AdamW, dropout 0.2, **random removal of 20% of files** per step, early stopping on an owner-grouped validation split, 3 seeds averaged. Hyperparameters were chosen on validation loss only.

### 16. Step 7: From scores to a recommendation
- Drop categories the repo already covers and scores below 0.05, then show the **top 3**.
- Choose an action within each category by **trust ranking**: verified creator, not archived, recent release, no paid or external account requirement.
- **Explanations** list the file kinds with the largest removal effect, their scanner findings, and the 3 most similar adopters from other owners.
- Demo slide: `docs/kubeflex_example.png`. kubestellar/kubeflex was snapshotted in Jan 2026, after training. All 3 recommendations were later adopted, and container scanning (ranked 4th) was adopted too.
- Optional: live demo of the web tool or CLI.

---

## Part 5: Evaluation method and ablations

### 17. Evaluation design
- **70/20/10 owner-grouped split**, so organisation templates can't leak across splits.
  - **Backtest** = the newest 10% (2,511 repos, from mid-2025), as a deployed model would meet them (prof's backtesting request).
  - **Test** = 20% of older rows (5,008), stratified on each repo's rarest category.
- Metrics:
  - **ROC-AUC** (core macro over the 6 categories) measures whether adopters are separated from non-adopters.
  - **MRR / Recall@3** measure the short list the developer sees.
  - Why both: popularity scores MRR 0.85 with AUC 0.5.
- 95% CIs from 300 bootstrap resamples. Model comparisons use a **paired bootstrap** on the same repos.

### 18. Baselines: each rules out one alternative explanation
| Baseline | Question it answers |
|---|---|
| Popularity | Is it just "everyone gets SAST"? |
| Date only | Is the model exploiting timing? |
| Rules (scanner → category) | Do scanners alone suffice? |
| Likeness (10 nearest adopters) | Is it just similarity to adopters? |
| GBM-table / GBM-all | Does the Transformer beat a simple model on the same inputs? |
| Meta / Meta-snap (our earlier metadata model) | Does code beat repo metadata? (Meta uses stars and forks collected *after* the snapshot) |

### 19. Ablation and robustness studies
- **Cumulative feature ablation** (prof's request): README only, then + language and size, then + file names and manifests, then + scanner findings, then + file contents.
- Removal variants: contents only, contents + findings.
- File cap of 64 or 128 instead of 256.
- Excluding adopters who adopted within 6 days of repo creation.
- Learning curve over 1K–10K rows, 3 repeats.
- Adding dependents to training.
- Explanation faithfulness: does attention track removal effects?

---

## Part 6: Results

### 20. Main results (Table I, simplified)
Show just these rows: Popularity, Rules, Meta-snap, Meta, GBM-all, Transformer.

| | Core AUC test | Core AUC backtest | MRR test |
|---|---|---|---|
| Popularity | 0.500 | 0.500 | 0.847 |
| Rules | 0.588 | 0.569 | 0.593 |
| Meta-snap | 0.734 | 0.654 | 0.871 |
| Meta | 0.772 | 0.674 | 0.873 |
| GBM-all | 0.769 | 0.699 | 0.877 |
| **Transformer** | **0.776** | **0.702** | 0.874 |

- Every learned model drops 0.07–0.10 on the backtest, so adoption behaviour drifts over time.

### 21. What's significant (paired bootstrap)
- vs. Meta-snap: **+0.041 test, +0.048 backtest**. Code beats the metadata available at the same time.
- vs. Meta: +0.004 on test (not significant), **+0.028 on backtest**. The full metadata model leans on stars and forks and degrades more.
- vs. GBM-all: within ±0.01, not significant. **Be upfront**: the Transformer is not better than boosting on the same inputs.
- Ranking: popularity is already at 0.847 MRR (SAST is usually adopted first). Learned models add only +0.02–0.03.

### 22. Per-category results
- Container scanning is the most predictable (0.855), consistent with RQ3's Dockerfile finding.
- Dependency updates is where code clearly beats metadata: 0.779 vs. 0.680 on test and 0.759 vs. 0.587 on backtest.
- Metadata leads slightly for SAST, dependency scanning and provenance, the categories tied to big popular projects.
- PR-AUC is 1.6–5.4× the base rate in every category.

### 23. Ablation results: where the signal comes from
- README only: 0.664. Adding language mix and size: **0.762** (most of the gain). File names and manifests: +0. Scanners and contents: +0.014 on test, ~0 on backtest.
- Contents alone match the full model, so the table and scanners matter for **explanation**, not accuracy.
- 64 files is marginally *better* at a third of the training time, so low-priority files add noise.
- Dropping early adopters: conclusion unchanged (0.780 test / 0.710 backtest).
- Learning curve (`learning_curve/learning_curve.png`): the Transformer leads GBM at every size, with the biggest margin at ≤5K rows. Neither has saturated, which motivates the full-dataset future work.

### 24. Explanation check
- No single file is decisive: removing the top file changes the score by ≤0.006 on average.
- Attention is only weakly faithful: top-1 agreement is 4–10% (chance 1.3%), and median Spearman is 0.20–0.49 (≈0 for dependency updates, negative for secret scanning).
- File kinds behave sensibly: source files drive SAST and dependency scanning, IaC and Dockerfiles drive container scanning, config drives dependency updates.
- Decision: **explain with file-kind removal effects, not attention**.

---

## Part 7: Answers, threats, future work

### 25. Answers to the RQs (one line each)
- RQ1: Most dependents really use the action, but the dependency graph is an imperfect signal (numbers provisional).
- RQ2: 14 categories applied consistently. TF-IDF + rules classify them best (F1 0.68).
- RQ3: Adoption tracks visible traits: containers, releases, cloud deploys, SECURITY.md. These are associations, not causes.
- **RQ4**: Reading the repo predicts later category adoption better than popularity, rules and same-time metadata (+0.04–0.05 core AUC), and it degrades less over time. It matches but does not beat gradient boosting. Most of the signal is repo composition, and contents and scanners mainly make recommendations explainable.

### 26. Threats to validity
- **Construct**: adoption ≠ need. We predict what developers *did*, not what they *should* do. Only workflow YAML is visible, not Apps or repo settings such as Dependabot alerts.
- **Internal**: a repo may adopt because the maintainer heard about a tool, not because the repo changed. Date-only still gets 0.587 AUC on test, so some timing imbalance remains. Features can reflect earlier adoptions in other categories.
- **External**: Cardoen covers established public repos only. Adoption drifts (backtest drop). The Marketplace changes continually.
- **Statistical**: secret scanning and SBOM have only 28 and 49 test positives. Comparisons use paired bootstrap CIs.
- **Data**: dependent collection was capped per action, which is why it isn't used for training. Present this as a limitation, not a design choice.

### 27. Future work
- **Full dataset**: no model has saturated, so train on all Cardoen repos and on uncapped, verified dependents with proper first-adoption dates from workflow commit histories.
- **LLM to elicit need from the user**: instead of inferring need only from code, extract keywords and categories from the README and ask the developer to confirm or refine them (prof's README step). Use an LLM conversation to capture threat model, deployment target, and compliance requirements.
- **Agents / RAG over the whole repo**: go beyond the 256-file cap and explain in plain language.
- **Need-based evaluation**: a manually labelled set of repos judged for relevance, rather than historical adoption.
- **Better usage detection**: reusable and composite workflows, renamed actions, subpaths.
- Stricter adopter definition: only repos that changed something before adopting.

### 28. Conclusion and thanks
- Three bullets: the problem, what we built, the honest headline (beats popularity and same-time metadata, matches GBM, explainable).
- Link to the replication package.

---

## Backup slides (for Q&A)
- B1: Full Table I (all baselines, adoption AUC, R@3).
- B2: Full paired-bootstrap table (Table II).
- B3: Full ablation table with CIs (Table IV).
- B4: Loss and logit-shift equations.
- B5: File-tier details and pilot coverage numbers.
- B6: Learning-curve plot (transformer vs. GBM vs. Meta).
- B7: Dependents experiment per-category breakdown.
- B8: Why categories instead of individual actions (the catalogue sparsity stats).

## Before the talk
- RQ1 numbers are still marked TODO in the report. Use the re-run numbers, or label them provisional.
- `docs/presentation/security_actions_pipeline.pptx` (Dec 3) may already have a pipeline diagram you can reuse for slide 9.
