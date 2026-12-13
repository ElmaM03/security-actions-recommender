"""Build docs/new_model_details.docx: the code-based recommender, every number and the reason for each choice.

Numbers are copied from results/ (steps 17-23) and the Zenodo record; re-run after results change.
Needs python-docx:  python docs/make_model_doc.py
"""
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

OUT = Path(__file__).resolve().parent / "new_model_details.docx"
HEAD_FILL = "DCE6F2"
FONT = "Calibri"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.9))

st = doc.styles["Normal"]
st.font.name, st.font.size = FONT, Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(6)
for name, size in (("Title", 24), ("Heading 1", 16), ("Heading 2", 13)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold = FONT, Pt(size), True
    s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    s.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    s.paragraph_format.keep_with_next = True
    s.paragraph_format.space_before = Pt(14 if name != "Heading 2" else 10)
    s.paragraph_format.space_after = Pt(6)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def h1(t): doc.add_heading(t, level=1)
def h2(t): doc.add_heading(t, level=2)


def para(text, bold_lead=None, italic=False):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text); r.italic = italic
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def table(header, rows, widths=None, caption=None, bold_rows=(), font=9.5):
    if caption:
        c = doc.add_paragraph(); r = c.add_run(caption); r.bold = True; r.font.size = Pt(10)
        c.paragraph_format.keep_with_next = True; c.paragraph_format.space_after = Pt(2)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]; cell.text = ""
        run = cell.paragraphs[0].add_run(h); run.bold = True; run.font.size = Pt(font)
        shade(cell, HEAD_FILL)
    trPr = t.rows[0]._tr.get_or_add_trPr(); th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v)); run.font.size = Pt(font)
            if ri in bold_rows: run.bold = True
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "A6A6A6")
        borders.append(e)
    t._tbl.tblPr.append(borders)
    if widths:
        t.autofit = False
        for i, w in enumerate(widths):
            t.columns[i].width = Inches(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(1)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def decisions(rows, caption="Decisions and justification"):
    table(["Choice", "What we did", "Why"], rows, widths=[1.35, 2.35, 3.0], caption=caption)


# ------------------------------------------------------------------ title
doc.add_heading("Code-based security Actions recommender: model details", level=0)
para("Course project (Elma and Abdul). Updated after the step 21b feature ablation. Every number below comes from the project's result "
     "files (steps 17 to 23, 21b) and the Zenodo record of the dataset.", italic=True)

h1("1. Summary")
para("The recommender reads a repository's actual code as it was just before the repository adopted (or did not adopt) "
     "a security GitHub Action. It runs six open-source security scanners, turns each file into a vector with a frozen "
     "code encoder (CodeT5+ 110M), and a small transformer that reads all the files predicts which of 8 security "
     "categories the repository needs. It then ranks concrete Marketplace actions inside each category and gives "
     "reasons that can be checked (scanner findings with file and line, the kinds of files that drove the score, and "
     "similar repositories).")
table(["Headline result (owner-grouped 5-fold CV, 2,782 repos)", "Value"], [
    ["Core category ROC-AUC, transformer", "0.732 [0.713, 0.750]"],
    ["Best tree model (table + averaged file vectors)", "0.717 [0.699, 0.734]"],
    ["Gain over trees on the repo table (paired bootstrap)", "+0.022 [+0.005, +0.036]"],
    ["Scanner rules alone / popularity", "0.560 / 0.500"],
    ["Ranking MRR, transformer vs popularity", "0.855 vs 0.831"],
    ["README only / README + metadata / + scanners (step 21b)", "0.630 / 0.718 / 0.728"],
    ["Live tool reproduces training features (20 repos)", "20/20 identical, cosine 1.0000"],
], widths=[4.3, 2.4])

h2("Pipeline at a glance")
table(["Step", "Script", "What it does"], [
    ["04 / 04b", "b_cardoen_model/04, 04b", "Find each repo's first security action in Cardoen's workflow histories; give non-adopters a matched snapshot date"],
    ["15", "e_categorizer/15", "Assign each Marketplace security action to categories (hand labels + TF-IDF/SetFit)"],
    ["17", "g_code_model/17_fetch_snapshots", "git-fetch each repo at the parent of its cutoff commit; list and classify files"],
    ["17b / 17c", "g_code_model/17b, 17c", "Checks (period, gate, strict) and the final sample with each row's role"],
    ["18", "g_code_model/18 (detectors.py)", "Run the six scanners on every snapshot"],
    ["19 / 19b", "g_code_model/19, 19b", "Choose up to 256 files per repo, embed with CodeT5+; justify the cap"],
    ["20", "g_code_model/20_baselines", "Baselines: popularity, rules, likeness, logistic regression, gradient boosting"],
    ["21", "g_code_model/21_train_transformer", "File-level transformer, owner and temporal splits, ablations"],
    ["21b", "g_code_model/21b_feature_ablation", "Feature ablation: README only -> metadata -> file names -> scanners -> full; file caps; early adopters"],
    ["22", "g_code_model/22_explanations", "Test whether attention is faithful; group-removal explanations"],
    ["23a / 23", "g_code_model/23a, 23 (code_recommender.py)", "Final model on all data; live recommender CLI and app tab"],
    ["26", "g_code_model/26_human_judgment", "Blind human rating of ours vs popularity (in progress)"],
], widths=[0.8, 2.1, 3.8])

# ------------------------------------------------------------------ data
h1("2. Datasets")
h2("2.1 Cardoen et al. workflow histories (main dataset)")
para("Cardoen, Mens and Decan, \"A dataset of GitHub Actions workflow histories\", MSR 2024 (data showcase), "
     "University of Mons. For every repository it records every version of every file in .github/workflows, with the "
     "commit, date and author.")
table(["Property", "Value"], [
    ["Version used", "Latest Zenodo release, published 2026-05-22"],
    ["DOI of this version", "10.5281/zenodo.20340547"],
    ["Concept DOI (all versions)", "10.5281/zenodo.10259013"],
    ["How the version was confirmed", "Our workflows.csv.gz (311,321,568 bytes) and workflows.tar.gz (1,438,439,540 bytes) match that release exactly"],
    ["Repository selection (by the authors, SEART, 2026-03-26)", "Non-fork, created at least 1 year earlier, >=300 commits, >=100 stars, a commit in the last year, has .github/workflows"],
    ["Extraction tool", "gigawork 1.4.2"],
    ["Repositories", "52,956"],
    ["Workflow file changes", "4,195,710"],
    ["Date range", "2019-07-11 to 2026-03-26"],
    ["Adopters (any catalogue security action)", "13,472"],
    ["Non-adopters", "39,484"],
], widths=[2.5, 4.2], caption="Table 2.1  Cardoen dataset")
table(["Year", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026*"],
      [["Workflow changes", "23,494", "204,198", "378,242", "575,599", "763,676", "882,690", "1,050,848", "316,963"]],
      caption="Table 2.2  Workflow file changes per year (*2026 up to March 26)", font=8.5)

h2("2.2 Dependents dataset (supporting dataset)")
para("Our own collection (steps 08 to 10): for each security action, repositories that use it, found through GitHub's "
     "\"dependents\" pages and GitHub code search over workflow files.")
table(["Stage", "Count"], [
    ["Rows found (action, repo)", "238,019 (code search 134,526; dependents page 94,603; both 8,890)"],
    ["Unique repositories found", "199,379"],
    ["After cleaning (deps_clean)", "15,794 repos"],
    ["Adoption commit found in history (status ok)", "14,308 repos"],
    ["deps_repos.csv (input to snapshot fetching)", "14,222 repos"],
    ["Dropped by the strict filter (already had another security action)", "4,340 (most often CodeQL: 1,064)"],
], widths=[3.6, 3.1], caption="Table 2.3  Dependents dataset")

h2("2.3 Why Cardoen is the main dataset and dependents are not")
decisions([
    ["Non-adopters", "Cardoen gives adopters and non-adopters from one population", "Dependents are found by searching for users of an action, so they are all adopters. Without non-adopters the main question (does this repo need security tooling, and which kind) can't be learned or tested."],
    ["Defined, citable sample", "Peer-reviewed, versioned, DOI, clear quality filters", "Dependents depend on GitHub search: default branches only, files < 384 KB, at most 1,000 results per query, counts differ from the website, no quality filter."],
    ["Exact adoption timing", "Full workflow histories", "We see when an action was first added and that a non-adopter never added one. Code search only sees current users, which favours recent adoptions: half the dependent snapshots are after 2026-03-14 and only 649 of 1,496 are in Cardoen's period."],
    ["Clean first adoptions", "Strict filter on dependents", "4,340 dependents already had another security action before the one found; 190 adopted at repo creation (no 'before' code)."],
    ["Tested empirically", "Train with and without 359 clean dependents (step 20)", "No gain: core AUC 0.717 -> 0.720 (owner split), and worse on the time split (0.708 -> 0.685)."],
], caption="Table 2.4  Dataset choice")

h2("2.4 Sample used by the code model")
para("Reading code, scanning and embedding costs far more per repository than the metadata model's API calls, so the "
     "code model uses a stratified random sample: 1,500 repositories were drawn from each of the three groups.")
table(["Stage", "Adopters", "Non-adopters", "Dependents", "Total"], [
    ["Sampled (step 17, 1,500 per group)", "1,500", "1,500", "1,500", "4,500"],
    ["Fetched successfully", "1,469", "1,488", "1,496", "4,453"],
    ["Pass the gate (something to secure)", "1,430", "1,456", "1,377", "4,263"],
    ["Snapshot before 2026-01-01 (in period)", "1,397", "1,456", "649", "3,502"],
    ["Scanned and embedded (any role)", "1,359", "1,424", "829", "3,612"],
    ["Main training and test set", "1,358*", "1,424", "0", "2,782"],
    ["Ablation set (main + clean dependents)", "1,358", "1,424", "359", "3,141"],
    ["Reference pool for the 'similar repos' baseline", "0", "0", "829", "829"],
], widths=[2.6, 0.95, 1.05, 1.0, 0.8], caption="Table 2.5  Sample funnel", bold_rows=(5,))
para("*barebox/barebox was dropped because its scanner results could not be loaded. Fetch failures (47): no parent commit 31, "
     "repository deleted 12, empty tree 3, commit gone 1. The gate and period rows are each counted on all fetched snapshots (not one after the other). The 359 ablation dependents are a subset of the 829.", italic=True)
decisions([
    ["~3,000 Cardoen repos, not all 52,956", "Stratified random sample", "Scanners took 34 machine-hours for 3,612 snapshots (median 19 s each). All 52,956 would take ~500 hours and ~7.4 million file embeddings. The learning curve (Table 2.6) levels off at this size."],
    ["Balanced adopters / non-adopters", "~1,500 of each instead of the natural 1:3", "Stops the model scoring well by mostly saying 'won't adopt' and gives each category as many positives as the budget allows. Random within each group keeps the sample representative."],
    ["Gate", "Drop repos with no source, manifest, IaC or container files, or tiny repos (< 414 source lines and < 22 files, the 5th percentiles of adopters)", "Recommending security tools to an empty repo is meaningless and would teach trivial 'no' answers."],
    ["Period end 2026-01-01", "Drop later snapshots", "Cardoen ends 2026-03-26; after 2026-01-01 there are adopters but too few non-adopters, so a time-based test set would be almost all positives."],
], caption="Sampling decisions")
table(["Training repos per fold", "Share of sample", "Adoption AUC", "Core AUC", "Gain in core AUC"], [
    ["556", "25%", "0.619 ± 0.014", "0.670 ± 0.016", "-"],
    ["1,112", "50%", "0.639 ± 0.006", "0.686 ± 0.004", "+0.016"],
    ["1,669", "75%", "0.655 ± 0.003", "0.704 ± 0.004", "+0.018"],
    ["2,225", "100%", "0.659", "0.710", "+0.006"],
], widths=[1.5, 1.1, 1.4, 1.4, 1.3], caption="Table 2.6  Learning curve (tree model on the repo table, owner 5-fold CV, same test repos; smaller sizes averaged over 3 subsamples)", bold_rows=(3,))
para("Accuracy rises quickly up to ~1,700 training repos and then levels off; the last 556 add +0.006. Caveat: this is the "
     "tree model, which is cheap to retrain; the transformer might keep improving a little longer, and rare categories "
     "would still benefit from more data.")

h2("2.5 Labels: what counts as adoption and which category")
para("A repository adopts when a commit first adds a catalogue security action to a workflow. The catalogue is the GitHub "
     "Marketplace security category (about 3,100 actions) plus a short list of well-known actions missing from it. "
     "Each action is mapped to categories by the step 15 categoriser.")
table(["Categoriser (step 15, hand-labelled gold set)", "Micro F1", "Macro F1"], [
    ["Keyword rules only", "0.591", "0.621"],
    ["TF-IDF + keywords (tuned)", "0.631", "0.677"],
    ["TF-IDF + SetFit ensemble + keywords (tuned)", "0.632", "0.657"],
], widths=[3.9, 1.3, 1.3], caption="Table 2.7  Action categoriser (from results/categorizer/categorizer_tuned_overall.csv)")
table(["Target", "Positive repos (of 2,782)", "Kind"], [
    ["Adopts any security action", "1,358", "Head 0"],
    ["SAST", "920", "Core"], ["Dependency scanning", "291", "Core"], ["Provenance / signing", "222", "Core"],
    ["Workflow hardening", "139", "Core"], ["Dependency updates", "106", "Core"], ["Container scanning", "86", "Core"],
    ["Secret scanning", "25", "Rare"], ["SBOM / license", "27", "Rare"],
    ["IaC scanning", "-", "Rule (Terraform / Kubernetes / Helm present), not learned"],
], widths=[2.4, 1.8, 2.5], caption="Table 2.8  Prediction targets")
decisions([
    ["Predict categories, then actions", "8 category heads; actions ranked inside each category", "Most of the ~3,100 actions are used by a handful of repos, far too sparse to learn individually. Categories have enough examples, and good actions inside a category can be chosen with trust rules."],
    ["Learned categoriser", "Hand labels by two raters (agreement checked with kappa), then TF-IDF + SetFit", "Keyword rules missed or mislabelled many actions because READMEs vary; a model trained on checked hand labels is more accurate (Table 2.7)."],
    ["'Core' = 6 categories with >= 86 positives", "Report the core average as the main metric", "Secret scanning and SBOM have 25-27 positives, so their AUC is noisy; they are reported separately."],
    ["IaC as a rule", "Recommend when Terraform/Kubernetes/Helm files exist, with Checkov evidence", "Too few adopters to learn; the rule is simple, transparent and accurate."],
], caption="Label decisions")

# ------------------------------------------------------------------ snapshots
h1("3. Snapshots and leakage control")
decisions([
    ["Snapshot = parent of the first-adoption commit", "Adopters are seen just before their first security action", "Otherwise the model would see the security tool itself and 'predict' what is already there."],
    ["Matched dates for non-adopters (step 4b)", "Draw a date from adopters' adoption dates (within the repo's workflow period) and use the repo as it was then", "If non-adopters were taken at today's HEAD, the model could separate the groups by snapshot age instead of by what the repo is like."],
    ["Fetch with git, never HEAD", "Shallow-fetch the cutoff commit and its parent, files > 1 MB skipped", "Code must come from the same moment as the label; git needs no token and is reproducible."],
    ["Advisories limited to the snapshot date", "osv-scanner only counts vulnerabilities published before the snapshot", "Using later advisories would leak knowledge from the future."],
    ["Owner-grouped splits", "All repos of one owner on the same side", "Owners have many near-identical template repos; splitting them would inflate results."],
], caption="Table 3.1  Leakage decisions")

# ------------------------------------------------------------------ scanners
h1("4. Security scanners")
table(["Scanner", "Checks", "Linked categories", "Ran on", "Repos with >=1 finding", "Median time"], [
    ["Semgrep", "Source code weaknesses (CWE rules: injection, deserialisation, ...)", "SAST", "3,599 (12 timeouts)", "95%", "13.7 s"],
    ["osv-scanner", "Dependencies vs vulnerability databases, as of snapshot date", "Dependency scanning / updates, SBOM", "3,213", "46%", "1.4 s"],
    ["zizmor", "Workflows: unpinned actions, permissions, template injection", "Workflow hardening, provenance", "2,964", "100%", "0.2 s"],
    ["Gitleaks", "Hard-coded secrets and keys", "Secret scanning", "3,611", "30%", "0.2 s"],
    ["Hadolint", "Dockerfiles", "Container scanning", "1,069*", "91%", "< 0.1 s"],
    ["Checkov", "Terraform / Kubernetes / Helm", "IaC scanning", "1,281*", "15%", "< 0.1 s"],
], widths=[0.85, 2.0, 1.3, 0.95, 0.85, 0.75], caption="Table 4.1  Scanners over 3,612 snapshots (*only when such files exist); total 34 machine-hours, median 19 s per snapshot", font=8.5)
decisions([
    ["One scanner per kind of problem", "Six tools covering code, dependencies, workflows, secrets, containers, IaC", "Each category's actions address a kind of problem; the matching scanner gives evidence of need."],
    ["Free, open source, offline", "No account, token or licence", "Anyone can reproduce the results; the live tool needs no credentials."],
    ["Fast", "Median 19 s per repo for all six", "Makes 3,612 snapshots and live recommendations feasible."],
    ["Machine-readable with file and line", "JSON/SARIF output", "Needed for per-file inputs and for explanations users can check."],
    ["Not CodeQL", "-", "It must build compiled projects and takes minutes per repo; impossible at this scale."],
    ["Scanners are instruments, not the prediction", "Findings are inputs to the model", "Scanner rules alone reach 0.560 core AUC vs 0.732 for the model; code alone (no findings, no table) reaches 0.703."],
], caption="Scanner decisions")

# ------------------------------------------------------------------ files
h1("5. File selection: up to 256 files per repository")
para("Files are taken in priority tiers: (0) structure: workflows, manifests, lockfiles, Dockerfiles, IaC, README; "
     "(1) source spread across folders; (2) config; (3) tests and docs. A cap of k keeps the first k files of this list. "
     "Selectable files per snapshot: median 121, 75th percentile 298, 90th 727, maximum 66,732.")
table(["Files per repo", "Repos fully covered", "Structure files kept", "Source files kept", "Source lines kept", "Files to embed"], [
    ["64", "30.6%", "97.1%", "60.7%", "66.8%", "201,970"],
    ["128", "51.9%", "98.6%", "75.5%", "79.8%", "335,126"],
    ["256", "71.3%", "99.4%", "86.4%", "89.0%", "504,041"],
    ["512", "85.3%", "99.8%", "93.4%", "94.8%", "689,726 (+37%)"],
    ["1024", "93.9%", "100.0%", "97.3%", "97.9%", "867,383 (+72%)"],
], widths=[0.9, 1.15, 1.15, 1.1, 1.1, 1.3], caption="Table 5.1  Coverage by cap (step 19b, 3,612 snapshots)", bold_rows=(2,))
table(["Files per repo", "Adoption AUC", "Core AUC", "MRR"], [
    ["64", "0.679", "0.734 [0.715, 0.751]", "0.852"], ["128", "0.676", "0.732 [0.714, 0.750]", "0.854"],
    ["256", "0.676", "0.732 [0.713, 0.750]", "0.855"],
], widths=[1.3, 1.4, 2.2, 1.3], caption="Table 5.2  Transformer accuracy by cap (owner split, same test repos, 3 seeds each; step 21b)")
decisions([
    ["Cap of 256 for training", "Embed at most 256 files per repo", "At 256, 99.4% of structure files and 89% of source lines are kept, so file-level explanations can point to almost any relevant file. 512 adds 5.8 points of source lines for 37% more embedding cost."],
    ["64 files would be enough for accuracy", "Tested in step 21b", "Accuracy is the same at 64, 128 and 256 files (Table 5.2; the paired difference 64 vs 256 is +0.002 [-0.005, +0.008]). The priority order puts the informative files first. A 64-file live model would embed about 60% fewer files with the same accuracy."],
    ["Priority tiers", "Structure first, then source, config, tests/docs", "When a repo is too big, keep what matters most for security."],
], caption="File-cap decisions")
para("Correction to an earlier version: single-seed runs suggested that 64 and 128 files were worse than 256. "
     "With 3 seeds each (the same as the full model) the difference disappears. 512 files was not tested, and the flat "
     "results from 64 to 256 suggest it would not help.", italic=True)

# ------------------------------------------------------------------ encoder
h1("6. File encoder: CodeT5+ 110M embedding")
para("CodeT5+ is a family of open code models from Salesforce Research (Wang et al., 2023). We use "
     "Salesforce/codet5p-110m-embedding, which is encoder-only: the CodeT5+ encoder plus a projection that outputs one "
     "L2-normalised vector of 256 numbers. It was trained with contrastive learning on code and text pairs, so code that "
     "does similar things gets similar vectors.")
table(["Setting", "Value"], [
    ["Model", "Salesforce/codet5p-110m-embedding (110M parameters), revision d9f3a534 pinned"],
    ["Output", "256 numbers per file, L2-normalised"],
    ["Long files", "Cut into 512-token windows, at most 4 (~2,000 tokens); window vectors averaged, weighted by length"],
    ["Training", "Frozen (never fine-tuned)"],
    ["Total embedded", "3,612 snapshots, 504,041 files"],
], widths=[1.6, 5.1], caption="Table 6.1  Encoder settings")
decisions([
    ["A code encoder", "CodeT5+ rather than a general text model", "Trained on code, so it captures what code does."],
    ["Built for embeddings", "The -embedding variant", "Older encoders such as CodeBERT were not trained to make whole-file vectors."],
    ["Small", "110M parameters", "Runs on a laptop for live recommendations."],
    ["Frozen", "No fine-tuning", "2,782 repos are far too few to fine-tune 110M parameters without overfitting."],
    ["Pinned version", "Exact revision recorded in the model bundle", "Results can be reproduced exactly; step 23 checks the live tool against training."],
], caption="Encoder decisions")

# ------------------------------------------------------------------ repo table
h1("7. Repository table ([TAB] token)")
table(["Group", "Columns", "Examples"], [
    ["Structure", "21", "number of files, folder depth, workflows, manifests, lockfiles, Dockerfiles, IaC, tests, docs"],
    ["Languages", "12", "share of Python, TypeScript, Go, Java, ..."],
    ["Scanner totals", "25", "findings per scanner, high / medium severity counts, distinct rules hit"],
    ["Workflow issue types (zizmor)", "15", "unpinned-uses, excessive-permissions, template-injection, ..."],
    ["Code weakness types (Semgrep CWE)", "15", "CWE-78 command injection, CWE-79 XSS, CWE-798 hard-coded credentials, ..."],
    ["Scanner ran / failed flags", "12", "did each scanner run, did it fail"],
    ["Total", "100", ""],
], widths=[2.0, 0.8, 3.9], caption="Table 7.1  Repo table columns")
decisions([
    ["Repo-level summary", "100 standardised numbers (training means and spreads) fed through a linear layer into one [TAB] token", "Totals, counts and 'did a scanner run' can't be seen from any single file; the ran/failed flags separate 'no findings' from 'scanner didn't run'."],
    ["Same table as the tree baseline", "gbm_tab uses exactly these columns", "Fair comparison: the transformer's gain then comes from reading files, not from extra information."],
    ["Kept after ablation", "-", "Adding [TAB] raised core AUC 0.706 -> 0.732; blanking it in step 22 drops scores by 0.02-0.06, far more than any single file."],
], caption="Repo table decisions")

# ------------------------------------------------------------------ model
h1("8. The transformer")
para("Each repository becomes a sequence of tokens: one token per file (its CodeT5+ vector plus file metadata: kind, "
     "language, log lines, depth and per-file scanner finding counts), one [TAB] token for the repo table, and a [REPO] "
     "token. Two transformer layers let tokens attend to each other; the [REPO] token's output feeds 9 sigmoid outputs: "
     "adoption plus 8 categories.")
table(["Hyperparameter", "Value", "Why"], [
    ["Layers / width / heads / feed-forward", "2 / 128 / 4 / 256", "Small model for 2,782 repos; larger models overfit"],
    ["Dropout / file dropout", "0.2 / 0.2", "File dropout randomly hides files so the model can't depend on any one file"],
    ["Optimiser", "AdamW, lr 1e-4, weight decay 0.05", "Standard, stable for small transformers"],
    ["Batch / max epochs / early stopping", "32 / 40 / patience 6", "Stop when validation loss stops improving"],
    ["Loss", "Binary cross-entropy per output, pos_weight = sqrt(neg/pos)", "Gives rare categories more weight without letting them dominate"],
    ["Calibration correction", "Subtract log(pos_weight) from each logit after training", "Undoes the up-weighting so categories are comparable for ranking; MRR 0.830 -> 0.855"],
    ["Seeds", "3 per fold (evaluation); 3 for the final model", "Averaging runs gives more stable predictions"],
], widths=[2.0, 2.1, 2.6], caption="Table 8.1  Architecture and training")
decisions([
    ["A transformer over files", "One token per file instead of one averaged vector", "A repo is a set of files and the evidence is spread across them. Attention can combine files (a Dockerfile plus a release workflow suggests signing); averaging loses that."],
    ["One model, 9 outputs", "Shared encoder, multi-label heads", "Tasks share the same evidence; learning them together helps rarer categories."],
    ["Final model", "Trained on all 2,782 repos with 3 seeds (step 23a), saved with config, means/spreads, gate, prevalence and reference vectors", "Everything the live tool needs is in one bundle, so live and training features match."],
], caption="Model decisions")

# ------------------------------------------------------------------ evaluation
h1("9. Evaluation design")
decisions([
    ["Owner-grouped 5-fold CV (main)", "StratifiedGroupKFold by owner", "Every repo is tested once by a model that never saw its owner."],
    ["Temporal split", "Newest 20% of snapshots as test, older as train, test owners removed from train", "Asks whether it works on future projects, which is how it would be used."],
    ["Metrics", "ROC-AUC per category (core = average of 6), adoption AUC, MRR, hit@1, hit@3", "AUC measures per-category ranking of repos; MRR and hits measure the ranking of categories for each repo."],
    ["Confidence intervals", "Bootstrap over repos; paired bootstrap for differences", "Differences are a few points of AUC, so we must show they are real."],
    ["Baseline ladder", "Popularity -> rules -> likeness -> logistic regression -> trees -> transformer", "Shows where the gains come from."],
    ["Ablations", "Code only -> + per-file findings -> + repo table", "Answers 'is it just repackaging scanner output?'"],
    ["Feature ablation (step 21b)", "README only -> + metadata -> + file names/manifests -> + scanners -> + all contents; same rows, folds and 3 seeds", "Answers the course question: is the README enough, and does each extra feature group pay for its complexity?"],
], caption="Table 9.1  Evaluation decisions")

# ------------------------------------------------------------------ results
h1("10. Results")
table(["Model", "What it sees", "Adoption AUC", "Core AUC", "MRR", "Hit@3"], [
    ["Popularity", "nothing about the repo", "0.500", "0.500", "0.831", "0.927"],
    ["Date only", "snapshot date", "0.572", "0.555", "0.817", "0.909"],
    ["Scanner rules", "scanner output only", "0.563", "0.560", "0.587", "0.776"],
    ["Likeness (train)", "nearest training repos", "0.630", "0.604", "0.847", "0.923"],
    ["Logistic regression", "table + averaged file vectors", "0.649", "0.683", "0.802", "0.914"],
    ["Trees on averaged file vectors", "averaged file vectors", "0.609", "0.679", "0.847", "0.929"],
    ["Trees on repo table", "structure + scanner counts", "0.659", "0.710", "0.847", "0.933"],
    ["Trees on everything", "table + averaged file vectors", "0.673", "0.717", "0.848", "0.933"],
    ["Transformer", "table + every file separately", "0.676", "0.732", "0.855", "0.941"],
], widths=[1.7, 1.9, 0.85, 0.8, 0.7, 0.7], caption="Table 10.1  All models, owner split (2,782 repos)", bold_rows=(8,))
para("95% CIs for core AUC: trees on repo table 0.710 [0.695, 0.728]; trees on everything 0.717 [0.699, 0.734]; "
     "transformer 0.732 [0.713, 0.750].", italic=True)
table(["Transformer vs", "Core AUC gain", "95% CI", "Adoption AUC gain", "95% CI"], [
    ["Trees on repo table", "+0.022", "[+0.005, +0.036]", "+0.016", "[-0.002, +0.032]"],
    ["Trees on everything", "+0.015", "[0.000, +0.029]", "+0.002", "[-0.015, +0.018]"],
], widths=[1.7, 1.1, 1.3, 1.3, 1.3], caption="Table 10.2  Paired bootstrap, same test repos")
table(["Inputs", "Trees (averaged files)", "Transformer (file by file)", "Gain"], [
    ["Code vectors only", "0.679", "0.703 (+ file kind, language, size)", "+0.024"],
    ["+ per-file scanner findings", "not possible", "0.706", "-"],
    ["Everything (+ repo table)", "0.717", "0.732", "+0.015"],
], widths=[1.9, 1.5, 2.3, 1.0], caption="Table 10.3  Same information, different model (core AUC)")
table(["Transformer version", "Core AUC", "Step gain"], [
    ["Scanner rules alone (reference)", "0.560", "-"],
    ["Code only (file vectors + layout)", "0.703", "-"],
    ["+ per-file scanner findings", "0.706", "+0.003"],
    ["+ repo table ([TAB])", "0.732", "+0.026"],
], widths=[3.2, 1.5, 1.5], caption="Table 10.4  Ablation (3 seeds each)")
para("Code alone already reaches 0.703, far above scanner rules (0.560). Per-file findings add little on top of the code; "
     "the repo table adds the most (+0.026).")

table(["Category", "Positives", "Trees on everything", "Transformer", "Difference"], [
    ["SAST", "920", "0.671", "0.684", "+0.013"],
    ["Dependency scanning", "291", "0.722", "0.758", "+0.037"],
    ["Provenance / signing", "222", "0.668", "0.683", "+0.015"],
    ["Workflow hardening", "139", "0.709", "0.706", "-0.003"],
    ["Dependency updates", "106", "0.711", "0.718", "+0.008"],
    ["Container scanning", "86", "0.825", "0.842", "+0.018"],
    ["SBOM / license", "27", "0.597", "0.710", "+0.114"],
    ["Secret scanning", "25", "0.698", "0.556", "-0.142"],
    ["Adopts any security action", "1,358", "0.673", "0.676", "+0.002"],
], widths=[1.9, 0.9, 1.4, 1.2, 1.1], caption="Table 10.5  Per-category ROC-AUC, owner split")
table(["Model", "Adoption AUC", "Core AUC", "MRR", "Hit@3"], [
    ["Popularity", "0.500", "0.500", "0.655", "0.878"],
    ["Scanner rules", "0.577", "0.558", "0.478", "0.595"],
    ["Trees on repo table", "0.638", "0.691", "0.695", "0.868"],
    ["Trees on everything", "0.618", "0.708", "0.688", "0.863"],
    ["Transformer, code only", "0.639", "0.648", "0.702", "0.873"],
    ["Transformer", "0.665", "0.697", "0.697", "0.878"],
], widths=[2.2, 1.2, 1.1, 1.0, 1.0], caption="Table 10.6  Temporal split (trained on older 80%, tested on newest 20%; one test set, so no CIs)")
para("On newer repos the transformer is best at predicting adoption (+0.047 over trees on everything) and on the 4 largest "
     "categories; its core average is slightly lower because of two small categories in this test set (dependency updates "
     "with 18 positives, workflow hardening with 34). Popularity's MRR falls from 0.831 to 0.655, while the transformer "
     "holds 0.697.")
table(["Capability", "Old metadata model", "Trees on averaged vectors", "Transformer"], [
    ["Reads the code itself", "no", "yes, as one average", "yes, file by file"],
    ["Links findings to specific files", "no", "no", "yes"],
    ["Says which kinds of files drive a recommendation", "no", "no", "yes (tested, step 22)"],
    ["Points to files whose removal hurts the score most", "no", "no", "yes"],
    ["Needs a GitHub token", "yes", "no", "no"],
], widths=[2.5, 1.3, 1.5, 1.4], caption="Table 10.7  What only the transformer can do")
para("Ranking: popularity always ranks SAST, dependency scanning and provenance first. The transformer's top 3 differs "
     "from popularity's in 33% of repos.")

h2("Feature ablation and sensitivity (step 21b)")
para("Question from the course meeting: is the README enough, or does each extra group of features (languages, lines of "
     "code, file names, manifests, scanner findings, full source code) improve accuracy? Each step adds one group; every "
     "run uses the same 2,782 repos, folds and 3 seeds. The last column is the paired-bootstrap difference to the full "
     "model on the same test repos.")
table(["Step", "What the model sees", "Core AUC (owner)", "vs full model", "Adoption AUC", "MRR", "Core AUC (temporal)"], [
    ["1", "README only", "0.630 [0.607, 0.652]", "-0.102 [-0.124, -0.081]", "0.599", "0.832", "0.614"],
    ["2", "+ languages, lines of code, file counts per kind", "0.718 [0.697, 0.736]", "-0.014 [-0.026, -0.002]", "0.672", "0.851", "0.708"],
    ["3", "+ file names and manifests (a token per file, no source content)", "0.709 [0.688, 0.730]", "-0.023 [-0.035, -0.011]", "0.661", "0.853", "0.704"],
    ["4", "+ scanner findings", "0.728 [0.708, 0.747]", "-0.004 [-0.008, +0.000]", "0.669", "0.855", "0.699"],
    ["5", "+ all file contents (full model)", "0.732 [0.713, 0.750]", "-", "0.676", "0.855", "0.697"],
], widths=[0.45, 2.2, 1.25, 1.3, 0.75, 0.55, 0.85], caption="Table 10.8  Feature ladder", bold_rows=(4,), font=8.5)
bullets([
    ("README alone is not enough: ", "0.10 below the full model."),
    ("Cheap metadata does most of the work: ", "languages, lines of code and file counts add +0.088; README + metadata (0.718) matches the best tree model (0.717)."),
    ("File names without content do not help: ", "one token per file with only name-level inputs slightly lowers accuracy (0.718 -> 0.709)."),
    ("Scanner findings close almost all of the remaining gap: ", "0.728, statistically level with the full model."),
    ("Full source contents add little accuracy: ", "+0.004, not significant. Their value is the file-level explanations (which files and lines drive a recommendation), not the score."),
])
table(["Check", "Core AUC (owner)", "vs full model", "Meaning"], [
    ["Code only (no table, no findings)", "0.703 [0.683, 0.721]", "-0.029 [-0.043, -0.015]", "Code content alone covers much, not all"],
    ["Code + per-file findings (no table)", "0.706 [0.689, 0.724]", "-0.026 [-0.039, -0.013]", "Repo-level table matters"],
    ["Full model, 64 files per repo", "0.734 [0.715, 0.751]", "+0.002 [-0.005, +0.008]", "64 files are enough"],
    ["Full model, 128 files per repo", "0.732 [0.714, 0.750]", "+0.000 [-0.006, +0.006]", "Same as 256"],
    ["Full model, 22 early adopters dropped", "0.729 [0.709, 0.746]", "different rows", "Results not driven by repos adopted within 6 days of creation"],
], widths=[2.1, 1.35, 1.4, 1.85], caption="Table 10.9  Other checks (3 seeds each)", font=8.5)
para("On the temporal split the simpler models are as good as the full model (README + metadata 0.708 vs 0.697); that "
     "is one test set without a confidence interval, so read it as no clear difference on newer repos. With the same "
     "inputs as the tree baseline gbm_tab plus README and manifest content (step 4), the transformer is significantly "
     "better: 0.728 vs 0.710.")

# ------------------------------------------------------------------ explanations
h1("11. Explanations (step 22)")
para("Many papers show attention maps as explanations without testing them. Step 22 retrains each fold and removes files "
     "or groups of files, then measures how much the score drops.")
table(["Target", "Top attended = most important file", "Top-10% attended beats random removal", "Score drop when [TAB] blanked"], [
    ["Adoption", "6.1%", "65%", "0.054"],
    ["SAST", "4.8%", "53%", "0.059"],
    ["Dependency scanning", "5.2%", "66%", "0.048"],
    ["Provenance / signing", "6.3%", "63%", "0.021"],
    ["Workflow hardening", "4.9%", "58%", "0.021"],
    ["Dependency updates", "4.9%", "56%", "0.007"],
    ["Container scanning", "6.5%", "61%", "0.020"],
    ["Secret scanning", "4.9%", "48%", "0.002"],
    ["SBOM / license", "4.2%", "48%", "0.003"],
], widths=[1.7, 1.7, 1.9, 1.4], caption="Table 11.1  Attention faithfulness (2,782 repos; chance for the first column = 1.35%)")
decisions([
    ["Don't use attention as the explanation", "-", "Attention beats chance (4-6.5% vs 1.35%) but is only weakly faithful, and is at chance for secret scanning and SBOM."],
    ["Group-removal explanations", "Blank one scanner's numbers or one kind of file and measure the drop", "Tested to be faithful; groups matter while single files barely do (average drop ~0.0005)."],
    ["Evidence users can check", "Scanner findings with file:line, plus similar repositories", "Developers can verify a reason directly."],
    ["No SHAP for the transformer", "-", "SHAP on embedding dimensions ('dimension 117 of file X') is meaningless to users; SHAP remains for the old tree model."],
], caption="Explanation decisions")

# ------------------------------------------------------------------ live
h1("12. Live recommender (step 23)")
table(["Property", "Value"], [
    ["Interface", "CLI (23_recommend.py) and a 'Code model' tab in the Streamlit app"],
    ["Input", "owner/repo (public), optional cutoff date"],
    ["Steps", "git fetch -> scanners -> file selection -> CodeT5+ -> transformer -> skip categories already covered -> rank actions -> reasons"],
    ["Training = live check", "20 training repos rebuilt live: 20/20 identical (table 100%, files 100%, cosine 1.0000, score difference 0.000)"],
    ["Runtime example", "A 264,000-line repo: scanners 120 s, embedding 115 s, total 239 s"],
    ["Already-covered detection", "Workflow 'uses:' lines plus Dependabot / Renovate configuration"],
], widths=[1.8, 4.9], caption="Table 12.1  Live tool")
decisions([
    ["Rebuild from the same code", "code_recommender.py shares functions with training", "The offline results only hold for the tool if features match exactly; the 20-repo check confirms this."],
    ["Action ranking", "Verified creator, popularity, stars, recent release, language fit; skip covered categories", "Users get trustworthy, maintained tools that fit their project, and nothing they already have."],
], caption="Live tool decisions")

# ------------------------------------------------------------------ human
h1("13. Human judgment study (step 26, in progress)")
decisions([
    ["Why", "Raters judge need directly", "Adoption is not the same as need: some projects should adopt a tool and never do."],
    ["Sample", "100 repos: 60 where our top 3 differs from popularity's, 40 where it matches, weighted back to the true 33% share", "Spends rating effort where the systems disagree while keeping estimates unbiased."],
    ["Items", "Our top 3 united with popularity's top 3, plus 1 control category; rated 0/1/2", "Raters see a mixed list and don't know which system suggested what."],
    ["Analysis", "Cohen's kappa, weighted precision@3 with stratified bootstrap, head-to-head with Wilcoxon test", "Agreement shows the ratings are reliable; the paired test compares systems on the same repos."],
], caption="Table 13.1  Human study design")

# ------------------------------------------------------------------ cut, limits
h1("14. Deliberately left out")
bullets([
    ("Intent prediction ", "(why a tool is adopted): not needed for the research questions."),
    ("Masked-file pretraining and import-graph attention bias: ", "extra complexity with uncertain gain at 2,782 repos."),
    ("A 64-file live model: ", "same accuracy as 256 (Table 5.2) with about 60% fewer embeddings; a retrain of the final model, not done yet."),
])
h1("15. Limitations and threats to validity")
bullets([
    ("Non-adopter means no security GitHub Action. ", "A project may use tooling outside workflows (CodeQL default setup, Dependabot alerts, other CI). The human study partly addresses this."),
    ("Population. ", "Cardoen's filters (>=100 stars, >=300 commits, active) mean results describe established projects."),
    ("Period. ", "Data ends 2026-03-26; only snapshots before 2026-01-01 are used."),
    ("Rare categories. ", "Secret scanning (25) and SBOM (27) have few positives; their results are noisy, and secret scanning is worse than the tree model."),
    ("Modest gain over the best trees. ", "+0.015 core AUC with a CI touching zero; the case also rests on file-level explanations."),
    ("Label noise. ", "Categories come from a categoriser with micro F1 0.63 on hand-labelled actions."),
    ("Early adopters. ", "22 adopters were snapshotted within 6 days of repo creation (25 more whose adoption was the first commit were already dropped). Dropping the 22 changes core AUC from 0.732 to 0.729."),
    ("Full code adds little accuracy. ", "README + metadata + scanner findings reach 0.728 of the full model's 0.732 (Table 10.8); the case for reading code rests on explanations."),
    ("Scanner coverage. ", "Semgrep timed out on 12 snapshots, zizmor failed on 33, Checkov on 2; ran/failed flags tell the model."),
])

doc.save(OUT)
print("wrote", OUT)
