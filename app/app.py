"""
Web demo for the security-action recommender.

    .venv/bin/streamlit run app/app.py

Tabs
  Recommend   type owner/repo (live, needs a GitHub token) or pick a saved example (offline)
  Backtest    pick a held-out repo; see what the model would have recommended just before its first
              security action, next to what it actually adopted later
  Code model  the new recommender (src/pipeline/7_code_model/, src/lib/code_recommender.py): reads the repo's code, runs
              six scanners, and scores it with the file-level transformer. No token needed (public repos)

Uses the same code as the terminal demo (src/lib/recommender.py), so the answers are identical to
`python src/pipeline/5_metadata_model/recommend_metadata.py ...`. Each recommendation has a SHAP explanation (src/lib/explain.py):
the reasons line and a "What drove this score" chart. The GitHub token stays in this browser session's
memory and is never written to disk.
"""
import glob
import json
import math
import random
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "lib"))
import paths  # noqa: E402
from recommender import Recommender, nice  # noqa: E402

EXAMPLES_DIR = Path(paths.ROOT) / "docs" / "examples"
MIN_SCORE, TOP_K = 0.05, 3   # top three, as in the report (Section VI-A)
DARK, LIGHT = "#333333", "#c8c8c8"

st.set_page_config(page_title="Security action recommender", layout="centered")


# ---------------------------------------------------------------------------- cached data
@st.cache_resource(show_spinner="Loading the model and action catalogue ...")
def recommender(before_adoption=False):
    return Recommender(before_adoption=before_adoption)


def _clean(d):
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


@st.cache_data(show_spinner="Finding held-out repos ...")
def backtest_candidates():
    """Held-out (test split) repos from the Cardoen data that adopted a modelled category and have a
    saved pre-adoption snapshot, so the backtest runs offline."""
    rec = recommender(True)
    test = pd.read_csv(rec.test_file())
    test = test[(test["source"] == "cardoen") & test["adopted_categories"].notna()]
    repos = pd.read_csv(paths.REPOS, dtype={"cutoff_commit": str})
    ok = set(repos[(repos["n_security_actions"] > 0) & repos["cutoff_commit"].notna()]["repository"])
    f = pd.read_json(paths.REPO_FEATURES, lines=True)
    if "error" in f:
        f = f[f["error"].isna()]
    f = f[f["repository"].isin(set(test["repository"]) & ok)].drop_duplicates("repository")
    feats = {r["repository"]: _clean(r) for r in f.to_dict("records")}
    stars = {r: math.expm1(v.get("f_log_stars") or 0) for r, v in feats.items()}
    names = sorted(feats, key=lambda r: -stars[r])          # most-starred first: recognisable names on top
    return names, feats


@st.cache_data
def usage_events():
    return pd.read_csv(paths.USAGE_EVENTS)


def saved_examples():
    out = {}
    for p in sorted(glob.glob(str(EXAMPLES_DIR / "*.json"))):
        try:
            d = json.load(open(p))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(d, dict) and d.get("repository") and any(k.startswith("f_") for k in d):
            out[d["repository"]] = p
    return out


# ---------------------------------------------------------------------------- rendering helpers
SPECIAL = {"sast": "SAST", "dast": "DAST", "iac_scanning": "IaC scanning", "sbom_license": "SBOM / license",
           "ai_agent": "AI agent security"}


def label(cat):
    return SPECIAL.get(cat, nice(cat).capitalize())


def score_chart(out):
    """Plain horizontal bar chart of every modelled category's score; recommended categories dark."""
    shown = {r["category"] for r in out["shown"]}
    df = pd.DataFrame([{"category": label(c), "score": s, "recommended": c in shown} for c, s in out["scores"]])
    order = df.sort_values("score", ascending=False)["category"].tolist()
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("score:Q", title="Calibrated score (estimated probability of adoption)" if out["calibrated"]
                else "Score", scale=alt.Scale(domain=[0, max(df["score"].max(), MIN_SCORE) * 1.15])),
        y=alt.Y("category:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition("datum.recommended", alt.value(DARK), alt.value(LIGHT)),
        tooltip=["category", alt.Tooltip("score:Q", format=".2f")])
    text = bars.mark_text(align="left", dx=3, fontSize=11).encode(
        text=alt.Text("score:Q", format=".2f"), color=alt.value("#333333"))
    rule = alt.Chart(pd.DataFrame({"x": [MIN_SCORE]})).mark_rule(strokeDash=[4, 3], color="#777777").encode(x="x:Q")
    st.altair_chart((bars + text + rule).properties(height=26 * len(df) + 40).configure_view(stroke=None),
                    use_container_width=True)
    st.caption(f"Dark bars are recommended. Covered categories are skipped; the dashed line is the "
               f"cut-off ({MIN_SCORE}) below which nothing is recommended.")


def notes(a):
    n = ["verified creator"] if a["verified"] else []
    n.append("well-known" if a["well_known"] else f"{a['stars']:,} stars")
    n += ["needs API key"] if a["needs_key"] else []
    n += ["may be paid"] if a["paid"] else []
    return ", ".join(n)


def shap_chart(contrib, n=8):
    """Horizontal bars of the n largest SHAP contributions for one category; dark pushes the score up."""
    df = pd.DataFrame([{"feature": s["text"], "contribution": s["contribution"], "up": s["contribution"] > 0}
                       for s in contrib[:n]])
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("contribution:Q", title="SHAP contribution (log-odds; right pushes the score up)"),
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.condition("datum.up", alt.value(DARK), alt.value(LIGHT)),
        tooltip=["feature", alt.Tooltip("contribution:Q", format="+.2f")])
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#777777").encode(x="x:Q")
    st.altair_chart((bars + rule).properties(height=24 * len(df) + 40).configure_view(stroke=None),
                    use_container_width=True)


def recommendation_list(shown, adopted=None):
    """One plain section per recommended category: reason, then a small table of actions."""
    for i, r in enumerate(shown, 1):
        line = f"**{i}. {label(r['category'])}** (score {r['score']:.2f})"
        if adopted is not None:
            line += " - adopted later" if r["category"] in adopted else " - not adopted"
        st.markdown(line)
        if r["why"]:
            prefix = "Why (model explanation): " if r.get("why_source") == "shap" else "Reason: "
            st.markdown(prefix + "; ".join(r["why"]) + ".")
        if r.get("shap"):
            with st.expander("What drove this score (SHAP)"):
                shap_chart(r["shap"])
                st.caption("Each bar is one feature of this repository. Dark bars push the score up, light bars "
                           "push it down. Values are SHAP contributions in log-odds of the boosted trees behind "
                           "the calibrated score.")
        if r["actions"]:
            rows = ["| | Action | Repository | Notes |", "|---|---|---|---|"]
            for a in r["actions"]:
                rows.append(f"| {a['tag'].capitalize()} | [{a['title']}]({a['url']}) | {a['repo']} | {notes(a)} |")
            st.markdown("\n".join(rows))
        else:
            st.markdown("No action in the catalogue for this category.")
        if r["tip"]:
            st.caption(r["tip"])


# ---------------------------------------------------------------------------- page
rec = recommender()
st.title("Security action recommender")
st.write("Suggests GitHub Actions security tools for a repository, based on what similar projects adopted. "
         f"Model: {rec.kind} gradient boosting with calibrated scores, explained per repository with SHAP. "
         "Action categories come from the TF-IDF + keywords categorizer.")

tab_rec, tab_bt, tab_code = st.tabs(["Recommend", "Backtest", "Code model"])

# ---------------------------------------------------------------------------- Recommend
with tab_rec:
    examples = saved_examples()
    env_token = os.environ.get("GITHUB_TOKEN", "")
    mode = st.radio("Source", ["Live from GitHub", "Saved example (offline)"], horizontal=True,
                    index=0 if env_token else 1)
    if mode == "Live from GitHub":
        with st.form("live"):
            repo = st.text_input("Repository", placeholder="owner/repo, for example python-attrs/attrs")
            token = st.text_input("GitHub token", value=env_token, type="password",
                                  help="Kept in memory for this session only. Read access to public "
                                       "repositories is enough.")
            go = st.form_submit_button("Recommend")
        if go:
            repo = repo.strip().strip("/").replace("https://github.com/", "")
            st.session_state.pop("rec_features", None)      # don't leave the previous repo's results up
            if repo.count("/") != 1 or " " in repo:
                st.error("Use the form owner/repo with no spaces, for example PostHog/posthog-js.")
            elif not token:
                st.error("Enter a GitHub token, or use a saved example.")
            else:
                try:
                    with st.spinner(f"Reading {repo} from GitHub"):
                        st.session_state["rec_features"] = rec.fetch_features(repo, token)
                        st.session_state["rec_repo"], st.session_state["rec_live"] = repo, True
                except Exception as e:                       # bad name, private repo, rate limit, ...
                    st.error(f"Could not read {repo}: {e}")
    else:
        if not examples:
            st.write(f"No saved examples in {EXAMPLES_DIR}. Do a live lookup and save it as an example.")
        else:
            pick = st.selectbox("Example repository", list(examples))
            if st.button("Recommend"):
                st.session_state["rec_features"] = json.load(open(examples[pick]))
                st.session_state["rec_repo"], st.session_state["rec_live"] = pick, False

    f = st.session_state.get("rec_features")
    if f:
        repo = st.session_state["rec_repo"]
        out = rec.recommend(f, k=TOP_K, min_score=MIN_SCORE)
        snap = (f.get("snapshot_date") or "")[:10]
        st.divider()
        st.subheader(f"Results for {repo}")
        covered = ", ".join(label(c) for c in sorted(out["covered"])) or "none of the modelled categories"
        uses = f" (uses {', '.join(out['existing'])})" if out["existing"] else ""
        st.write(f"Snapshot: {snap or 'unknown'}. Already covered: {covered}{uses}.")
        st.markdown("##### Score per category")
        score_chart(out)
        st.markdown("##### Recommendations")
        if not out["shown"]:
            st.write("No category scored above the cut-off. The repository looks well covered for what "
                     "the model can predict.")
        recommendation_list(out["shown"])
        if st.session_state.get("rec_live"):
            name = repo.replace("/", "_") + "_features.json"
            if st.button(f"Save {repo} as an offline example"):
                EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
                json.dump(f, open(EXAMPLES_DIR / name, "w"), indent=1, default=str)
                st.write(f"Saved docs/examples/{name}. It is now listed under saved examples.")

# ---------------------------------------------------------------------------- Backtest
with tab_bt:
    bt = recommender(True)
    names, feats = backtest_candidates()
    st.write(f"Choose one of {len(names):,} held-out repositories (not used in training). The model sees the "
             "repository as it was just before its first security action. Its recommendations are then "
             "compared with what the repository actually adopted afterwards.")
    if "bt_repo" not in st.session_state:
        st.session_state["bt_repo"] = names[0]
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        repo = st.selectbox("Repository (most stars first; type to search)", names, key="bt_repo")
    with c2:
        st.button("Random", use_container_width=True,
                  on_click=lambda: st.session_state.update(bt_repo=random.choice(names)))

    f = feats[repo]
    out = bt.recommend(f, k=TOP_K, min_score=MIN_SCORE)
    adopted = bt.adopted_later(repo, usage_events())
    top = [r["category"] for r in out["shown"]]
    hits = [c for c in adopted if c in top]
    first = next((i for i, c in enumerate(top, 1) if c in adopted), None)
    snap = (f.get("snapshot_date") or "")[:10]

    st.divider()
    st.subheader(repo)
    summary = f"Snapshot taken {snap}, just before the first security action. "
    if adopted:
        if len(adopted) == 1:
            summary += (f"The category it adopted later was recommended, at rank {first}." if hits else
                        f"The category it adopted later was not among the top {len(top)} recommendations.")
        else:
            summary += (f"{len(hits)} of the {len(adopted)} categories it adopted later were among the top "
                        f"{len(top)} recommendations" + (f"; the first correct one was ranked {first}." if first else "."))
    else:
        summary += "It only adopted categories the model does not cover."
    st.write(summary)

    rank = {c: i for i, c in enumerate(top, 1)}
    rows = ["| Category | Score | Rank | Adopted later | Actions adopted (date) |", "|---|---|---|---|---|"]
    for c, s in out["scores"]:
        acts = ", ".join(f"{sl} ({d})" for sl, d in sorted(adopted.get(c, []), key=lambda t: t[1]))
        hit = c in adopted and c in rank
        cells = [label(c), f"{s:.2f}", str(rank[c]) if c in rank else "-",
                 "yes" if c in adopted else "no", acts or ""]
        rows.append("| " + " | ".join(f"**{x}**" if hit and x else x for x in cells) + " |")
    st.markdown("\n".join(rows))
    st.caption("Rank is the position in the top recommendations; - means not recommended. "
               "Bold rows are correct recommendations: recommended and adopted later. Covered categories "
               "are skipped.")
    st.markdown("##### Recommendations at the snapshot")
    if not out["shown"]:
        st.write("No category scored above the cut-off.")
    recommendation_list(out["shown"], adopted=adopted)
    st.caption("Actions are taken from today's catalogue, so a few may not have existed at the snapshot date. "
               "Only the categories are compared with history.")


# ---------------------------------------------------------------------------- Code model
@st.cache_resource(show_spinner="Loading the code model, scanners and code encoder ...")
def code_recommender():
    import code_recommender as CR
    return CR.CodeRecommender()


def code_score_chart(out, rec):
    shown = {r["category"] for r in out["shown"]}
    df = pd.DataFrame([{"category": label(c), "score": out["scores"][c], "recommended": c in shown,
                        "covered": c in out["covered"]} for c in rec.b["heads"]])
    order = df.sort_values("score", ascending=False)["category"].tolist()
    bars = alt.Chart(df).mark_bar().encode(
        x=alt.X("score:Q", title="Calibrated probability", scale=alt.Scale(domain=[0, max(df.score.max(), 0.05) * 1.15])),
        y=alt.Y("category:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition("datum.recommended", alt.value(DARK), alt.value(LIGHT)),
        tooltip=["category", alt.Tooltip("score:Q", format=".2f"), "covered"])
    text = bars.mark_text(align="left", dx=3, fontSize=11).encode(
        text=alt.Text("score:Q", format=".2f"), color=alt.value("#333333"))
    rule = alt.Chart(pd.DataFrame({"x": [MIN_SCORE]})).mark_rule(strokeDash=[4, 3], color="#777777").encode(x="x:Q")
    st.altair_chart((bars + text + rule).properties(height=26 * len(df) + 40).configure_view(stroke=None),
                    use_container_width=True)
    st.caption("Dark bars are recommended. Categories the repository already covers are not recommended, "
               f"whatever their score. The dashed line is the cut-off ({MIN_SCORE}).")


def code_recommendation_list(shown):
    import code_recommender as CR
    for i, r in enumerate(shown, 1):
        if r["source"] == "model":
            st.markdown(f"**{i}. {label(r['category'])}** - probability {r['score']:.2f} "
                        f"({r['lift']:.1f}x a typical repository: {CR.STRENGTH_TEXT[r['strength']]})")
        else:
            st.markdown(f"**{i}. {label(r['category'])}** - recommended by a rule")
        why = [w["text"] if isinstance(w, dict) else w for w in r.get("why", [])]
        if why:
            st.markdown("Why: " + "; ".join(why) + ".")
        fk = r.get("file_kinds", [])
        if fk:
            txt = ", ".join(f"{k['kind']} files ({k['n_files']})" for k in fk)
            files = "".join(f"\n- `{f['path']}`" for f in r.get("top_files", []))
            st.markdown(f"Parts of the code that raise the score: {txt}." + (f" Most of all:{files}" if files else ""))
        if r.get("findings"):
            n = r.get("n_findings_tool")
            st.markdown(("Scanner findings" + (f" ({n} in total)" if n else "") + ":") +
                        "".join(f"\n- {f}" for f in r["findings"]))
        if r.get("similar"):
            st.markdown("Similar projects that adopted it: " +
                        ", ".join(f"[{s['repository']}](https://github.com/{s['repository']})" for s in r["similar"]))
        if r["actions"]:
            rows = ["| | Action | Repository | Notes |", "|---|---|---|---|"]
            for a in r["actions"]:
                rows.append(f"| {a['tag'].capitalize()} | [{a['title']}]({a['url']}) | {a['repo']} | {notes(a)} |")
            st.markdown("\n".join(rows))
        st.write("")


with tab_code:
    st.write("Reads the repository's code (latest commit, or the code just before a given commit), runs six "
             "security scanners (Semgrep, osv-scanner, zizmor, Gitleaks, Hadolint, Checkov), embeds up to 256 "
             "files with CodeT5+ and scores eight security categories with the file-level transformer. "
             "Reasons come from checks that remove parts of the input and score again. The code is deleted "
             "after analysis. Public repositories only; this takes about a minute.")
    with st.form("code"):
        crepo = st.text_input("Repository", placeholder="owner/repo, for example psf/requests", key="code_repo_in")
        ccut = st.text_input("Commit (optional)", placeholder="leave empty for the latest code",
                             help="Backtest: the model sees the code just before this commit, and osv-scanner only "
                                  "uses advisories published before then.")
        cgo = st.form_submit_button("Analyse")
    if cgo:
        crepo = crepo.strip().strip("/").replace("https://github.com/", "")
        st.session_state.pop("code_out", None)
        if crepo.count("/") != 1 or " " in crepo:
            st.error("Use the form owner/repo with no spaces, for example psf/requests.")
        else:
            try:
                crec = code_recommender()
                with st.spinner(f"Fetching, scanning and embedding {crepo} (about a minute) ..."):
                    out, _ = crec.recommend(crepo, ccut.strip() or None, k=3, min_score=MIN_SCORE)
                st.session_state["code_out"] = out
            except SystemExit as e:                          # model bundle missing
                st.error(str(e))
            except Exception as e:                           # private / missing repo, network, ...
                st.error(f"Could not analyse {crepo}: {e}")

    out = st.session_state.get("code_out")
    if out:
        crec = code_recommender()
        st.divider()
        st.subheader(f"Results for {out['repository']}")
        st.write(f"Commit {out['snapshot_commit'][:10]} ({out['snapshot_date'][:10]}): {out['n_files']:,} files, "
                 f"{out['lines_source']:,} lines of source code.")
        if out["gate"]:
            st.write(f"No recommendation: {out['gate']}. The model was only trained on repositories with "
                     "something to secure.")
        else:
            covered = ", ".join(label(c) for c in out["covered"]) or "none"
            uses = f" (uses {', '.join(out['existing'])})" if out["existing"] else ""
            import code_recommender as CR
            st.write(f"Already covered: {covered}{uses}. " + CR.adoption_text(out))
            skipped = out["missing_tools"] + out["failed_tools"]
            if skipped:
                st.caption("Scanners not used for this repository: " + ", ".join(skipped))
            st.markdown("##### Score per category")
            code_score_chart(out, crec)
            st.markdown("##### Recommendations")
            if not out["shown"]:
                st.write("No category scored above the cut-off.")
            code_recommendation_list(out["shown"])
        t = out["timings"]
        st.caption("Time: " + ", ".join(f"{k[:-2]} {v:.0f} s" for k, v in t.items()))
