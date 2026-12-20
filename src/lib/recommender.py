"""Shared recommendation logic, used by the terminal demo (5_metadata_model/recommend_metadata.py) and the
web app (app/app.py), so both always give the same answers.

    rec = Recommender()                       # combined hybrid model + hybrid catalogue labels
    f = rec.fetch_features("owner/repo", token)
    out = rec.recommend(f)                    # scores, covered categories, top categories + actions

Reasons ("why") come from SHAP (src/lib/explain.py): the features that pushed each recommended category's
score up the most for THIS repo. Without shap installed, or for the kNN model, they fall back to the
hand-written EVIDENCE rules below.
"""
import json
import math
import os

import joblib
import numpy as np
import pandas as pd

import explain
import paths
from repo_features import fetch, load_catalog

TIPS = {
    "dependency_updates": "Easiest option: add a .github/dependabot.yml file to turn on Dependabot version updates.",
    "secret_scanning": "Also free for public repos: turn on secret scanning + push protection (Settings > Code security).",
    "sast": "CodeQL can also be enabled without a workflow file: Settings > Code security > Code scanning > Default setup.",
    "dependency_scanning": "Also turn on Dependabot alerts (Settings > Code security) to be notified about vulnerable dependencies.",
}

EVIDENCE = {                                   # fallback reasons when SHAP is unavailable
    "dependency_scanning": [("f_has_lockfile", "has a dependency lockfile"), ("f_eco_javascript", "npm project"),
                            ("f_eco_python", "Python project"), ("f_eco_java", "Java project")],
    "container_scanning": [("f_has_dockerfile", "has a Dockerfile / compose file")],
    "iac_scanning": [("f_has_terraform", "has Terraform"), ("f_has_k8s_helm", "has Kubernetes/Helm config")],
    "workflow_hardening": [("f_trig_pull_request_target", "uses pull_request_target"),
                           ("f_secrets_refs", "workflows use secrets"), ("f_n_workflows", "has CI workflows")],
    "provenance_signing": [("f_publishes", "publishes packages or releases")],
    "secret_scanning": [("f_secrets_refs", "workflows handle secrets"), ("f_log_contributors", "many contributors")],
    "cloud_posture": [("f_deploys_cloud", "deploys to a cloud provider")],
}

LANG_TO_ECO = {"javascript": "javascript", "typescript": "javascript", "python": "python", "java": "java",
               "kotlin": "java", "scala": "java", "go": "go", "ruby": "ruby", "php": "php", "rust": "rust",
               "c_": "dotnet", "dockerfile": "docker", "hcl": "terraform"}


def default_bundle(before_adoption=False):
    """Combined model (train_combined_model.py) if it exists, else the Cardoen-only model (train_cardoen_model.py).
    Backtests use the train-only model so the repo was not seen in training."""
    combined = paths.MODEL_COMBINED_TRAIN_ONLY if before_adoption else paths.MODEL_COMBINED
    cardoen = paths.MODEL_TRAIN_ONLY if before_adoption else paths.MODEL
    return combined if os.path.exists(combined) else cardoen


def nice(cat):
    return cat.replace("_", " ")


class Recommender:
    def __init__(self, bundle_path=None, catalog_labels="hybrid", before_adoption=False):
        self.bundle_path = paths.find(bundle_path) or default_bundle(before_adoption)
        self.bundle = joblib.load(self.bundle_path)
        self.is_combined = "calibrators" in self.bundle
        self.kind = "combined (Cardoen + dependents)" if self.is_combined else "Cardoen-only"
        self.cats = self.bundle["categories"]
        self.catalog_labels = catalog_labels
        self.actions = self._load_actions(catalog_labels)
        self.slug_cats = {a["slug"]: a.get("categories", []) for a in self.actions}
        self._catalog = None
        self._explainers = {}

    def explainer(self, calibrated=True):
        """SHAP explainer for the GBM behind the (calibrated or raw) scores; None if shap is missing."""
        if not explain.AVAILABLE or "gbm" not in self.bundle:
            return None
        key = bool(calibrated and self.bundle.get("calibrators"))
        if key not in self._explainers:
            self._explainers[key] = explain.GBMExplainer(self.bundle, calibrated=key)
        return self._explainers[key]

    # ------------------------------------------------------------------ catalogue
    @staticmethod
    def _load_actions(catalog_labels):
        actions = [json.loads(l) for l in open(paths.ACTIONS_DATASET_JSONL) if l.strip()]
        known_repos = {a["repo"].lower() for a in actions}
        extras = json.load(open(paths.EXTRA_ACTIONS)) if os.path.exists(paths.EXTRA_ACTIONS) else {}
        extras = {k.lower(): v for k, v in extras.items()}
        for a in actions:                       # well-known actions that ARE in the Marketplace data
            info = extras.get(a["repo"].lower())
            if info:
                a["well_known"] = True
                if info.get("ecosystems"):
                    a["ecosystems"] = info["ecosystems"]
                if info.get("needs_external_secret"):      # e.g. Snyk reads SNYK_TOKEN from env, not an input
                    a["needs_external_secret"] = True
                if info.get("deprecated"):                 # never recommend deprecated actions
                    a["archived"] = True
        for repo, info in extras.items():       # well-known actions missing from the Marketplace data
            if repo not in known_repos:
                actions.append({"slug": info["slug"], "title": info["title"], "repo": repo,
                                "categories": info["categories"], "ecosystems": info.get("ecosystems", []),
                                "verified_creator": True, "stars": 0, "well_known": True,
                                "needs_external_secret": bool(info.get("needs_external_secret")),
                                "archived": bool(info.get("deprecated")),
                                "url": f"https://github.com/{repo}"})
        if catalog_labels == "hybrid":          # categories from the TF-IDF + keywords categorizer (setfit_categorizer.py)
            if not os.path.exists(paths.ACTIONS_SETFIT):
                raise SystemExit("actions_setfit.csv not found - run setfit_categorizer.py predict --hybrid, "
                                 "or use --catalog-labels keyword")
            hyb = pd.read_csv(paths.ACTIONS_SETFIT).set_index("slug")["setfit_categories"]
            hyb = {k: [c for c in str(v).split(";") if c and c != "not_security"]
                   for k, v in hyb.items() if isinstance(v, str)}
            for a in actions:
                curated = extras.get(a["repo"].lower(), {}).get("categories")
                if curated:                     # hand-curated well-known actions (extra_actions.json) win
                    a["categories"] = curated
                elif a["slug"] in hyb:
                    a["categories"] = hyb[a["slug"]]
        return actions

    # ------------------------------------------------------------------ features
    def fetch_features(self, repo, token, cutoff=None):
        """Live GitHub snapshot (current state, or at `cutoff` commit). Raises ValueError on failure."""
        if self._catalog is None:
            self._catalog = load_catalog()
        owner, name = repo.strip().split("/", 1)
        (f,), _ = fetch([(owner, name, cutoff)], token, self._catalog)
        if f.get("error"):
            raise ValueError(f"Could not read {repo}: {f['error']}")
        return f

    # ------------------------------------------------------------------ scoring
    def recommend(self, f, model="gbm", raw_scores=False, k=5, min_score=0.05, n_reasons=3):
        """Each shown category gets "why" (short reasons) and, with SHAP, "shap": every feature's
        contribution (log-odds), largest first, and "why_source" = "shap" or "rules"."""
        b = self.bundle
        x = np.array([[float(f.get(c) or 0) for c in b["feature_cols"]]])
        calibrated = model == "gbm" and bool(b.get("calibrators")) and not raw_scores
        similar = []
        if calibrated:                          # isotonic-calibrated: a score of 0.3 ~ 30% chance of adoption
            probs = np.array([b["calibrators"][c].predict_proba(x)[0, 1] for c in self.cats])
        elif model == "gbm":
            probs = np.array([b["gbm"][c].predict_proba(x)[0, 1] for c in self.cats])
        else:
            xt = np.sign(x) * np.log1p(np.abs(x)) if b.get("knn_log_transform") else x
            _, nb = b["knn"].kneighbors(np.clip(np.nan_to_num(b["scaler"].transform(xt)), -5, 5))
            probs = b["knn_labels"][nb[0]].mean(axis=0)
            similar = [b["knn_repos"][i] for i in nb[0][:5]]

        existing = [s for s in (f.get("x_existing_security_actions") or "").split(";") if s]
        covered = {c for s in existing for c in self.slug_cats.get(s, [])}
        if f.get("x_has_dependabot") or f.get("x_has_renovate"):   # dependabot.yml / renovate.json
            covered.add("dependency_updates")
        if f.get("x_has_snyk"):
            covered.add("dependency_scanning")

        repo_eco = self._repo_ecosystems(f)
        scores = sorted(zip(self.cats, probs), key=lambda t: -t[1])
        ranked = [(c, p_) for c, p_ in scores if c not in covered]
        ex = self.explainer(calibrated) if model == "gbm" else None
        shown = []
        for c, p_ in [(c, p_) for c, p_ in ranked if p_ >= min_score][:k]:
            if ex is not None:                  # SHAP: the features that pushed this score up the most
                contrib = ex.explain(f, c)
                why = [r["text"] for r in contrib if r["contribution"] > 0][:n_reasons]
                src = "shap"
            else:
                contrib, src = None, "rules"
                why = [txt for col, txt in EVIDENCE.get(c, []) if (f.get(col) or 0) > 0]
            shown.append({"category": c, "score": float(p_), "why": why, "why_source": src, "shap": contrib,
                          "tip": TIPS.get(c),
                          "actions": [self._describe(a, i) for i, a in enumerate(self.best_actions(c, repo_eco))]})
        return {"scores": [(c, float(p_)) for c, p_ in scores], "existing": existing, "covered": covered,
                "shown": shown, "hidden": [c for c, p_ in ranked if p_ < min_score],
                "similar": similar, "calibrated": calibrated, "model": model}

    @staticmethod
    def _repo_ecosystems(f):
        eco = {k[len("f_eco_"):] for k, v in f.items() if k.startswith("f_eco_") and v}
        eco |= {e for lang, e in LANG_TO_ECO.items() if (f.get(f"f_lang_{lang}") or 0) >= 0.2}
        if f.get("f_has_dockerfile"):
            eco.add("docker")
        if f.get("f_has_terraform"):
            eco.add("terraform")
        return eco

    @staticmethod
    def action_score(a, repo_eco):
        s = 3 * bool(a.get("verified_creator"))
        s += min(math.log1p(a.get("stars") or 0), math.log1p(5000))   # popularity, capped
        s += 15 * bool(a.get("well_known"))                           # curated list: CodeQL, Gitleaks, ...
        if a.get("days_since_release") is not None and a["days_since_release"] < 365:
            s += 1.5
        s -= 3 * bool(a.get("needs_external_secret")) + 2 * bool(a.get("paid_hints"))
        eco = set(a.get("ecosystems") or []) - {"docker"}      # docker is mentioned by most READMEs
        if eco:
            s += 2 if eco & repo_eco else -4                   # language-specific tool for another language
        return s

    def best_actions(self, cat, repo_eco, n=3):
        cands = [a for a in self.actions if cat in a.get("categories", []) and not a.get("archived")]
        return sorted(cands, key=lambda a: self.action_score(a, repo_eco), reverse=True)[:n]

    @staticmethod
    def _describe(a, i):
        return {"tag": "recommended" if i == 0 else "alternative", "title": a["title"], "repo": a["repo"],
                "url": a.get("url") or "https://github.com/marketplace/actions/" + a["slug"],
                "verified": bool(a.get("verified_creator")), "well_known": bool(a.get("well_known")),
                "stars": a.get("stars", 0), "needs_key": bool(a.get("needs_external_secret")),
                "paid": bool(a.get("paid_hints"))}

    # ------------------------------------------------------------------ backtest
    @staticmethod
    def adoption_cutoff(repo):
        """Commit just before the repo's first security action, or None if it never adopted one."""
        r = pd.read_csv(paths.REPOS, dtype={"cutoff_commit": str})
        row = r[r["repository"].str.lower() == repo.lower()]
        if row.empty or row.iloc[0]["n_security_actions"] == 0 or pd.isna(row.iloc[0]["cutoff_commit"]):
            return None
        return row.iloc[0]["cutoff_commit"]

    def test_file(self):
        return {paths.MODEL_TRAIN_ONLY: paths.TEST_REPOS,
                paths.MODEL_COMBINED_TRAIN_ONLY: paths.TEST_REPOS_COMBINED}.get(self.bundle_path)

    def in_test_split(self, repo):
        """True/False if the model has a held-out test list, None if it doesn't."""
        tf = self.test_file()
        if not tf or not os.path.exists(tf):
            return None
        return repo.lower() in set(pd.read_csv(tf)["repository"].str.lower())

    def adopted_later(self, repo, events=None):
        """{category: [(slug, first_added_date), ...]} for modelled categories the repo adopted."""
        ev = events if events is not None else pd.read_csv(paths.USAGE_EVENTS)
        ev = ev[ev["repository"].str.lower() == repo.lower()]
        out = {}
        for r in ev.itertuples():
            kw = str(r.categories if isinstance(r.categories, str) else "").split(";")
            for c in (self.slug_cats.get(r.slug, kw) if self.catalog_labels == "hybrid" else kw):
                if c in self.cats:
                    out.setdefault(c, []).append((r.slug, str(r.first_added_date)[:10]))
        return out
