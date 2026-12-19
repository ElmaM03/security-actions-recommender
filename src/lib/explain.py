"""SHAP explanations for the gradient-boosting recommender.

Shared by recommender.py (per-repo reasons in recommend_metadata.py and the web app) and
5_metadata_model/shap_importance.py (overall feature importance per category), so both explain the
model the same way.

Which model is explained
  calibrated scores (default): each category's calibrated score averages 3 cross-validated GBMs, each with
      an isotonic correction. We explain those 3 GBMs and average their SHAP values. SHAP values are
      additive, so the average exactly explains the averaged trees behind the calibrated score.
  raw scores (--raw-scores / Cardoen-only model): the single GBM refit on all data.

Units: SHAP values are in log-odds of the boosted trees. A positive value pushes the category's score up,
a negative value pushes it down. Isotonic calibration only rescales scores, so it changes the numbers,
not which features push in which direction.

    ex = GBMExplainer(bundle)                 # bundle = joblib.load(model_combined.joblib)
    ex.explain(features_dict, "container_scanning")
    -> [{"feature": "f_has_dockerfile", "name": "Dockerfile", "text": "has a Dockerfile or compose file",
         "value": 1.0, "contribution": 0.84}, ...]
"""
import math

import numpy as np

try:
    import shap
except ImportError:          # the recommender still works without shap; it falls back to rule-based reasons
    shap = None

AVAILABLE = shap is not None

# ---------------------------------------------------------------- human-readable feature names
LANG = {"c": "C", "c_": "C#", "c__": "C++", "dockerfile": "Dockerfile", "go": "Go", "hcl": "HCL (Terraform)",
        "java": "Java", "javascript": "JavaScript", "kotlin": "Kotlin", "php": "PHP", "python": "Python",
        "ruby": "Ruby", "rust": "Rust", "scala": "Scala", "shell": "Shell", "swift": "Swift",
        "typescript": "TypeScript"}
ECO = {"dotnet": ".NET", "go": "Go", "java": "Java", "javascript": "JavaScript (npm)", "php": "PHP",
       "python": "Python", "ruby": "Ruby", "rust": "Rust"}

# binary features: (present, absent, short name for charts)
BINARY = {
    "f_has_dockerfile": ("has a Dockerfile or compose file", "no Dockerfile", "Dockerfile"),
    "f_has_lockfile": ("has a dependency lockfile", "no dependency lockfile", "Lockfile"),
    "f_has_terraform": ("has Terraform files", "no Terraform", "Terraform"),
    "f_has_k8s_helm": ("has Kubernetes/Helm config", "no Kubernetes/Helm config", "Kubernetes/Helm"),
    "f_has_tests_dir": ("has a tests folder", "no tests folder", "Tests folder"),
    "f_has_docs_dir": ("has a docs folder", "no docs folder", "Docs folder"),
    "f_has_license": ("has a licence", "no licence file", "Licence"),
    "f_has_security_md": ("has a SECURITY.md", "no SECURITY.md", "SECURITY.md"),
    "f_has_codeowners": ("has a CODEOWNERS file", "no CODEOWNERS file", "CODEOWNERS"),
    "f_has_topics": ("has repository topics", "no repository topics", "Topics"),
    "f_has_permissions_block": ("workflows set token permissions", "workflows don't set permissions",
                                "Permissions block"),
    "f_publishes": ("publishes packages or releases", "doesn't publish packages", "Publishes"),
    "f_deploys_cloud": ("deploys to a cloud provider", "no cloud deployment", "Deploys to cloud"),
    "f_self_hosted": ("uses self-hosted runners", "no self-hosted runners", "Self-hosted runners"),
    "f_is_fork": ("is a fork", "not a fork", "Fork"),
}


def _n(v, unit):
    v = int(round(v))
    return f"{v:,} {unit}{'' if v == 1 else 's'}"


# numeric features: (formatter for this repo's value, short name for charts)
NUMERIC = {
    "f_log_stars": (lambda v: _n(math.expm1(v), "star"), "Stars"),
    "f_log_forks": (lambda v: _n(math.expm1(v), "fork"), "Forks"),
    "f_log_contributors": (lambda v: _n(math.expm1(v), "contributor"), "Contributors"),
    "f_n_releases": (lambda v: _n(v, "release"), "Releases"),
    "f_n_workflows": (lambda v: _n(v, "workflow"), "Number of workflows"),
    "f_n_action_refs": (lambda v: _n(v, "action reference") + " in workflows", "Action references"),
    "f_n_root_entries": (lambda v: f"{int(round(v)):,} files and folders at the root", "Root files/folders"),
    "f_secrets_refs": (lambda v: _n(v, "secret reference") + " in workflows", "Secret references"),
    "f_pinned_ratio": (lambda v: f"{v:.0%} of actions pinned to a commit SHA", "Pinned actions (share)"),
    "f_age_days_at_snapshot": (lambda v: f"{max(v, 0) / 365.25:.1f} years old", "Repository age"),
}


def feature_name(col):
    """Short label for charts, e.g. 'Dockerfile', 'Python code share', 'Trigger: push'."""
    if col in BINARY:
        return BINARY[col][2]
    if col in NUMERIC:
        return NUMERIC[col][1]
    if col.startswith("f_lang_"):
        return f"{LANG.get(col[7:], col[7:])} code share"
    if col.startswith("f_eco_"):
        return f"{ECO.get(col[6:], col[6:])} package files"
    if col.startswith("f_trig_"):
        return f"Trigger: {col[7:]}"
    return col


def describe(col, value):
    """What this repo looks like for one feature, e.g. 'has a Dockerfile', '1,234 stars', 'no push trigger'."""
    v = float(value or 0)
    if col in BINARY:
        return BINARY[col][0] if v > 0 else BINARY[col][1]
    if col in NUMERIC:
        return NUMERIC[col][0](v)
    if col.startswith("f_lang_"):
        lang = LANG.get(col[7:], col[7:])
        return f"{v:.0%} {lang} code" if v > 0 else f"no {lang} code"
    if col.startswith("f_eco_"):
        eco = ECO.get(col[6:], col[6:])
        return f"has {eco} package files" if v > 0 else f"no {eco} package files"
    if col.startswith("f_trig_"):
        return f"workflows run on {col[7:]}" if v > 0 else f"no {col[7:]} trigger"
    return f"{col} = {v:g}"


# ---------------------------------------------------------------- explainer
class GBMExplainer:
    """SHAP TreeExplainer over the recommender's gradient-boosting models, one per category."""

    def __init__(self, bundle, calibrated=True):
        if shap is None:
            raise ImportError("shap is not installed: pip install shap")
        self.cols = list(bundle["feature_cols"])
        self.cats = list(bundle["categories"])
        self.calibrated = bool(calibrated and bundle.get("calibrators"))
        self._bundle = bundle
        self._ex = {}

    def _models(self, cat):
        if self.calibrated:
            return [cc.estimator for cc in self._bundle["calibrators"][cat].calibrated_classifiers_]
        return [self._bundle["gbm"][cat]]

    def _explainers(self, cat):
        if cat not in self._ex:
            self._ex[cat] = [shap.TreeExplainer(m) for m in self._models(cat)]
        return self._ex[cat]

    def matrix(self, features):
        """Feature dict, list of dicts or DataFrame -> 2-D float array in the model's column order."""
        if isinstance(features, dict):
            features = [features]
        if hasattr(features, "reindex"):                    # DataFrame
            import pandas as pd
            return features.reindex(columns=self.cols).apply(pd.to_numeric, errors="coerce").fillna(0) \
                .to_numpy(float)
        return np.array([[float(f.get(c) or 0) for c in self.cols] for f in features])

    def shap_values(self, X, cat):
        """(base value, SHAP matrix n x features) in log-odds, averaged over the category's GBMs."""
        exs = self._explainers(cat)
        vals = np.mean([np.asarray(e.shap_values(X)) for e in exs], axis=0)
        base = float(np.mean([np.ravel(e.expected_value)[0] for e in exs]))
        return base, vals

    def explain(self, f, cat, top=None):
        """Per-feature contributions for one repo and category, largest absolute contribution first."""
        x = self.matrix(f)
        _, v = self.shap_values(x, cat)
        rows = [{"feature": c, "name": feature_name(c), "text": describe(c, x[0, j]), "value": float(x[0, j]),
                 "contribution": float(v[0, j])} for j, c in enumerate(self.cols)]
        rows.sort(key=lambda r: -abs(r["contribution"]))
        return rows[:top] if top else rows
