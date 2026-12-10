"""AIDRIN inside the plan: what AIDRIN recommends, and which of it runs at clients.

AIDRIN (AI Data Readiness Inspector) recommends metrics from what the data is
for (its "intents") plus a light profile of the columns. Both come from the
description here, so no data file is needed to plan. The recommendations then
go through the same treatment as APPFL checks: only metrics on the allow list
below run at clients, each keeps only aggregate numbers, and the rest are listed
with the reason they do not run.

At a client, AIDRIN runs inside APPFL as a CADRE module (see aidrin_module.py),
which is APPFL's own hook for extra client-side metrics. The numbers come back
in APPFL's readiness report next to APPFL's own checks.
"""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from .description import label_kind

INTENTS = ("training",)
NUMERIC_TYPES = {"numeric"}
CATEGORICAL_TYPES = {"binary", "categorical"}


@dataclass(frozen=True)
class AidrinCheck:
    name: str  # AIDRIN's metric key
    needs: str | None  # "class_labels" or None
    purpose: str
    keeps: str  # what leaves the client, in words
    numeric: bool = False  # meaningless unless some feature is numeric


# Metrics that run at clients. Each one's output is cut down to aggregates in
# aidrin_module.SUMMARIES; anything not named there never leaves the client.
CLIENT_CHECKS = {
    check.name: check
    for check in (
        AidrinCheck("completeness", None,
                    "Share of non-missing values, overall and per column.",
                    "one rate per column and an overall rate"),
        AidrinCheck("duplicity", None,
                    "Share of rows that exactly repeat another row.",
                    "one rate", numeric=True),
        AidrinCheck("duplicity_by_features", None,
                    "Repeated rows when only the feature columns are compared.",
                    "a count and a rate (AIDRIN's example groups are dropped)", numeric=True),
        AidrinCheck("outliers", None,
                    "Share of values outside 1.5 IQR per numeric column; skips missing values.",
                    "one rate per column", numeric=True),
        AidrinCheck("class_imbalance", "class_labels",
                    "AIDRIN's imbalance degree of the outcome.",
                    "one score"),
        AidrinCheck("constant_feature_count", None,
                    "Columns with a single value at this site.",
                    "a count and the column names"),
        AidrinCheck("max_pairwise_correlation", None,
                    "Strongest correlation between two columns; flags redundant features.",
                    "one value and the column pair"),
        AidrinCheck("skewness", None,
                    "Per-column skewness; works with missing values.",
                    "one value per column", numeric=True),
    )
}

# Recommended metrics that do not run at clients, and why.
NOT_RUN = {
    "hipaa_compliance": "scans values for identifiers and can quote what it finds; "
                        "run it inside each hospital before joining, not through the federation",
    "correlations": "the full matrix is covered by max_pairwise_correlation and APPFL's "
                    "feature_correlation_plot",
    "file_reference_validation": "only applies to columns that hold file paths",
    "representation_rate": "needs a person to name the sensitive columns and agree what may be shared",
    "feature_relevance": "fits a model to the outcome at each site; not reviewed for privacy yet",
    "statistical_rates": "needs a person to name the sensitive columns and agree what may be shared",
    "kurtosis": "covered by skewness and APPFL's kurtosis",
}


def aidrin_version():
    try:
        return version("aidrin")
    except PackageNotFoundError:
        return None


def model_columns(description):
    """Columns the clients' input tensor holds, in order (see runner.synthetic_site)."""
    return [c for c in description["columns"]
            if c["role"] in ("feature", "subgroup")
            and c["type"] in NUMERIC_TYPES | CATEGORICAL_TYPES]


def profile(description):
    """AIDRIN's dataset profile, built from the description instead of a file."""
    columns = model_columns(description)
    numerical = [c["name"] for c in columns if c["type"] in NUMERIC_TYPES]
    categorical = [c["name"] for c in columns if c["type"] in CATEGORICAL_TYPES]
    if label_kind(description) == "class_labels":
        categorical.append(label_name(description))
    return {"numerical": numerical, "categorical": categorical,
            "columns": len(numerical) + len(categorical)}


def label_name(description):
    for column in description["columns"]:
        if column["role"] in ("target", "event"):
            return column["name"]
    return "label"


NUMERIC_REASON = ("every feature is coded (yes/no or categories), so identical rows are "
                  "expected and outliers are not defined")


def has_numeric_feature(description):
    return any(c["type"] in NUMERIC_TYPES for c in model_columns(description))


def recommend(description, intents=INTENTS):
    """AIDRIN's recommendations for this description, each with what happens to it.

    Returns (recommendations, checks). ``checks`` are the metrics that will run
    at clients. Raises ImportError if AIDRIN is not installed.
    """
    from aidrin.intent import recommend_metrics

    if description["modality"] != "tabular":
        return [], []
    labels = label_kind(description)
    recommendations, checks = [], []
    for item in recommend_metrics(list(intents), profile(description)):
        name = item["metric"]
        entry = {"metric": name, "priority": item["priority"], "why": item["why"]}
        check = CLIENT_CHECKS.get(name)
        if check is None:
            entry["status"] = "not run: " + NOT_RUN.get(name, "not reviewed for running at clients")
        elif check.needs and check.needs != labels:
            entry["status"] = f"not run: needs {check.needs.replace('_', ' ')}"
        elif check.numeric and not has_numeric_feature(description):
            entry["status"] = "not run: " + NUMERIC_REASON
        else:
            entry["status"] = f"runs at clients; sends {check.keeps}"
            checks.append(name)
        recommendations.append(entry)
    return recommendations, checks


def check_aidrin(names, description):
    """Validate a plan's AIDRIN list. Returns (kept, rejected) like check_proposal."""
    if not isinstance(names, list):
        raise ValueError("aidrin checks must be a list")
    labels = label_kind(description)
    kept, rejected = [], []
    for name in names:
        check = CLIENT_CHECKS.get(name) if isinstance(name, str) else None
        if check is None:
            why = "not an AIDRIN metric allowed at clients"
        elif name in kept:
            why = "proposed twice"
        elif description["modality"] != "tabular":
            why = "AIDRIN runs here only on tabular data"
        elif check.needs and check.needs != labels:
            why = f"needs {check.needs.replace('_', ' ')}, but the task is {description['task']}"
        elif check.numeric and not has_numeric_feature(description):
            why = NUMERIC_REASON
        else:
            kept.append(name)
            continue
        rejected.append({"name": str(name)[:80], "why": why})
    return kept, rejected


def plan_section(description):
    """The "aidrin" part of a plan file. Never raises: a missing AIDRIN is reported."""
    installed = aidrin_version()
    if installed is None:
        return {"version": None, "intents": list(INTENTS), "recommendations": [], "checks": [],
                "note": "AIDRIN is not installed (pip install aidrin); APPFL checks only"}
    recommendations, checks = recommend(description)
    return {"version": installed, "intents": list(INTENTS),
            "recommendations": recommendations, "checks": checks}


def module_configs(description, checks):
    """APPFL ``cadremodule_configs`` that run the approved AIDRIN checks at each client."""
    from pathlib import Path

    labels = label_kind(description)
    return {
        "cadremodule_path": str(Path(__file__).with_name("aidrin_module.py")),
        "cadremodule_name": "AIDRINReadiness",
        "remedy_action": False,
        "cadremodule_kwargs": {
            "checks": list(checks),
            "columns": [c["name"] for c in model_columns(description)],
            "features": [c["name"] for c in model_columns(description) if c["role"] == "feature"],
            "numeric": [c["name"] for c in model_columns(description)
                        if c["type"] in NUMERIC_TYPES and c["role"] == "feature"],
            "label": label_name(description) if labels == "class_labels" else None,
        },
    }
