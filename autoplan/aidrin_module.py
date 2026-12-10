"""APPFL CADRE module that runs approved AIDRIN metrics at a client.

APPFL loads this file by path at each client (``cadremodule_configs``) and puts
what ``metric`` returns into the client's readiness report under
``specified_metrics``. The site's data goes to a temporary CSV on the client so
AIDRIN can read it, and the file is deleted afterwards. Only the aggregates
picked out in SUMMARIES are returned; AIDRIN's plots, example rows and
duplicate groups stay on the client.

Self-contained on purpose: APPFL imports it as a bare file, not as part of the
autoplan package.
"""

import math
import os
import tempfile

from appfl.misc.data_readiness import BaseCADREModule

# Thresholds for the flags shown in the report. They only label; nothing is removed.
FLAG_RULES = {
    "completeness": lambda s: s["overall"] < 1.0 and f"{(1 - s['overall']) * 100:.1f}% of values missing",
    "duplicity": lambda s: s["rate"] > 0 and f"{s['rate'] * 100:.1f}% duplicate rows",
    "duplicity_by_features": lambda s: s["count"] > 0 and f"{s['count']} repeated on features only",
    "constant_feature_count": lambda s: s["count"] > 0 and f"constant: {', '.join(s['columns'])}",
    "max_pairwise_correlation": lambda s: s["value"] >= 0.95 and f"{s['pair']} correlate at {s['value']:.2f}",
    # Clean normal data sits near 0.7%; entry errors push a site well past 2%.
    "outliers": lambda s: s["overall"] > 0.02 and f"{s['overall'] * 100:.1f}% outlying values",
    "skewness": lambda s: s["max_abs"] is not None and s["max_abs"] >= 2
                          and f"{s['most_skewed']} has skewness {s['max_abs']:.1f}",
}


def _number(value):
    value = float(value)
    return round(value, 4) if math.isfinite(value) else None


def _per_column(scores, skip=()):
    return {str(k): _number(v) for k, v in scores.items()
            if k not in skip and isinstance(v, (int, float))}


def _completeness(aidrin, file_info, **_):
    result = aidrin.calculate_completeness(file_info)
    return {"overall": _number(result["Overall Completeness"]),
            "by_column": _per_column(result["Completeness scores"])}


def _duplicity(aidrin, file_info, **_):
    result = aidrin.calculate_duplicates(file_info)
    return {"rate": _number(result["Duplicity scores"]["Overall duplicity of the dataset"])}


def _duplicity_by_features(aidrin, file_info, features, **_):
    if not features:
        return {"count": 0, "rate": 0.0, "note": "no feature columns"}
    result = aidrin.calculate_duplicity_by_features(list(features), file_info)
    return {"count": int(result["Duplicate count"]),
            "rate": _number(result["Duplicate percentage"]) / 100}


def _outliers(aidrin, file_info, **_):
    scores = aidrin.calculate_outliers(file_info)["Outlier scores"]
    return {"overall": _number(scores.get("Overall outlier score", 0)),
            "by_column": _per_column(scores, skip=("Overall outlier score",))}


def _class_imbalance(aidrin, file_info, label, **_):
    result = aidrin.calculate_class_distribution(label, file_info)
    return {"imbalance_degree": _number(result["Imbalance Degree score"])}


def _constant_feature_count(aidrin, file_info, **_):
    result = aidrin.calculate_constant_feature_count(file_info)
    return {"count": int(result["Constant feature count"]),
            "columns": sorted(map(str, result.get("Constant features", {})))}


def _max_pairwise_correlation(aidrin, file_info, **_):
    result = aidrin.calculate_max_pairwise_correlation(file_info)
    return {"value": _number(result["Max Pairwise Correlation"]),
            "pair": str(result.get("Most Correlated Pair", ""))}


def _skewness(aidrin, file_info, numeric=(), **_):
    result = aidrin.calculate_skewness(file_info)
    # Only numeric features: a rare binary outcome or flag is skewed by design.
    by_column = {k: v for k, v in _per_column(result.get("Skewness", {})).items() if k in set(numeric)}
    largest = max(by_column, key=lambda k: abs(by_column[k] or 0), default=None)
    return {"max_abs": abs(by_column[largest]) if largest and by_column[largest] is not None else None,
            "most_skewed": largest or "", "by_column": by_column}


SUMMARIES = {
    "completeness": _completeness,
    "duplicity": _duplicity,
    "duplicity_by_features": _duplicity_by_features,
    "outliers": _outliers,
    "class_imbalance": _class_imbalance,
    "constant_feature_count": _constant_feature_count,
    "max_pairwise_correlation": _max_pairwise_correlation,
    "skewness": _skewness,
}


def site_frame(train_dataset, columns, label=None):
    """The client's data as a DataFrame with the description's column names."""
    import pandas as pd

    inputs = train_dataset.data_input.numpy()
    frame = pd.DataFrame(inputs, columns=list(columns)[: inputs.shape[1]])
    if label:
        frame[label] = train_dataset.data_label.numpy()
    return frame


def run_checks(frame, checks, features=(), label=None, numeric=()):
    """Run AIDRIN metrics on a local frame; return {check: aggregates}."""
    import aidrin

    results = {}
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "site.csv")
        frame.to_csv(path, index=False)
        file_info = (path, "site.csv", ".csv")
        for check in checks:
            summary = SUMMARIES.get(check)
            if summary is None:
                results[check] = {"error": "not allowed at clients"}
                continue
            try:
                results[check] = summary(aidrin, file_info, features=features, label=label,
                                         numeric=numeric)
            except Exception as error:  # one failing metric must not lose the others
                results[check] = {"error": f"{type(error).__name__}: {error}"[:200]}
    return results


def flags(results):
    found = []
    for check, summary in results.items():
        rule = FLAG_RULES.get(check)
        if rule and "error" not in summary:
            try:
                message = rule(summary)
            except (KeyError, TypeError):
                continue
            if message:
                found.append(message)
    return found


class AIDRINReadiness(BaseCADREModule):
    def metric(self, checks=(), columns=(), features=(), label=None, numeric=(), **_):
        frame = site_frame(self.train_dataset, list(columns), label)
        results = run_checks(frame, list(checks), list(features or ()), label, list(numeric or ()))
        results["flags"] = flags(results)
        return {"aidrin": results}

    def rule(self, metric_result, **_):
        return bool(metric_result.get("aidrin", {}).get("flags"))

    def remedy(self, metric_result, logger, **_):
        # Reporting only: the plan never changes a site's data.
        return {"ai_ready_dataset": self.train_dataset, "metadata": None}
