"""Runs one AIDRIN command at a hospital, inside its APPFL client.

APPFL loads this file by path at every client as a CADRE module (the same hook
as aidrin_module.py). The server sends the command and its arguments; each
hospital runs AIDRIN's own headless API on its local data and sends back only
what ``release`` lets through. The release step runs here, at the hospital, so
anything it removes never leaves the site.

Self-contained on purpose: APPFL imports it as a bare file.
"""

import json
import math
import os
import tempfile

try:  # APPFL is only needed when this runs inside a client
    from appfl.misc.data_readiness import BaseCADREModule
except ImportError:  # pragma: no cover
    BaseCADREModule = object

COMMANDS = ("summarize", "data_quality", "run_metric")

# Metrics that are not run across hospitals, and why. Everything else in
# AIDRIN's catalogue runs, and its result goes through ``release``.
NOT_FEDERATED = {
    "hipaa_compliance": "its findings quote the identifiers it finds; run it inside each "
                        "hospital before the data joins a federation",
    "outliers_custom": "returns the offending rows as a preview",
    "file_reference_validation": "returns file paths from the hospital's systems",
    "single_attribute_risk": "scores records one by one",
    "multiple_attribute_risk": "scores records one by one",
    "differential_privacy": "returns a noised copy of the data",
    "variable_unit_validation": "needs a sidecar file at each hospital",
}

# Text fields AIDRIN writes itself (explanations, method names, errors).
MAX_KEYS = 50      # more distinct keys than this looks like per-value detail
MAX_LIST = 100     # longer lists look like per-record detail
MAX_TEXT = 300


def metric_key(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def release(value, columns, sensitive=frozenset(), key=None):
    """Keep aggregates; drop anything that is a raw value from the data.

    ``sensitive`` holds the text values of the site's high-cardinality columns
    (names, codes, free text): anything matching one is withheld. Category
    labels of columns with few values (such as F/M or Yes/No) may be named.

    - numbers and booleans pass (AIDRIN's metrics are aggregates);
    - text passes unless it is, quotes or contains a sensitive value;
    - a dict with many keys that are not column names, or a long list, is
      replaced by its size, since that is per-value or per-record detail;
    - images and plots never pass.
    """
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "item"):  # numpy scalars
        return release(value.item(), columns, sensitive, key)
    if isinstance(value, str):
        return _text(value, sensitive)
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if not _is_image(k)}
        named = {k: v for k, v in value.items() if _text(str(k), sensitive) != "[withheld]"}
        hidden = len(value) - len(named)
        if sum(not _names_column(str(k), columns) for k in named) > MAX_KEYS:
            return {"[withheld]": f"{len(value)} entries"}
        out = {str(k): release(v, columns, sensitive, k) for k, v in named.items()}
        if hidden:
            out["[withheld]"] = f"{hidden} entries named after individual values"
        return out
    if isinstance(value, (list, tuple)):
        if len(value) > MAX_LIST or any(isinstance(v, (dict, list, tuple)) for v in value):
            return {"[withheld]": f"{len(value)} items"}
        return [release(v, columns, sensitive, key) for v in value]
    return "[withheld]"


def _names_column(key, columns):
    """A column name, or a name built from one ("Gender_F", "Age vs Stage")."""
    return key in columns or any(key.startswith(c + "_") or key.startswith(c + " ")
                                 or key.endswith(" " + c) for c in columns)


def _is_image(key):
    """AIDRIN's plots: keys like "Skewness Visualization" or "box_plot"."""
    words = str(key).lower().replace("_", " ").split()
    return any(w in ("visualization", "visualisation", "image", "plot", "figure", "chart")
               for w in words)


def _text(text, sensitive):
    """Withhold text that is, quotes or mentions a sensitive value; shorten the rest."""
    if text in sensitive:
        return "[withheld]"
    parts = text.split("'")[1::2]
    if any(p in sensitive for p in parts):
        return "[withheld]"
    if "_" in text and text.rsplit("_", 1)[1] in sensitive:  # one-hot names like MRN_7000123
        return "[withheld]"
    for value in sensitive:  # prose that mentions a name or code
        if len(value) >= 4 and not _is_number(value) and value in text:
            return "[withheld]"
    return text[:MAX_TEXT]


def _is_number(text):
    try:
        float(text)
        return True
    except ValueError:
        return False


def identifying_columns(frame, limit=20):
    """Columns whose values can single out a patient: many distinct values, or
    distinct values for more than half the rows (names, IDs, exact ages, dates).
    Numeric columns count too: an MRN or an exact age is as identifying as a name."""
    found = []
    for column in frame.columns:
        distinct = frame[column].dropna().nunique()
        if distinct > limit or (distinct > 5 and distinct > 0.5 * len(frame)):
            found.append(str(column))
    return found


def sensitive_values(frame, limit=20):
    """Every value of an identifying column, in the forms AIDRIN may print it."""
    values = set()
    for column in identifying_columns(frame, limit):
        for value in frame[column].dropna().unique():
            values.add(str(value))
            if isinstance(value, float) and value.is_integer():
                values.add(str(int(value)))
    return frozenset(values)


def release_summary(summary, identifying=()):
    """summarize_dataset at a hospital: drop min/max (one patient's value each)
    and the most common value of identifying columns."""
    summary = dict(summary)
    for stats in (summary.get("numerical") or {}).values():
        stats.pop("min", None)
        stats.pop("max", None)
    for column, stats in (summary.get("categorical") or {}).items():
        if column in identifying or stats.get("unique", 0) > 20:
            stats.pop("top", None)
            stats.pop("freq", None)
    return summary


def run_command(frame, command, kwargs):
    """Run one AIDRIN headless command on this site's frame and release the result."""
    from aidrin.headless import api

    if command not in COMMANDS:
        return {"Error": f"unknown command {command}", "ErrorType": "Refused"}
    kwargs = dict(kwargs or {})
    metric = metric_key(kwargs.get("metric_name", ""))
    if command == "run_metric" and metric in NOT_FEDERATED:
        return {"Error": f"not run across hospitals: {NOT_FEDERATED[metric]}",
                "ErrorType": "Refused"}
    for unsafe in ("loader", "rules_file", "base_dir", "unit_metadata_file", "image_dir"):
        kwargs.pop(unsafe, None)  # no server-chosen code or paths at a hospital

    columns = {str(c) for c in frame.columns}
    sensitive = sensitive_values(frame)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "site.csv")
        frame.to_csv(path, index=False)
        try:
            if command == "summarize":
                result = release_summary(api.summarize_dataset(
                    path, max_features=kwargs.get("max_features")), identifying_columns(frame))
            elif command == "data_quality":
                result = api.run_data_quality(path, strip_visualizations=True)
            else:
                name = kwargs.pop("metric_name")
                result = api.run_metric(name, path, save_images=False,
                                        strip_visualizations=True, **kwargs)
        except Exception as error:  # report, never crash the client
            result = {"Error": f"{type(error).__name__}: {error}"[:MAX_TEXT],
                      "ErrorType": type(error).__name__}
    return release(result, columns, sensitive)


def site_frame(train_dataset):
    """The hospital's table. Demo datasets carry it as ``.frame``; a real
    client would read its own file here."""
    frame = getattr(train_dataset, "frame", None)
    if frame is None:
        raise ValueError("this client's dataset has no table to assess")
    return frame


class AIDRINRemote(BaseCADREModule):
    def metric(self, command=None, kwargs_json="{}", **_):
        result = run_command(site_frame(self.train_dataset), command, json.loads(kwargs_json))
        return {"aidrin_remote": json.dumps(result, default=str)}

    def rule(self, metric_result, **_):
        return False

    def remedy(self, metric_result, logger, **_):
        # Assessment only: the hospital's data is never changed.
        return {"ai_ready_dataset": self.train_dataset, "metadata": None}
