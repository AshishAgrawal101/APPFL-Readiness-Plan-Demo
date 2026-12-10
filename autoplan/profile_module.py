"""Round 1 at each hospital: a short profile of the local data, summaries only.

APPFL loads this file by path at each client as a CADRE module, the same hook
the AIDRIN metrics use, and returns what ``metric`` gives in the readiness
report. The profile holds only the kinds of numbers APPFL's own checks already
send: record and label counts (``sample_size``, ``class_distribution``), the
share of missing values (``completeness``), and per-column quartiles (the box
summary behind ``feature_statistics_plot``). Nothing per patient leaves.

Self-contained on purpose: APPFL imports it as a bare file.
"""

import math

import numpy as np

try:  # APPFL is only needed when this runs inside a client
    from appfl.misc.data_readiness import BaseCADREModule
except ImportError:  # pragma: no cover
    BaseCADREModule = object


def _number(value):
    value = float(value)
    return round(value, 6) if math.isfinite(value) else None


def summarize(inputs, labels, columns=(), numeric=(), label_kind=None):
    """Profile one site's data. ``inputs`` is records x columns (tabular) or images."""
    inputs = np.asarray(inputs, dtype=float)
    labels = np.asarray(labels)
    profile = {"records": int(len(labels))}

    if inputs.ndim == 2 and columns:
        stats = {}
        for index, name in enumerate(list(columns)[: inputs.shape[1]]):
            values = inputs[:, index]
            present = values[~np.isnan(values)]
            entry = {"missing": _number(1 - len(present) / len(values)) if len(values) else None}
            if name in set(numeric) and len(present):
                q1, median, q3 = np.percentile(present, [25, 50, 75])
                entry.update(q1=_number(q1), median=_number(median), q3=_number(q3))
            stats[str(name)] = entry
        profile["columns"] = stats

    if label_kind == "class_labels":
        values, counts = np.unique(labels.astype(int), return_counts=True)
        profile["class_counts"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
    elif label_kind == "event_labels":
        events = labels[:, 0] if labels.ndim == 2 else labels
        profile["events"] = int(np.sum(events > 0))
    return profile


class SiteProfile(BaseCADREModule):
    def metric(self, columns=(), numeric=(), label_kind=None, **_):
        data = self.train_dataset
        return {"profile": summarize(data.data_input.numpy(), data.data_label.numpy(),
                                     list(columns), list(numeric or ()), label_kind)}

    def rule(self, metric_result, **_):
        return False

    def remedy(self, metric_result, logger, **_):
        return {"ai_ready_dataset": self.train_dataset, "metadata": None}
