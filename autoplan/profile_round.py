"""Round 1: read the three facts from each hospital's summary numbers.

Instead of guessing from how a description is worded, each hospital first runs
profile_module.py (through APPFL's CADRE hook) and sends back counts, missing
shares and per-column quartiles. The facts are then measured:

  missing_values         some column has a missing value at some hospital
  rare_outcome           the outcome (smallest class, or events) is 5% or less
                         of all records pooled across hospitals
  site_measurement_diff  for some numeric column, the middle half of the values
                         (first to third quartile) at one hospital does not
                         overlap the middle half at another, and either the
                         medians differ by 1.8 times or more (a unit mix-up:
                         mg/dL against umol/L, pounds against kilograms) or the
                         gap is at least half the width of the middle half (a
                         large device or assay offset). Ordinary differences
                         between patient groups rarely do either.

The first two are measured, not inferred, so they override the text. Site
differences smaller than that gap (a lab calibrated a few percent off) do not
show in quartiles, so a "no" here leaves the decision to the text reader, and
a "yes" from either side wins.
"""

from pathlib import Path

from .aidrin_bridge import label_name, model_columns
from .description import label_kind

RARE_SHARE = 0.05
MIN_RECORDS = 20  # quartiles from fewer records are too noisy to compare
UNIT_RATIO = 1.8  # no patient mix moves a median this far; unit factors are 2.2 or more
GAP_SHARE = 0.5


def module_configs(description):
    columns = model_columns(description)
    return {
        "cadremodule_path": str(Path(__file__).with_name("profile_module.py")),
        "cadremodule_name": "SiteProfile",
        "remedy_action": False,
        "cadremodule_kwargs": {
            "columns": [c["name"] for c in columns],
            "numeric": [c["name"] for c in columns if c["type"] == "numeric"],
            "label_kind": label_kind(description),
        },
    }


def _missing(profiles):
    found = [(site, name, entry["missing"])
             for site, profile in profiles.items()
             for name, entry in profile.get("columns", {}).items()
             if entry.get("missing")]
    if not found:
        checked = any(p.get("columns") for p in profiles.values())
        return (False, "no missing values at any hospital") if checked else (None, "no column data")
    site, name, share = max(found, key=lambda f: f[2])
    more = f" (and {len(found) - 1} more column/hospital pairs)" if len(found) > 1 else ""
    return True, f"{site}: {share:.1%} of {name} missing{more}"


def _rare(description, profiles):
    kind = label_kind(description)
    total = sum(p["records"] for p in profiles.values())
    if not total:
        return None, "no records"
    if kind == "class_labels":
        counts = {}
        for profile in profiles.values():
            for value, count in profile.get("class_counts", {}).items():
                counts[value] = counts.get(value, 0) + count
        if not counts:
            return None, "no label counts"
        if description["task"] == "binary_classification" and len(counts) < 2:
            value, count = "positive", 0
        else:
            value, count = min(counts.items(), key=lambda item: item[1])
        share = count / total
        name = label_name(description)
        return share <= RARE_SHARE, f"{name}={value} is {share:.1%} of {total} records ({count})"
    if kind == "event_labels":
        events = sum(p.get("events", 0) for p in profiles.values())
        share = events / total
        return share <= RARE_SHARE, f"events are {share:.1%} of {total} records ({events})"
    return False, "no outcome classes to be rare (task is " + description["task"] + ")"


def _site_diff(description, profiles):
    numeric = [c["name"] for c in model_columns(description) if c["type"] == "numeric"]
    if not numeric:
        return None, "no numeric columns to compare"
    best, compared = None, False
    for name in numeric:
        boxes = []
        for site, profile in profiles.items():
            entry = profile.get("columns", {}).get(name, {})
            if profile["records"] >= MIN_RECORDS and entry.get("q1") is not None:
                boxes.append((site, entry["q1"], entry["median"], entry["q3"]))
        compared = compared or len(boxes) >= 2
        for site_a, q1_a, median_a, q3_a in boxes:
            for site_b, q1_b, median_b, q3_b in boxes:
                spread = max(q3_a - q1_a, q3_b - q1_b)
                gap = q1_a - q3_b
                if spread <= 0 or gap <= 0:
                    continue
                ratio = median_a / median_b if median_b > 0 and median_a > 0 else 1.0
                if (ratio >= UNIT_RATIO or gap >= GAP_SHARE * spread) and (
                        best is None or gap / spread > best[0]):
                    best = (gap / spread, name, site_a, (q1_a, q3_a), site_b, (q1_b, q3_b))
    if not compared:
        return None, "no numeric column was profiled at two or more hospitals"
    if best is None:
        return False, "no numeric column is shifted far enough between hospitals to show"
    _, name, site_a, box_a, site_b, box_b = best
    return True, (f"{name}: middle half {box_a[0]:.3g}-{box_a[1]:.3g} at {site_a} does not "
                  f"overlap {box_b[0]:.3g}-{box_b[1]:.3g} at {site_b} (units or devices?)")


def facts_from_profiles(description, profiles):
    """Return {fact: (value, evidence)}; value None means the profile cannot tell."""
    return {
        "missing_values": _missing(profiles),
        "rare_outcome": _rare(description, profiles),
        "site_measurement_diff": _site_diff(description, profiles),
    }
