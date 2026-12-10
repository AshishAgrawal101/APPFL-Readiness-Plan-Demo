"""The plan policy: which checks a dataset needs, given facts about it.

The same policy builds the expected plans for the test cases (from facts a
person labeled by hand) and the rules proposer's plans (from facts it reads
out of the description text). So a proposer's score measures how well it reads
the description, not whether it agrees with a policy it was never told.

Signals
  missing_values         the text says some values are missing, not recorded,
                         optional, or only measured sometimes
  rare_outcome           the text says the outcome is rare at some sites
  site_measurement_diff  the text says sites measure differently
                         (units, devices, scanners, assays, lab vendors)

Rubric
  R1  every dataset:        sample_size, completeness
  R2  classification:       class_imbalance, class_distribution
  R3  multiclass or rare:   num_classes (a site may have no records of a class)
  R4  time to event:        time_to_event_imbalance
  R5  tabular, 2+ numeric features or a numeric target: outlier_proportion
  R6  tabular, at least half the features binary/categorical: overall_sparsity
  R7  images:               data_shape, brisque
  R8  sites measure differently: data_distribution_plot (tabular), sharpness (images)
  Acceptable extras: other aggregate checks that fit the data. When values are
  expected to be missing, the checks that break on missing values in APPFL 1.12
  (feature_statistics_plot, variance, skewness, kurtosis, entropy) are not
  acceptable, because they return nan or crash the site's report.
"""

from .catalog import AGGREGATE, CHECKS
from .description import label_kind

SIGNALS = ("missing_values", "rare_outcome", "site_measurement_diff")
BREAKS_ON_MISSING = {"feature_statistics_plot", "variance", "skewness", "kurtosis", "entropy"}


def feature_profile(description):
    features = [c for c in description["columns"] if c["role"] in ("feature", "subgroup")]
    numeric = [c for c in features if c["type"] == "numeric"]
    coded = [c for c in features if c["type"] in ("binary", "categorical")]
    target = next((c for c in description["columns"] if c["role"] == "target"), None)
    return {
        "n_features": len(features),
        "n_numeric": len(numeric),
        "mostly_coded": bool(coded) and len(coded) * 2 >= len(features),
        "numeric_target": bool(target) and target["type"] == "numeric",
    }


def plan_for(description, signals):
    unknown = set(signals) - set(SIGNALS)
    if unknown:
        raise ValueError(f"unknown signals: {sorted(unknown)}")
    task, tabular = description["task"], description["modality"] == "tabular"
    labels = label_kind(description)
    profile = feature_profile(description)
    required = ["sample_size", "completeness"]
    if labels == "class_labels":
        required += ["class_imbalance", "class_distribution"]
        if task == "multiclass_classification" or signals.get("rare_outcome"):
            required.append("num_classes")
    if labels == "event_labels":
        required.append("time_to_event_imbalance")
    if tabular:
        if profile["n_numeric"] >= 2 or profile["numeric_target"]:
            required.append("outlier_proportion")
        if profile["mostly_coded"]:
            required.append("overall_sparsity")
        if signals.get("site_measurement_diff"):
            required.append("data_distribution_plot")
    else:
        required += ["data_shape", "brisque"]
        if signals.get("site_measurement_diff"):
            required.append("sharpness")

    acceptable = []
    for name, check in CHECKS.items():
        if name in required or check.sends != AGGREGATE:
            continue
        if check.modality not in ("any", description["modality"]):
            continue
        if check.needs and check.needs != labels:
            continue
        if signals.get("missing_values") and name in BREAKS_ON_MISSING:
            continue
        if name == "feature_correlation_plot" and profile["n_numeric"] < 2:
            continue
        acceptable.append(name)
    return {"required": required, "acceptable": acceptable}
