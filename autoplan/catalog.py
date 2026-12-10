"""The readiness checks a server can ask APPFL clients to run.

Names and sections match ``ClientAgent.generate_readiness_report`` in APPFL
(src/appfl/agent/client.py). Each entry also records what the check needs from
the data and what leaves the client, which APPFL itself does not track.

``sends`` levels:
  aggregate          only summary numbers or binned plots leave the client
  individual_values  the result can contain a real record's value
                     (a minimum, a maximum, an outlier point in a box plot)
  raw_records        whole records or per-record coordinates leave the client
"""

from dataclasses import dataclass

AGGREGATE = "aggregate"
INDIVIDUAL_VALUES = "individual_values"
RAW_RECORDS = "raw_records"


@dataclass(frozen=True)
class Check:
    name: str
    section: str  # "metric", "plot" or "combine": where it goes in dr_metrics
    modality: str  # "tabular", "image" or "any"
    needs: str | None  # "class_labels", "event_labels" or None
    sends: str
    purpose: str
    caveat: str = ""  # known problem in APPFL 1.12, found by running it


CHECKS = {
    check.name: check
    for check in (
        Check("sample_size", "metric", "any", None, AGGREGATE,
              "Number of records at the site; flags sites too small to trust."),
        Check("num_classes", "metric", "any", "class_labels", AGGREGATE,
              "Number of distinct label values; flags a site missing a class."),
        Check("class_imbalance", "metric", "any", "class_labels", AGGREGATE,
              "Imbalance degree of the labels; flags rare outcomes."),
        Check("class_distribution", "metric", "any", "class_labels", AGGREGATE,
              "Count of records per label value."),
        Check("data_shape", "metric", "any", None, AGGREGATE,
              "Shape of the input tensor; catches sites with different features."),
        Check("completeness", "metric", "any", None, AGGREGATE,
              "Share of input values that are not missing."),
        Check("overall_sparsity", "metric", "any", None, AGGREGATE,
              "Share of input values that are exactly zero."),
        Check("variance", "metric", "any", None, AGGREGATE,
              caveat="Returns nan if any input value is missing (APPFL 1.12).", purpose="Variance of all input values."),
        Check("skewness", "metric", "any", None, AGGREGATE,
              caveat="Returns nan if any input value is missing (APPFL 1.12).", purpose="Skewness of all input values."),
        Check("entropy", "metric", "any", None, AGGREGATE,
              caveat="Returns nan if any input value is missing (APPFL 1.12).", purpose="Entropy of the input values."),
        Check("kurtosis", "metric", "any", None, AGGREGATE,
              caveat="Returns nan if any input value is missing (APPFL 1.12).", purpose="Kurtosis of all input values."),
        Check("outlier_proportion", "metric", "tabular", None, AGGREGATE,
              "Share of values outside 1.5 IQR, feature by feature.",
              caveat="Counts 0 outliers in any feature with a missing value (APPFL 1.12)."),
        Check("time_to_event_imbalance", "metric", "any", "event_labels", AGGREGATE,
              "Balance between observed events and censored records.",
              caveat="Crashes when the client dataset has a data_label attribute (APPFL 1.12)."),
        Check("data_range", "metric", "any", None, INDIVIDUAL_VALUES,
              "Minimum and maximum input value, which are real records' values."),
        Check("brisque", "metric", "image", None, AGGREGATE,
              "No-reference image quality score."),
        Check("total_variation", "metric", "image", None, AGGREGATE,
              "Image noise measured as total variation."),
        Check("sharpness", "metric", "image", None, AGGREGATE,
              "Average image sharpness."),
        Check("class_distribution_plot", "plot", "any", "class_labels", AGGREGATE,
              "Bar chart of records per label value."),
        Check("data_distribution_plot", "plot", "any", None, AGGREGATE,
              "Histogram of input values."),
        Check("class_variance_plot", "plot", "any", "class_labels", AGGREGATE,
              "Variance of the inputs within each class."),
        Check("feature_correlation_plot", "plot", "tabular", None, AGGREGATE,
              "Correlation matrix of the features."),
        Check("feature_statistics_plot", "plot", "tabular", None, AGGREGATE,
              "Mean and spread of each feature.",
              caveat="Crashes the whole site report if any value is missing (APPFL 1.12)."),
        Check("outlier_detection_plot", "plot", "tabular", None, INDIVIDUAL_VALUES,
              "Box plot per feature; outlier points are real records' values.",
              caveat="Crashes with more than 14 features (APPFL 1.12)."),
        Check("data_sample_plot", "plot", "image", None, RAW_RECORDS,
              "Pictures of 10 random records sent to the server."),
        Check("feature_space_distribution", "combine", "any", None, RAW_RECORDS,
              "PCA coordinates of every record sent to the server."),
    )
}
