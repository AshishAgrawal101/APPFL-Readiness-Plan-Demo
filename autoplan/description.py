"""Load and check a dataset description: the only thing the proposer sees.

A description names columns and their roles. It must not carry patient rows,
example values or anything else read from the data, so it can be written by
the study team (or a client) and shared with the server before any data moves.
"""

import json
from pathlib import Path

TASKS = {
    "binary_classification",
    "multiclass_classification",
    "regression",
    "time_to_event",
    "unsupervised",
}
MODALITIES = {"tabular", "image"}
COLUMN_TYPES = {"numeric", "categorical", "binary", "datetime", "id", "text", "image"}
ROLES = {"feature", "target", "event", "time", "subgroup", "id"}
TOP_FIELDS = {"name", "task", "modality", "columns", "notes", "facts"}
# Optional facts the study team states outright, so nothing has to be read from text.
FACT_FIELDS = {"missing_values", "rare_outcome", "site_measurement_diff", "outcome_rate_percent"}
COLUMN_FIELDS = {"name", "type", "role", "description"}
MAX_TEXT = 300
MAX_COLUMNS = 200


def _text(value, field, limit=MAX_TEXT):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    if len(value) > limit:
        raise ValueError(f"{field} is longer than {limit} characters")
    return value.strip()


def validate_description(raw):
    """Return a cleaned copy of a description, or raise ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("description must be a JSON object")
    extra = set(raw) - TOP_FIELDS
    if extra:
        # Catches "rows", "sample", "data" and anything else that could carry records.
        raise ValueError(f"unexpected description fields: {sorted(extra)}")
    for field in ("name", "task", "modality", "columns"):
        if field not in raw:
            raise ValueError(f"description needs {field}")
    task, modality = raw["task"], raw["modality"]
    if task not in TASKS:
        raise ValueError(f"task must be one of {sorted(TASKS)}")
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {sorted(MODALITIES)}")
    columns = raw["columns"]
    if not isinstance(columns, list) or not columns or len(columns) > MAX_COLUMNS:
        raise ValueError(f"columns must be a list of 1 to {MAX_COLUMNS} entries")

    cleaned, names = [], set()
    for index, column in enumerate(columns):
        where = f"column {index}"
        if not isinstance(column, dict):
            raise ValueError(f"{where} must be an object")
        extra = set(column) - COLUMN_FIELDS
        if extra:
            raise ValueError(f"{where} has unexpected fields: {sorted(extra)}")
        name = _text(column.get("name"), f"{where} name", 80)
        if name in names:
            raise ValueError(f"duplicate column name: {name}")
        names.add(name)
        if column.get("type") not in COLUMN_TYPES:
            raise ValueError(f"{where} type must be one of {sorted(COLUMN_TYPES)}")
        if column.get("role") not in ROLES:
            raise ValueError(f"{where} role must be one of {sorted(ROLES)}")
        entry = {"name": name, "type": column["type"], "role": column["role"]}
        if "description" in column:
            entry["description"] = _text(column["description"], f"{where} description")
        cleaned.append(entry)

    roles = [c["role"] for c in cleaned]
    if task.endswith("classification") or task == "regression":
        if roles.count("target") != 1:
            raise ValueError(f"{task} needs exactly one target column")
    if task == "time_to_event" and (roles.count("event") != 1 or roles.count("time") != 1):
        raise ValueError("time_to_event needs exactly one event and one time column")
    if task == "unsupervised" and {"target", "event", "time"} & set(roles):
        raise ValueError("unsupervised data cannot have target, event or time columns")
    if not any(role == "feature" for role in roles):
        raise ValueError("description needs at least one feature column")

    result = {"name": _text(raw["name"], "name", 120), "task": task,
              "modality": modality, "columns": cleaned}
    if "notes" in raw:
        result["notes"] = _text(raw["notes"], "notes", 600)
    if "facts" in raw:
        result["facts"] = _facts(raw["facts"], task)
    return result


def _facts(raw, task):
    if not isinstance(raw, dict):
        raise ValueError("facts must be an object")
    extra = set(raw) - FACT_FIELDS
    if extra:
        raise ValueError(f"unexpected facts: {sorted(extra)}; allowed: {sorted(FACT_FIELDS)}")
    facts = {}
    for name in ("missing_values", "rare_outcome", "site_measurement_diff"):
        if name in raw:
            if not isinstance(raw[name], bool):
                raise ValueError(f"facts.{name} must be true or false")
            facts[name] = raw[name]
    if "outcome_rate_percent" in raw:
        rate = raw["outcome_rate_percent"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 <= rate <= 100:
            raise ValueError("facts.outcome_rate_percent must be a number from 0 to 100")
        if task in ("regression", "unsupervised"):
            raise ValueError("facts.outcome_rate_percent needs a classification or time-to-event task")
        rare = rate <= 5.0
        if facts.get("rare_outcome", rare) != rare:
            raise ValueError("facts.rare_outcome disagrees with facts.outcome_rate_percent")
        facts["rare_outcome"] = rare
        facts["outcome_rate_percent"] = float(rate)
    return facts


def load_description(path):
    def no_duplicates(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"duplicate field: {key}")
            fields[key] = value
        return fields

    raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicates)
    if isinstance(raw, dict) and {"description", "expected"} <= set(raw) <= {"description", "expected", "signals"}:
        raw = raw["description"]  # a test case from cases/: plan from the description only
    return validate_description(raw)


def label_kind(description):
    """What the clients' labels are: class labels, event labels or none."""
    task = description["task"]
    if task.endswith("classification"):
        return "class_labels"
    if task == "time_to_event":
        return "event_labels"
    return None
