"""Check a proposed plan against the catalog and the description.

The proposer (rules or a language model) is never trusted. Every proposed
check passes through here; anything unknown, wrong for the data, or that would
send records off the client is dropped with a reason the reviewer can read.
"""

from .catalog import CHECKS, INDIVIDUAL_VALUES, RAW_RECORDS
from .description import label_kind

MAX_REASON = 400


def check_proposal(proposal, description, allow_individual_values=False):
    """Return {"checks": [...], "reasons": {...}, "rejected": [...], "cautions": {...}}.

    ``checks`` keeps the proposer's order. Raises ValueError if the proposal is
    malformed or nothing survives.
    """
    if not isinstance(proposal, dict) or not isinstance(proposal.get("checks"), list):
        raise ValueError("proposal needs a list of checks")
    labels = label_kind(description)
    modality = description["modality"]
    n_features = sum(c["role"] in ("feature", "subgroup") for c in description["columns"])
    kept, reasons, rejected = [], {}, []

    for item in proposal["checks"]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            rejected.append({"name": repr(item)[:80], "why": "not a named check"})
            continue
        name = item["name"]
        reason = item.get("reason", "")
        reason = reason[:MAX_REASON] if isinstance(reason, str) else ""
        check = CHECKS.get(name)
        if check is None:
            why = "not an APPFL readiness check"
        elif name in reasons:
            why = "proposed twice"
        elif check.sends == RAW_RECORDS:
            why = "sends records or per-record values to the server"
        elif check.sends == INDIVIDUAL_VALUES and not allow_individual_values:
            why = "can reveal a real record's value; needs explicit permission"
        elif check.modality not in ("any", modality):
            why = f"only works on {check.modality} data, this is {modality}"
        elif name == "outlier_detection_plot" and n_features > 14:
            why = f"APPFL's box-plot grid holds 14 features; this data has {n_features}"
        elif check.needs and check.needs != labels:
            needed = check.needs.replace("_", " ")
            why = f"needs {needed}, but the task is {description['task']}"
        else:
            kept.append(name)
            reasons[name] = reason
            continue
        rejected.append({"name": name[:80], "why": why})

    if not kept:
        raise ValueError("no proposed check passed validation")
    cautions = {n: CHECKS[n].caveat for n in kept if CHECKS[n].caveat}
    return {"checks": kept, "reasons": reasons, "rejected": rejected, "cautions": cautions}


def appfl_dr_metrics(checks):
    """Turn checked names into APPFL's ``data_readiness_configs.dr_metrics``."""
    metrics = {}
    for name in checks:
        check = CHECKS[name]  # KeyError here means the list skipped check_proposal
        if check.section == "metric":
            metrics[name] = True
        else:
            metrics.setdefault(check.section, {})[name] = True
    return metrics
