"""Score the two-round planner: facts read from text alone vs. measured at hospitals.

    python -X utf8 evaluate_profile.py --cases cases/blind4

For every case, four synthetic hospitals are built so that their data matches
the case's answer key (values missing or not, outcome rare or not, a site that
measures differently or not), with the ordinary noise real hospitals have:
different sizes, different patient mixes, outcome rates near the 5% line.
Each hospital is profiled with the same code that runs inside an APPFL client
(profile_module.summarize), and the facts are read from those numbers.

Be clear about what this measures. Missing values and rare outcomes are counted
in the data, so on real data they are right by construction; here they can
only go wrong near the 5% line. The real test is site differences, and the
result depends on what kinds of differences are simulated. So the report also
breaks site differences down by kind and size, instead of giving one number.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from autoplan.aidrin_bridge import model_columns
from autoplan.description import label_kind
from autoplan.index import LabelIndex
from autoplan.policy import SIGNALS
from autoplan.profile_module import summarize
from autoplan.profile_round import facts_from_profiles, module_configs
from autoplan.proposers import make_proposer
from evaluate import load_cases, score_case

HERE = Path(__file__).parent
UNIT_FACTORS = (2.2046, 0.4536, 88.4, 1 / 88.4, 18.0, 1 / 18.0, 10.0, 0.1, 2.54, 1000.0)


def truth_sites(description, truth, seed):
    """Four hospitals whose data matches ``truth``. Returns (sites, what_was_done)."""
    rng = np.random.default_rng(seed)
    columns = model_columns(description)
    sizes = rng.integers(80, 800, 4)
    done = {}

    # Column baselines shared by all hospitals, then each hospital's own patient mix.
    base = []
    for column in columns:
        if column["type"] == "numeric":
            mean = rng.uniform(1, 200)
            base.append(("numeric", mean, mean * rng.uniform(0.1, 0.4)))
        elif column["type"] == "binary":
            base.append(("binary", rng.uniform(0.1, 0.6), None))
        else:
            base.append(("categorical", 4, None))

    # Outcome share: rare means 0.5-5% pooled; otherwise mostly common, sometimes near the line.
    if truth.get("rare_outcome"):
        rate = rng.uniform(0.005, 0.05)
    else:
        rate = rng.uniform(0.10, 0.50) if rng.random() < 0.7 else rng.uniform(0.055, 0.10)
    done["outcome_rate"] = round(rate, 4)

    diff = None
    numeric_index = [i for i, b in enumerate(base) if b[0] == "numeric"]
    if truth.get("site_measurement_diff") and numeric_index:
        column, site = int(rng.choice(numeric_index)), int(rng.integers(4))
        if rng.random() < 0.4:
            diff = ("unit", column, site, float(rng.choice(UNIT_FACTORS)))
        elif rng.random() < 0.5:
            diff = ("offset", column, site, float(rng.uniform(0.25, 2.5)))
        else:
            diff = ("scale", column, site, float(rng.uniform(1.1, 1.6)))
        done["site_diff"] = {"kind": diff[0], "column": columns[column]["name"], "size": round(diff[3], 3)}

    missing_cells = []
    if truth.get("missing_values") and columns:
        for column in rng.choice(len(columns), int(rng.integers(1, min(3, len(columns)) + 1)), replace=False):
            for site in rng.choice(4, int(rng.integers(1, 5)), replace=False):
                missing_cells.append((int(site), int(column), rng.uniform(0.01, 0.30)))

    kind, task = label_kind(description), description["task"]
    sites = []
    for site, count in enumerate(sizes):
        values = []
        for index, (column_kind, a, b) in enumerate(base):
            if column_kind == "numeric":
                shift, scale = rng.normal(0, 0.35) * b, rng.uniform(0.85, 1.15)
                column_values = rng.normal(a + shift, b * scale, count)
                if diff and diff[1] == index and diff[2] == site:
                    if diff[0] == "unit":
                        column_values = column_values * diff[3]
                    elif diff[0] == "offset":
                        column_values = column_values + diff[3] * b
                    else:
                        column_values = column_values * diff[3]
            elif column_kind == "binary":
                column_values = (rng.random(count) < np.clip(a + rng.normal(0, 0.05), 0.01, 0.99)).astype(float)
            else:
                column_values = rng.integers(0, a, count).astype(float)
            values.append(column_values)
        inputs = np.column_stack(values) if values else np.zeros((count, 1))
        for missing_site, column, share in missing_cells:
            if missing_site == site:
                holes = rng.random(count) < share
                holes[rng.integers(count)] = True  # at least one
                inputs[holes, column] = np.nan

        site_rate = float(np.clip(rate * rng.uniform(0.6, 1.4), 0.0005, 0.95))
        if task == "binary_classification":
            labels = (rng.random(count) < site_rate).astype(int)
        elif task == "multiclass_classification":
            rest = (1 - site_rate) / 2
            labels = rng.choice(3, count, p=[site_rate, rest, rest])
        elif task == "time_to_event":
            labels = np.column_stack([(rng.random(count) < site_rate).astype(float), rng.random(count)])
        else:
            labels = rng.normal(5, 2, count)
        sites.append((f"hospital_{'abcd'[site]}", inputs, labels))
    return sites, done


def profiles_for(description, sites):
    kwargs = module_configs(description)["cadremodule_kwargs"]
    if description["modality"] != "tabular":  # images: only label counts are profiled here
        kwargs = {**kwargs, "columns": [], "numeric": []}
    return {name: summarize(inputs, labels, **kwargs) for name, inputs, labels in sites}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=HERE / "cases" / "blind4")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    proposer = make_proposer("rules+learned", index=LabelIndex(path=HERE / "results" / "_unused_empty_index.json"))
    rows, by_kind = {}, Counter()
    for offset, (name, description, expected, truth) in enumerate(load_cases(args.cases)):
        sites, done = truth_sites(description, truth, args.seed * 1000 + offset)
        measured = facts_from_profiles(description, profiles_for(description, sites))
        text = proposer.propose(description)
        both = proposer.propose(description, measured)
        wrong_text = [s for s in SIGNALS if bool(text["flags"][s]) != bool(truth.get(s))]
        wrong_both = [s for s in SIGNALS if bool(both["flags"][s]) != bool(truth.get(s))]
        score_text = score_case(text, description, expected, truth)
        score_both = score_case(both, description, expected, truth)
        rows[name] = {"wrong_text_only": wrong_text, "wrong_two_round": wrong_both,
                      "safe_text_only": score_text["safe"], "safe_two_round": score_both["safe"],
                      "right_after_answers_text_only": not score_text["errors_after_answers"],
                      "right_after_answers_two_round": not score_both["errors_after_answers"],
                      "site_truth": bool(truth.get("site_measurement_diff")),
                      "asked_text_only": bool(text["questions"]), "asked_two_round": bool(both["questions"]),
                      "measured": {k: v[0] for k, v in measured.items()},
                      "evidence": {k: v[1] for k, v in measured.items()}, "simulated": done}
        if "site_diff" in done:
            kind = done["site_diff"]["kind"]
            if measured["site_measurement_diff"][0] is None:
                by_kind["not measurable (no numeric columns profiled)"] += 1
            else:
                big = kind == "unit" or (kind == "offset" and done["site_diff"]["size"] >= 1.5)
                label = f"{kind} ({'large' if big else 'small'})" if kind != "unit" else "unit"
                by_kind[(label, "seen")] += bool(measured["site_measurement_diff"][0])
                by_kind[(label, "total")] += 1

    n = len(rows)
    count = lambda key, s=None: sum(  # noqa: E731
        (s in r[key]) if s else not r[key] for r in rows.values())
    negatives = [r for name, r in rows.items() if not r["simulated"].get("site_diff")
                 and r["measured"]["site_measurement_diff"] is not None]
    summary = {
        "cases": n,
        "all_three_right": {"text_only": count("wrong_text_only"), "two_round": count("wrong_two_round")},
        "wrong_by_fact": {s: {"text_only": count("wrong_text_only", s), "two_round": count("wrong_two_round", s)}
                          for s in SIGNALS},
        "safe_plans": {"text_only": sum(r["safe_text_only"] for r in rows.values()),
                       "two_round": sum(r["safe_two_round"] for r in rows.values())},
        "right_after_questions_answered": {
            "text_only": sum(r["right_after_answers_text_only"] for r in rows.values()),
            "two_round": sum(r["right_after_answers_two_round"] for r in rows.values())},
        "two_round_site_errors": {
            "missed_real_difference": sum("site_measurement_diff" in r["wrong_two_round"] and r["site_truth"]
                                          for r in rows.values()),
            "false_alarm_from_summaries": sum("site_measurement_diff" in r["wrong_two_round"]
                                              and not r["site_truth"] and bool(r["measured"]["site_measurement_diff"])
                                              for r in rows.values()),
            "false_alarm_from_text": sum("site_measurement_diff" in r["wrong_two_round"]
                                         and not r["site_truth"] and not r["measured"]["site_measurement_diff"]
                                         for r in rows.values())},
        "cases_with_questions": {"text_only": sum(r["asked_text_only"] for r in rows.values()),
                                 "two_round": sum(r["asked_two_round"] for r in rows.values())},
        "site_diff_seen_in_profiles_by_kind": {
            **{k: f"{by_kind[(k, 'seen')]}/{by_kind[(k, 'total')]}"
               for k in ("unit", "offset (large)", "offset (small)", "scale (small)")},
            "not measurable": by_kind["not measurable (no numeric columns profiled)"]},
        "site_diff_false_alarms_from_profiles": f"{sum(bool(r['measured']['site_measurement_diff']) for r in negatives)}"
                                                f"/{len(negatives)}",
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
