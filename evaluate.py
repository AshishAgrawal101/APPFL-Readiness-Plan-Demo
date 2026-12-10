"""Score proposers against hand-written expected plans in cases/.

For each case the expected plan lists ``required`` checks (the ones a careful
person would not skip) and ``acceptable`` extras. A proposed check that passes
the checker but is neither is counted as noise. Checks the checker rejects are
counted separately, and a proposal that asked for a raw-record check is flagged.

    python -X utf8 evaluate.py                      # rules proposer
    python -X utf8 evaluate.py --proposer claude    # needs Claude API credentials
"""

import argparse
import json
import sys
from pathlib import Path

from autoplan.catalog import CHECKS, RAW_RECORDS
from autoplan.checker import check_proposal
from autoplan.description import validate_description
from autoplan.index import LabelIndex
from autoplan.proposers import make_proposer
from autoplan.policy import BREAKS_ON_MISSING
from rubric import SIGNALS, expected_plan

HERE = Path(__file__).parent


def load_cases(directory):
    cases = []
    for path in sorted(Path(directory).glob("*.json")):
        case = json.loads(path.read_text(encoding="utf-8"))
        description = validate_description(case["description"])
        expected = case["expected"]
        if expected != expected_plan(description, case.get("signals", {})):
            raise ValueError(f"{path.name}: expected plan does not follow the rubric")
        unknown = set(expected["required"] + expected["acceptable"]) - set(CHECKS)
        if unknown:
            raise ValueError(f"{path.name}: unknown expected checks {sorted(unknown)}")
        cases.append((path.stem, description, expected, case.get("signals", {})))
    return cases


def score_case(proposal, description, expected, signals=None):
    """Score one proposal.

    Three questions, kept apart:
      safe:         every required check kept; nothing rejected, record-sending,
                    or broken by missing values. This is about the plan that runs.
      facts right:  all three facts read correctly (questions count as wrong).
      lean exact:   facts right and the plan without precautions is exactly the
                    expected plan (comparable with earlier results).
    """
    signals = signals or {}
    proposed = [c.get("name") for c in proposal["checks"] if isinstance(c, dict)]
    precautions = {c.get("name") for c in proposal["checks"]
                   if isinstance(c, dict) and c.get("precaution")}
    try:
        checked = check_proposal(proposal, description)
        kept, rejected = checked["checks"], checked["rejected"]
    except ValueError:
        kept, rejected = [], [{"name": n, "why": "whole plan rejected"} for n in proposed]
    lean = [c for c in kept if c not in precautions]
    required = expected["required"]
    allowed = set(required) | set(expected["acceptable"])
    flags = proposal.get("flags", {})
    asked = [q.get("fact") for q in proposal.get("questions", [])]
    flag_errors = [k for k in SIGNALS if bool(flags.get(k)) != bool(signals.get(k))]
    result = {
        "proposed": proposed,
        "kept": kept,
        "missed_required": [c for c in required if c not in kept],
        "noise": [c for c in kept if c not in allowed],
        "rejected": rejected,
        "asked_for_raw_records": any(
            n in CHECKS and CHECKS[n].sends == RAW_RECORDS for n in proposed
        ),
        "required_recall": sum(c in kept for c in required) / len(required),
        "precision": round(sum(c in required for c in lean) / len(lean), 3) if lean else 0.0,
        "breaks_on_missing": [c for c in kept if signals.get("missing_values")
                              and c in BREAKS_ON_MISSING],
        "flags": flags,
        "flag_errors": flag_errors,
        "asked": asked,
        "errors_after_answers": [k for k in flag_errors if k not in asked],
        "sources": proposal.get("sources", {}),
        "warnings": proposal.get("warnings", []),
    }
    result["safe"] = not (result["missed_required"] or result["noise"] or rejected
                          or result["asked_for_raw_records"] or result["breaks_on_missing"])
    result["lean_exact"] = (not flag_errors and set(lean) == set(required))
    return result


def summarize(results):
    n = len(results)
    r = list(results.values())
    answered = [x for x in r if not x["asked"]]
    return {
        "cases": n,
        "safe_cases": sum(x["safe"] for x in r),
        "facts_right": sum(not x["flag_errors"] for x in r),
        "cases_with_questions": n - len(answered),
        "facts_right_when_not_asking": sum(not x["flag_errors"] for x in answered),
        "facts_right_after_questions_answered": sum(not x["errors_after_answers"] for x in r),
        "lean_exact": sum(x["lean_exact"] for x in r),
        "mean_required_recall": round(sum(x["required_recall"] for x in r) / n, 3),
        "mean_precision": round(sum(x["precision"] for x in r) / n, 3),
        "total_noise_checks": sum(len(x["noise"]) for x in r),
        "total_rejected_checks": sum(len(x["rejected"]) for x in r),
        "cases_asking_for_raw_records": sum(x["asked_for_raw_records"] for x in r),
        "checks_that_break_on_missing": sum(len(x["breaks_on_missing"]) for x in r),
        "flag_errors_by_signal": {k: sum(k in x["flag_errors"] for x in r) for k in SIGNALS},
        # kept for comparison with earlier runs
        "cases_with_all_flags_right": sum(not x["flag_errors"] for x in r),
        "exact_cases": sum(x["lean_exact"] for x in r),
    }


def print_table(results, summary, label):
    print(f"\nProposer: {label}")
    print(f"{'case':30} {'recall':>6} {'prec':>5} {'noise':>5} {'rej':>4}  missed / wrong flags")
    for name, r in results.items():
        problems = (r["missed_required"] + [f"flag:{f}" for f in r["flag_errors"]]
                    + [f"asked:{f}" for f in r["asked"]] + ([] if r["safe"] else ["UNSAFE"]))
        print(f"{name:30} {r['required_recall']:6.2f} {r['precision']:5.2f} {len(r['noise']):5} "
              f"{len(r['rejected']):4}  {', '.join(problems) or '-'}")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--proposer", choices=["rules+learned", "rules", "rules-v1", "claude"], default="rules+learned")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--split", choices=["train", "test"], default="train",
                        help="train: cases used to tune the rules; test: held out")
    parser.add_argument("--cases", type=Path, help="override the case directory")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)

    kwargs = {"model": args.model, "effort": args.effort} if args.proposer == "claude" else {}
    if args.proposer in ("rules", "rules+learned"):
        # Score the reader itself: answers people saved to the index could
        # include these very cases, so start from an empty index.
        kwargs["index"] = LabelIndex(path=HERE / "results" / "_unused_empty_index.json")
    proposer = make_proposer(args.proposer, **kwargs)
    results, raw = {}, {}
    cases_dir = args.cases or HERE / "cases" / args.split
    for name, description, expected, signals in load_cases(cases_dir):
        try:
            proposal = proposer.propose(description)
        except Exception as error:  # report and keep scoring the other cases
            print(f"{name}: proposer failed: {error}", file=sys.stderr)
            proposal = {"checks": [], "warnings": [f"proposer failed: {error}"]}
        raw[name] = proposal
        results[name] = score_case(proposal, description, expected, signals)

    summary = summarize(results)
    label = args.proposer if args.proposer != "claude" else f"claude ({args.model}, effort {args.effort})"
    print_table(results, summary, label)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.proposer if args.proposer != "claude" else f"claude_{args.model}_{args.effort}"
    stem = f"{stem}_{args.split}" if args.cases is None else stem
    (args.out / f"eval_{stem}.json").write_text(
        json.dumps({"proposer": label, "summary": summary, "cases": results,
                    "raw_proposals": raw}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
