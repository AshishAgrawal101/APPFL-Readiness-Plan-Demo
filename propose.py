"""Propose readiness checks from a dataset description, then run them after approval.

Step 1, propose. Two ways:
    python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --profile
        Round 1: each hospital sends only summary numbers (counts, missing
        shares, quartiles), and the facts are measured from them. Recommended.
    python -X utf8 propose.py cases/train/01_thyroid_recurrence.json
        Nothing leaves any hospital; the facts are read from the description.

This prints the plan and saves it to output/<case>_plan.json. Read it, delete any
check you do not want, then

Step 2, run exactly that saved plan with APPFL on synthetic hospitals:
    python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --run output/01_thyroid_recurrence_plan.json --approve

If the reader is unsure about a fact, the plan lists a question and cannot run
until it is answered:
    python -X utf8 propose.py my_dataset.json --answer missing_values=yes
Each answer is saved to autoplan/label_index.json, so the same sentence is never
asked about again, and the next retrain learns from it. To let the Claude API
answer instead of you (costs a little; needs `ant auth login` or ANTHROPIC_API_KEY):
    python -X utf8 propose.py my_dataset.json --ask-ai
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from autoplan.catalog import CHECKS
from autoplan.aidrin_bridge import check_aidrin, plan_section
from autoplan.checker import check_proposal
from autoplan.description import load_description
from autoplan.index import ClaudeLabeler, LabelIndex
from autoplan.policy import SIGNALS
from autoplan.proposers import make_proposer

HERE = Path(__file__).parent


def fingerprint(description):
    text = json.dumps(description, sort_keys=True).encode("utf-8")
    return hashlib.sha256(text).hexdigest()[:16]


def show(plan):
    print(f"Proposed by: {plan['proposer']}")
    print("Checks that passed validation:")
    for name in plan["checks"]:
        check = CHECKS[name]
        print(f"  - {name} [{check.section}, sends {check.sends}]: {plan['reasons'].get(name, '')}")
    if plan["rejected"]:
        print("Dropped by the checker:")
        for item in plan["rejected"]:
            print(f"  - {item['name']}: {item['why']}")
    for name, caveat in plan.get("cautions", {}).items():
        print(f"Caution, {name}: {caveat}")
    for warning in plan["warnings"]:
        print(f"Warning: {warning}")
    aidrin = plan.get("aidrin")
    if aidrin:
        print(f"AIDRIN {aidrin['version'] or '(not installed)'} recommends, for {', '.join(aidrin['intents'])}:")
        for item in aidrin["recommendations"]:
            print(f"  - {item['metric']} [{item['priority']}]: {item['status']}")
        if aidrin.get("note"):
            print(f"  {aidrin['note']}")
    for fact, item in (plan.get("measured") or {}).items():
        shown = {True: "yes", False: "no", None: "cannot tell"}[item["value"]]
        print(f"Measured at the hospitals, {fact}: {shown} ({item['evidence']})")
    for q in plan.get("questions", []):
        print(f"Question ({q['fact']}): {q['question']}")
        print(f"  because of {q['because']}")
        print(f"  answer with: {q['answer_with']}")


YES, NO = {"yes", "y", "true", "1"}, {"no", "n", "false", "0"}


def parse_answers(items):
    answers = {}
    for item in items or []:
        fact, _, value = item.partition("=")
        if fact not in SIGNALS or value.lower() not in YES | NO:
            raise ValueError(f"--answer must look like missing_values=yes; got {item!r}")
        answers[fact] = value.lower() in YES
    return answers


def propose(description, args):
    kwargs = {"model": args.model, "effort": args.effort} if args.proposer == "claude" else {}
    if args.proposer != "claude" and args.ask_ai:
        kwargs["ai_labeler"] = ClaudeLabeler(model=args.ai_model)
    proposer = make_proposer(args.proposer, **kwargs)
    original = description
    measured, profiles = None, None
    if getattr(args, "profile", False):
        if args.proposer == "claude":
            raise ValueError("--profile works with the free reader (rules+learned or rules)")
        profiles, measured = profile_hospitals(description, args.output_dir / args.stem)
    answers = parse_answers(args.answer)
    if answers:
        # Save each answer against the sentence that raised the question.
        first = proposer.propose(description, measured) if measured else proposer.propose(description)
        index = LabelIndex()
        for q in first.get("questions", []):
            if q["fact"] in answers:
                index.add(q["sentence"], q["where"], {q["fact"]: answers[q["fact"]]}, source="person")
        description = {**description, "facts": {**description.get("facts", {}), **answers}}
    proposal = proposer.propose(description, measured) if measured else proposer.propose(description)
    checked = check_proposal(proposal, description, args.allow_individual_values)
    return {
        # The file's description, not the one with answers merged in, so --run can match it.
        "description_fingerprint": fingerprint(original),
        "proposer": proposal["proposer"],
        "checks": checked["checks"],
        "reasons": checked["reasons"],
        "rejected": checked["rejected"],
        "cautions": checked["cautions"],
        "warnings": proposal.get("warnings", []),
        "questions": proposal.get("questions", []),
        "facts": proposal.get("flags", {}),
        "fact_sources": proposal.get("sources", {}),
        "answers": answers,
        "allow_individual_values": args.allow_individual_values,
        "aidrin": None if args.no_aidrin else plan_section(description),
        "measured": {k: {"value": v, "evidence": why} for k, (v, why) in (measured or {}).items()},
        "hospital_profiles": profiles,
    }


def profile_hospitals(description, output_dir):
    """Round 1: each (synthetic) hospital sends a summary; read the facts from them."""
    if description["modality"] != "tabular":
        raise ValueError("--profile needs tabular data; use the description alone for images")
    from autoplan.profile_round import facts_from_profiles, module_configs
    from autoplan.runner import default_sites, run_profile_round

    profiles = run_profile_round(description, output_dir / "profile", default_sites(description),
                                 module_configs(description))
    return profiles, facts_from_profiles(description, profiles)


def load_reviewed_plan(path, description):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or not isinstance(plan.get("checks"), list):
        raise ValueError("plan file needs a list of checks")
    if plan.get("description_fingerprint") != fingerprint(description):
        raise ValueError("plan was made for a different description")
    if plan.get("questions"):
        facts = ", ".join(q["fact"] for q in plan["questions"])
        raise ValueError(f"plan has unanswered questions ({facts}); propose again with --answer")
    # Re-check: the file may have been edited by hand after it was proposed.
    proposal = {"checks": [{"name": n, "reason": plan.get("reasons", {}).get(n, "")}
                           for n in plan["checks"]]}
    checked = check_proposal(proposal, description, bool(plan.get("allow_individual_values")))
    aidrin = plan.get("aidrin") or {}
    kept, rejected = check_aidrin(aidrin.get("checks", []), description)
    bad_items = checked["rejected"] + rejected
    if bad_items:
        bad = ", ".join(f"{r['name']} ({r['why']})" for r in bad_items)
        raise ValueError(f"plan file contains checks that fail validation: {bad}")
    return {**checked, "aidrin_checks": kept}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("description", type=Path)
    parser.add_argument("--proposer", choices=["rules+learned", "rules", "claude"], default="rules+learned")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--allow-individual-values", action="store_true",
                        help="let checks that can reveal one record's value through")
    parser.add_argument("--answer", action="append", metavar="FACT=yes|no",
                        help="answer a question the reader asked (repeatable)")
    parser.add_argument("--ask-ai", action="store_true",
                        help="let the Claude API answer unsure facts (saved to the index)")
    parser.add_argument("--ai-model", default="claude-haiku-5-5")
    parser.add_argument("--profile", action="store_true",
                        help="round 1: each hospital sends summary numbers first, and the facts are "
                             "measured from them instead of read from the text")
    parser.add_argument("--no-aidrin", action="store_true",
                        help="leave AIDRIN's recommendations out of the plan")
    parser.add_argument("--run", type=Path, help="saved plan file to run")
    parser.add_argument("--approve", action="store_true", help="confirm running --run")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    args = parser.parse_args(argv)

    try:
        description = load_description(args.description)
    except (OSError, ValueError) as error:
        print(f"Invalid description: {error}", file=sys.stderr)
        return 2
    stem = args.stem = args.description.stem

    if args.run is None:
        try:
            plan = propose(description, args)
        except (RuntimeError, ValueError, ImportError) as error:
            print(f"No plan: {error}", file=sys.stderr)
            return 2
        show(plan)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{stem}_plan.json"
        path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"\nNo client checks ran. Plan saved to {path}")
        print("Review or edit it, then rerun with --run <plan> --approve.")
        return 0

    try:
        checked = load_reviewed_plan(args.run, description)
    except (OSError, ValueError) as error:
        print(f"Plan not run: {error}", file=sys.stderr)
        return 2
    if not args.approve:
        print("Plan is valid. Nothing ran; add --approve to run it:")
        print("  " + ", ".join(checked["checks"]))
        if checked["aidrin_checks"]:
            print("  AIDRIN: " + ", ".join(checked["aidrin_checks"]))
        return 0
    from autoplan.runner import run_plan

    try:
        result = run_plan(description, checked, args.output_dir / stem)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Run failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    print(f"APPFL report: {(args.output_dir / stem / 'readiness_report.html').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
