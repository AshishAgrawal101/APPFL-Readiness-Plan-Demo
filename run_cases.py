"""Propose, approve and run every tabular case in a folder; save results/runs/<case>.json.

    python -X utf8 run_cases.py              # cases/train
    python -X utf8 run_cases.py cases/test

Each plan goes through the same steps as propose.py: profile the hospitals
(round 1), propose with the free proposer from the measured facts, save the plan, re-load and re-check it, then run APPFL (and the
approved AIDRIN metrics) on four synthetic hospitals. A plan with an open
question is skipped, not guessed.
"""

import argparse
import json
import sys
from pathlib import Path

from autoplan.description import load_description
from autoplan.runner import run_plan
from propose import load_reviewed_plan, main as propose_main

HERE = Path(__file__).parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "cases" / "train")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results" / "runs")
    args = parser.parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for path in sorted(args.folder.glob("*.json")):
        try:
            description = load_description(path)
        except ValueError:
            continue  # answer keys and other non-description files
        if description["modality"] != "tabular":
            summary[path.stem] = "skipped: not tabular"
            continue
        if propose_main([str(path), "--profile", "--output-dir", str(args.output_dir)]) != 0:
            summary[path.stem] = "no plan"
            continue
        plan_path = args.output_dir / f"{path.stem}_plan.json"
        try:
            checked = load_reviewed_plan(plan_path, description)
        except ValueError as error:
            summary[path.stem] = f"skipped: {error}"
            continue
        result = run_plan(description, checked, args.output_dir / path.stem)
        (args.results_dir / f"{path.stem}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8")
        failed = sorted({f"{site}:{check}" for site, checks in result["client_failures"].items()
                         for check in checks})
        flags = {site: r.get("flags", []) for site, r in result.get("aidrin_results", {}).items()}
        summary[path.stem] = {"ran": len(checked["checks"]), "aidrin": len(checked["aidrin_checks"]),
                              "failed": failed, "aidrin_flags": flags}
        print(f"== {path.stem}: {summary[path.stem]}", flush=True)
    (args.results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
