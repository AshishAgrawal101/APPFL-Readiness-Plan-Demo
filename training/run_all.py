"""One command: retrain the sentence model and rescore every held-out case set.

    python -X utf8 training/run_all.py

Costs nothing: no API keys, no paid services. To improve the model, add
labeled lines to training/sentences/*.jsonl and rerun. Remember that once you
change anything after looking at a case set's results, that set is no longer
a fair test; write a new blind set for the next honest number.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HELD_OUT = ("test", "blind", "blind2", "blind3", "blind4")


def run(*args):
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=ROOT, check=True)


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    run("training/train_sentences.py")
    proposers = ["rules-v1", "rules", "rules+learned"]
    for folder in HELD_OUT:
        run("freeze.py", f"cases/{folder}", "--check")
    for proposer in proposers:
        run("evaluate.py", "--proposer", proposer, "--cases", "cases/blind4",
            "--out", "results/blind4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
