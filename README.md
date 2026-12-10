# Choosing AIDRIN and APPFL readiness checks for a federated study

In a federated study each hospital keeps its patient data, so nobody in the middle can open the data and decide which data-readiness checks every hospital should run. AIDRIN normally chooses checks by looking at a data file. This tool makes the choice without the data, and runs AIDRIN inside APPFL.

## What it does

1. **Each hospital sends a short summary**: record and outcome counts, how much of each column is missing, and the typical range of each numeric column. These are the same kinds of numbers APPFL's own checks share. Nothing about any single patient is sent.
2. **The tool works out three facts from those summaries**: are values missing, is the outcome rare (5% or less), and does a hospital measure differently (for example, mg/dL at one and µmol/L at another). It also reads the dataset description for anything the numbers cannot show.
3. **It writes a plan**: which APPFL checks and AIDRIN metrics to run, with a reason for each. A checker removes anything unknown or unsafe.
4. **A person approves the plan.** Nothing runs before that.
5. **Each hospital runs the plan** in APPFL, with AIDRIN running inside each APPFL client (through APPFL's CADRE module hook). Only summary numbers come back, in one report.

If hospitals will not send a summary first, the tool can plan from the description alone, at lower accuracy.

## Try it

Needs Python 3.10+, `pip install appfl aidrin`. The hospitals are synthetic, built from the description.

```bash
# 1. Summarize the hospitals and propose a plan (saved to output/)
python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --profile

# 2. Review the plan, then run exactly that plan; the report goes to output/01_thyroid_recurrence/
python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --run output/01_thyroid_recurrence_plan.json --approve

# Every tabular example, start to finish
python -X utf8 run_cases.py
```

## How well it works

Tested on 200 example datasets written by separate AI agents that never saw the tool (`cases/blind4`), scored once:

| | Safe plans | All three facts right | Asks a question |
|---|---|---|---|
| From the description only | 200 (100%) | 165 (82.5%) | 28 cases |
| **With hospital summaries** | **200 (100%)** | **179 (89.5%)** | **4 cases** |

- **Safe plan** means every check the dataset needs is included and nothing sends patient records or crashes on missing values. That holds by design: when the tool is unsure, it adds the check anyway.
- **Of the 21 misses with hospital summaries:**
  - 6 are outcome rates right at the 5% line;
  - 8 are image datasets, where the numbers say little;
  - 6 are small equipment differences that don't show in summaries;
  - 1 is a false alarm.
- **Unit mix-ups** were caught 18 of 18 times.
- **AIDRIN inside APPFL** caught the planted problem at every hospital in the 12 end-to-end examples. That includes repeated rows, which APPFL has no check for.

The hospitals in these tests are simulated, so a run on real federated data is the next real test. [WRITEUP.md](WRITEUP.md) has the full method and results, plus four problems found in APPFL 1.12 along the way.

## What's in the folder

| | |
|---|---|
| `propose.py` | Command line: summarize, propose, approve, run. |
| `autoplan/profile_module.py`, `profile_round.py` | Round 1: the hospital summary, and the facts read from it. |
| `autoplan/signals.py`, `learned.py`, `signal_model.json` | Reading facts from the description text: rules plus a small free model. |
| `autoplan/policy.py`, `proposers.py`, `checker.py`, `catalog.py` | Turning facts into a plan, and removing unsafe or unknown checks. |
| `autoplan/aidrin_bridge.py`, `aidrin_module.py` | AIDRIN: its recommended metrics, and the module that runs them inside each APPFL client. |
| `autoplan/runner.py` | Runs the plan with APPFL on four synthetic hospitals. |
| `cases/` | 324 example dataset descriptions with answer keys (`blind4` is the fair test set). |
| `evaluate.py`, `evaluate_profile.py`, `results/` | How the scores above were measured, and their output. |
| `training/` | The example sentences the free model learned from, and the script to retrain it. |

Tests: `python -X utf8 -m unittest` (120 tests, no API key needed).

## Other options

- **Stating facts directly.** Put them in the description, and they always win:
  ```json
  "facts": {"missing_values": true, "outcome_rate_percent": 3.5}
  ```
- **Questions.** When the tool is unsure, it asks, and the plan can't run until you answer, for example with `--answer missing_values=yes`.
- **Claude instead of the free reader.** `--proposer claude` uses Claude, and `--ask-ai` lets Claude answer the questions. Both need an API key (`ant auth login` or `ANTHROPIC_API_KEY`). Neither has been tested against the real API yet.
- **The October demo.** `demo.py`, `plan.py` and [PLAN.md](PLAN.md) are the first version and the plan it came from.
