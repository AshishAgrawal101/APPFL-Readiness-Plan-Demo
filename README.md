# Choosing AIDRIN and APPFL readiness checks for a federated study

In a federated study, every hospital keeps its own patient data. That's the point, but it also means nobody in the middle can open the data and decide which data-readiness checks each hospital should run. AIDRIN normally picks checks by looking at the data file itself, which a federated server never gets to see.

This project tries to close that gap. It picks the checks without seeing any patient data, has a person approve them, and then runs them at each hospital through APPFL, with AIDRIN running inside each APPFL client.

## How it works

First, each hospital sends back a short summary of its data: how many records it has, how often the outcome happens, how much of each column is empty, and the rough range of each numeric column. These are the same kinds of summary numbers APPFL's own readiness checks share. No patient records are sent, though at a very small hospital a quartile can end up equal to one patient's actual value.

From those summaries the tool works out three things:
- whether some values are missing;
- whether the outcome is rare (5% or less);
- whether one hospital seems to measure something differently, like reporting creatinine in mg/dL while another uses µmol/L.

It also reads the dataset's description for anything the numbers can't show.

Then it writes a plan: which APPFL checks and which AIDRIN metrics each hospital should run, with a short reason for each one. A checker removes anything APPFL doesn't support or that would send patient-level data. Nothing runs until a person approves the plan. After that, each hospital runs it locally and only summary numbers come back, in one combined report.

If hospitals don't want to send even a summary first, the tool can plan from the written description alone. It's less accurate that way, but nothing leaves any hospital.

## Trying it

You'll need Python 3.11 or newer and `pip install appfl aidrin`. The hospitals here are synthetic, generated from each dataset description.

```bash
# Summarize the hospitals and propose a plan (saved in output/)
python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --profile

# Look over the plan, then run exactly that plan. The report goes in output/01_thyroid_recurrence/
python -X utf8 propose.py cases/train/01_thyroid_recurrence.json --run output/01_thyroid_recurrence_plan.json --approve

# Run all 12 tabular examples in cases/train from start to finish
python -X utf8 run_cases.py
```

## How well it does

I tested it on 200 example datasets that were written separately from the tool (`cases/blind4`) and scored it once, without tuning anything afterwards:

| | Safe plans | All three facts right | Times it had to ask |
|---|---|---|---|
| Description only | 200 of 200 | 165 (82.5%) | 28 |
| With hospital summaries | 200 of 200 | 179 (89.5%) | 4 |

A "safe" plan includes every check the dataset needs and nothing that sends patient records. That part holds by design rather than by luck: when the tool isn't sure about a fact, it adds the related check anyway.

Of the 21 cases it still got wrong with the summaries:
- 6 had an outcome rate right around the 5% cutoff;
- 8 were image datasets, where the summary doesn't say much;
- 2 were small equipment differences that don't show up in summary numbers;
- 5 were false alarms about hospitals measuring differently (4 came from the description's wording, 1 from the numbers).

It caught every unit mix-up in the tabular datasets (18 of 18). In the end-to-end examples, AIDRIN flagged the missing values at every hospital that had them, and the repeated rows planted at one hospital in 11 of the 12 runs. APPFL has no duplicate check at all. In the 12th run every column is yes/no, so the duplicate check doesn't apply.

Some caveats: the 200 test datasets are made-up descriptions written by AI agents, and the hospitals are simulated from each one's answer key. That makes the missing-value and rare-outcome facts close to right almost automatically. The real test would be a run on actual federated data. [WRITEUP.md](WRITEUP.md) goes through the details, along with four problems I ran into in APPFL 1.12.

## What's in here

| | |
|---|---|
| `propose.py` | The command line: summarize, propose, approve, run. |
| `autoplan/profile_module.py`, `profile_round.py` | The hospital summary, and reading the three facts from it. |
| `autoplan/signals.py`, `learned.py`, `signal_model.json` | Reading facts from the description text, using rules plus a small free model. |
| `autoplan/policy.py`, `proposers.py`, `checker.py`, `catalog.py` | Turning the facts into a plan and filtering out anything unsafe. |
| `autoplan/aidrin_bridge.py`, `aidrin_module.py` | The AIDRIN side: which metrics it recommends, and the module that runs them inside APPFL. |
| `autoplan/runner.py` | Runs a plan with APPFL on four synthetic hospitals. |
| `cases/` | 324 example dataset descriptions with answer keys. `blind4` is the fair test set. |
| `evaluate.py`, `evaluate_profile.py`, `results/` | How the scores above were measured, and the results. |
| `training/` | The example sentences the text model learned from, and the script to retrain it. |

To run the tests: `python -X utf8 -m unittest` (120 tests, no API key needed).

## A few other options

- If you already know the facts about your data, you can just write them in the description, and they'll always be used:
  ```json
  "facts": {"missing_values": true, "outcome_rate_percent": 3.5}
  ```
- When the tool isn't sure about something, it asks instead of guessing, and the plan won't run until you answer (for example, `--answer missing_values=yes`).
- `--proposer claude` uses Claude to read the description, and `--ask-ai` lets Claude answer the tool's questions. Both need `pip install anthropic` and an API key (`ant auth login` or `ANTHROPIC_API_KEY`), and I haven't been able to test either against the real API yet.
- `demo.py`, `plan.py` and [PLAN.md](PLAN.md) are the first version from October and the plan it started from.
