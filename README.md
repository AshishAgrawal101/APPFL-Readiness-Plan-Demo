# AIDRIN's agent skill across APPFL hospitals

AIDRIN has an agent skill: an AI like Claude asks how you'll use your data, plans readiness checks, waits for your OK, runs them and writes a report. Normally it reads one file. This project lets it check data spread across APPFL hospitals, without the data leaving them.

## How it works

Pass `profile="appfl:<federation>"` to any AIDRIN tool. The command then runs at every hospital, inside its APPFL client, on that hospital's own data. Before sending anything back, the hospital strips out anything tied to one patient (names, IDs, exact ages, min/max values, images). Checks that look at single records, like the HIPAA scan, are refused.

AIDRIN's skill is used as is. A short add-on ([`skills/aidrin-appfl/SKILL.md`](skills/aidrin-appfl/SKILL.md)) tells it to report each hospital separately.

## Try it

Needs Python 3.11+ and `pip install appfl "aidrin[mcp]" anthropic`. The demo is the public UCI thyroid dataset split across three hospitals ([`federations/thyroid/`](federations/thyroid/)).

```bash
# Claude runs the whole assessment (needs ANTHROPIC_API_KEY). Add --auto to skip the questions.
python -X utf8 assess.py appfl:thyroid --report output/thyroid_report.md

# Or call one tool yourself, no API key needed
python -X utf8 assess.py --call summarize_dataset '{"file_path": "thyroid", "profile": "appfl:thyroid"}'
```

## Results

The real Claude API ran the full assessment on its own ([`claude_api_report.md`](examples/thyroid_assessment/claude_api_report.md)). It found:
- both problems I planted: blank smoking history at one hospital, and ages in months at another;
- two real ones: the `Response` column nearly gives away the outcome, and each hospital has very few men.

[`report.md`](examples/thyroid_assessment/report.md) is an earlier run where Claude Code was the agent and I answered its questions.

## Also here

`propose.py` is an earlier planner that uses rules instead of AI. [WRITEUP.md](WRITEUP.md) covers both, plus four bugs I found in APPFL.

Tests: `python -X utf8 -m unittest` (138 tests, no API key needed).
