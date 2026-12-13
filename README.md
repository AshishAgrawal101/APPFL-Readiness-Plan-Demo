# AIDRIN across APPFL hospitals

AIDRIN has an agent skill that checks whether a dataset is ready for AI. It asks how you'll use the data, plans the checks, waits for your OK, runs them and writes a report. This project lets it check data spread across APPFL hospitals, without the data ever leaving them.

## How it works

Give any AIDRIN tool `profile="appfl:<federation>"`. Each check then runs at every hospital on its own data, and only summary results come back. Anything tied to one patient (names, IDs, exact ages, min/max values) is removed first.

## Try it

Needs Python 3.11+ and `pip install appfl "aidrin[mcp]" anthropic`.

```bash
# Full assessment by Claude (needs ANTHROPIC_API_KEY; --auto skips the questions)
python -X utf8 assess.py appfl:thyroid --report output/thyroid_report.md

# One check, no API key needed
python -X utf8 assess.py --call summarize_dataset '{"file_path": "thyroid", "profile": "appfl:thyroid"}'
```

## Example

The public UCI thyroid dataset, split across three hospitals with two planted problems ([`federations/thyroid/`](federations/thyroid/)). The assessment ([report](examples/thyroid_assessment/claude_api_report.md)) found both planted problems, plus two real ones: a column that nearly gives away the outcome, and very few men at each hospital.

More detail, an earlier rule-based version and four APPFL bugs are in [WRITEUP.md](WRITEUP.md).

Tests: `python -X utf8 -m unittest`
