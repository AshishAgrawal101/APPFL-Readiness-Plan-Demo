# AIDRIN readiness checks across APPFL hospitals

*Ashish Agrawal, December 2026. Follows my October plan ([PLAN.md](PLAN.md)).*

## The goal

In September you suggested bringing AIDRIN's agent skills into APPFL, so new data could be checked mostly automatically. The catch: in a federation nobody can look at the data, and AIDRIN's agent normally reads a data file.

## What I built

AIDRIN already sends each command to an "executor", either local code or a remote machine (Globus Compute). I added an APPFL executor. With `profile="appfl:<federation>"`, each command runs at every hospital inside its APPFL client, through the CADRE module hook (`autoplan/aidrin_remote_module.py`).

Before anything leaves a hospital, it removes anything tied to one patient: ID-like columns (names, record numbers, exact ages), min/max values, images and long lists. Checks that only make sense record by record, like the HIPAA scan, are refused.

- `aidrin_appfl_mcp.py` is AIDRIN's own MCP server plus the new executor and a tool that lists federations.
- `skills/aidrin-appfl/SKILL.md` is a short add-on to AIDRIN's unchanged skill.
- `assess.py` runs Claude with both.

## Does it work?

I split the public UCI thyroid data (383 patients) across three hospitals and planted two problems. Then the real Claude API (Opus 5.5) ran the whole assessment with scripted answers (`--auto`). It followed AIDRIN's steps, asked its questions, waited for approval, ran 8 checks at every hospital and wrote a report (`examples/thyroid_assessment/claude_api_report.md`). It found:
- both planted problems: blank smoking history at one hospital, and ages in months at another (the hospital summaries flagged these automatically);
- two real ones: `Response`, recorded after treatment, nearly equals the outcome (r = 0.80 to 0.95); and there are only 12 to 39 men per hospital.

I checked its numbers against the hospital files and they were right.

Two AIDRIN features don't work across hospitals, the same as in AIDRIN's own remote mode: the literature pipeline (it runs AI-written code and sends a data profile to an outside AI) and automatic fixes (each hospital has to fix its own data).

## The earlier rule-based version

Before this I built `propose.py`, which plans checks with rules instead of AI. Each hospital sends a short summary, and the planner works out three things: is data missing, is the outcome rare, and does a site measure something differently. A person approves the plan before it runs.

On 200 test datasets written separately by AI agents:

| | Description only | With hospital summaries |
|---|---|---|
| Plans with every needed check | 200 | 200 |
| All three facts right | 165 | 179 |
| Datasets where it had to ask | 28 | 4 |

It caught all 18 unit mix-ups but only 8 of 24 small device differences. I also tried a classifier trained on 3,289 OpenML descriptions, and it made things worse (23 to 15 of 30), so I dropped it.

## Bugs in APPFL 1.12

All four are still on `main` (commit `b512102`), and I reproduced each one.

1. **Missing values break things.** Two plots crash, which loses the whole report, including `completeness`. `variance`, `skewness` and `kurtosis` return `nan`. `outlier_proportion` skips any column with a missing value.
2. **Misspelled metric names are ignored silently.** Six example configs use `sparsity` or `outlier_propotion`, which don't exist.
3. **`time_to_event_imbalance` crashes** on APPFL's own datasets (it calls `.numpy()` on a list).
4. **`outlier_detection_plot` fails with more than 14 features** (fixed 2 × 7 grid).

## Limits

- Claude has run it once, with scripted answers. It hasn't been tried with a person answering live, or on other data.
- Everything ran on one computer, not across machines.
- Exact counts and rates for small groups still get sent, the same as APPFL's own `class_distribution`. A small group (say, one ZIP code with one positive case) could point to a person. The AIDRIN team should review the release rules before any real patient data.
- The rule-based test datasets were written by AI, not taken from real studies.

## Next steps

1. Small pull requests for the four APPFL bugs. I'd be glad to do them.
2. Review the release rules with the AIDRIN team, then try a real multi-machine run.

There are 138 tests, none needing an API key. They include checks that a planted name or extreme value never leaves a hospital.
