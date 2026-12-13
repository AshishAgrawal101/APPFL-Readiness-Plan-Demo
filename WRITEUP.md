# AIDRIN readiness checks across APPFL hospitals

*Ashish Agrawal, December 2026. Follows my October plan ([PLAN.md](PLAN.md)).*

## The goal

In September you suggested bringing AIDRIN's agent skills into APPFL, so new data could be checked mostly automatically. The problem is that in a federation nobody can see the data, and AIDRIN's agent normally reads a file.

## What I built

AIDRIN can already run its checks on a remote machine. I added APPFL as another option: with `profile="appfl:<federation>"`, each check runs at every hospital through APPFL's CADRE module hook.

Before anything leaves a hospital, it removes anything tied to one patient: names, ID numbers, exact ages, min/max values and images. Checks that look at single records, like the HIPAA scan, are refused.

- `aidrin_appfl_mcp.py`: AIDRIN's own tool server, plus the APPFL option.
- `skills/aidrin-appfl/SKILL.md`: a short add-on to AIDRIN's skill.
- `assess.py`: runs the full assessment with Claude.

## Does it work?

I split the public UCI thyroid data (383 patients) across three hospitals and planted two problems. The Claude API then ran the full assessment, with scripted answers to its questions. It followed AIDRIN's steps, ran 8 checks at every hospital and wrote a [report](examples/thyroid_assessment/claude_api_report.md). It found:
- both planted problems: blank smoking history at one hospital, and ages in months at another;
- two real ones: `Response`, recorded after treatment, nearly equals the outcome (r = 0.80 to 0.95), and there are only 12 to 39 men per hospital.

I checked its numbers against the data, and they were right.

AIDRIN's literature pipeline and automatic fixes don't work across hospitals, the same as in AIDRIN's own remote mode.

## Earlier version: a rule-based planner

Before this, I built `propose.py`, which picks checks using rules instead of AI. It works out three things from each hospital's summary: is data missing, is the outcome rare, and does a site measure something differently. On 200 test datasets:

| | Description only | With hospital summaries |
|---|---|---|
| All three right | 165 | 179 |
| Had to ask a person | 28 | 4 |

It caught all 18 unit mix-ups but only 8 of 24 small device differences.

## Bugs in APPFL 1.12

All four are still on `main` (`b512102`).

1. **Missing values break things.** Two plots crash and the whole report is lost. `variance`, `skewness` and `kurtosis` return `nan`, and `outlier_proportion` skips columns with missing values.
2. **Misspelled metric names are silently ignored.** Six example configs use `sparsity` or `outlier_propotion`, which don't exist.
3. **`time_to_event_imbalance` crashes** on APPFL's own datasets.
4. **`outlier_detection_plot` fails with more than 14 features.**

## Limits

- Tested once with the Claude API, using scripted answers, and only on one computer.
- Exact counts for small groups are still sent, the same as APPFL's own checks do. These could point to a person, so the release rules need review before real patient data.
- The 200 test datasets were written by AI, not taken from real studies.

## Next steps

1. Small fixes for the four APPFL bugs.
2. Review the release rules with the AIDRIN team, then try it across real machines.
