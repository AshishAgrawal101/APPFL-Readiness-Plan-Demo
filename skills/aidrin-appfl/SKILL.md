---
name: aidrin-appfl
description: Use with the aidrin skill when the dataset is split across hospitals or sites that can't share their data, or when the user names an APPFL federation ("appfl:<name>"). Runs AIDRIN's assessment at every site through APPFL and reports per site and across sites.
---

# AIDRIN across an APPFL federation

Follow the **aidrin** skill step by step. Its workflow, its hard gate before running anything, its report template and its trust rules all still apply. This file only covers what changes when the data stays at the hospitals.

Every AIDRIN tool that takes `profile=` also accepts `profile="appfl:<name>"`. The command then runs at every hospital inside its APPFL client, on that hospital's data, and only released results come back. `file_path` is ignored; pass the federation name.

## What changes

1. **Preflight.** Also call `list_appfl_federations()`. It lists the federations, their hospitals, and the metrics that never run across hospitals, with reasons. Don't plan those; say why.
2. **Domain grounding.** Ask as usual, but the agentic pipeline can't run on a federation: it runs model-written code on the data and sends a data profile to an outside LLM. If the user has domain questions, list them in the report for each hospital to check itself.
3. **Intent.** Unchanged.
4. **Inspect.** `summarize_dataset(profile="appfl:<name>")` returns one summary per hospital, plus `cross_site`:
   - `records` per hospital;
   - `missing_anywhere`: which columns are missing values, and where;
   - `possible_measurement_differences`: numeric columns that look very different between two hospitals, as a unit mix-up or a different device would.

   Min/max values are withheld, and so are the top values of columns with many distinct values. Check that every hospital has the same columns.
5. **Plan.** Use AIDRIN's tables. If `possible_measurement_differences` isn't empty, add skewness and kurtosis and ask the user about units at those sites. Privacy metrics describe each hospital's table, not the pooled data.
6. **Confirm.** As usual. Also say every metric runs at every hospital and only aggregates come back.
7. **Validate column names** against every hospital, not just one.
8. **Run** with `profile="appfl:<name>"`. Results look like `{"federated": true, "sites": {hospital: result}}`. `run_batch` nests one level more: `{"sites": {metric: {hospital: result}}}`.
   - `ErrorType: "Refused"` means the hospital's release rules blocked the metric. Report it as "Not run: <reason>".
   - `[withheld]` marks values too close to individual records. Mention them; never guess what they were.
9. **Report.** AIDRIN's template, with each metric shown per hospital (one column each) and a line comparing hospitals. Put the cross-site findings in their own section. Say near the top that only released results left the hospitals. Still no ready/not-ready verdict.
10. **Custom metrics and remedies** aren't run across hospitals, the same as for any remote dataset in AIDRIN. Describe the fixes each hospital should make to its own data.
