# Dataset AI-Readiness Report: `appfl:thyroid` (federated)

> **Data stayed at the hospitals.** Each hospital ran AIDRIN on its own data inside its APPFL client, and only the released aggregate results left. Min/max values were withheld under the release rules. No metric was refused and no metric result contained `[withheld]` values.

## 1. Dataset overview
- **Source / format:** APPFL federation `appfl:thyroid`. It holds thyroid cancer recurrence data (UCI, CC BY 4.0) split across three hospitals.
- **Records:** hospital_a = 180, hospital_b = 120, hospital_c = 83 (383 in total).
- **Columns:** the same 17 at every hospital.
  - Numeric: `Age`
  - Categorical: `Gender`, `Smoking`, `Hx Smoking`, `Hx Radiothreapy` (spelled this way in the source), `Thyroid Function`, `Physical Examination`, `Adenopathy`, `Pathology`, `Focality`, `Risk`, `T`, `N`, `M`, `Stage`, `Response`, `Recurred`

## 2. Intended use
"The data will be used to train a federated model that predicts Recurred, and to check fairness across Gender."

## 3. Confirmed column roles
> The fairness results below depend on these roles.
- **Target:** `Recurred` (Yes/No)
- **Sensitive attribute:** `Gender` (F/M)
- **Quasi-identifiers:** none (you confirmed this; no privacy metrics were in scope)
- **ID column:** none exists

## 4. Cross-site findings

| Finding | hospital_a | hospital_b | hospital_c | Meaning |
|---|---|---|---|---|
| `Age` median / mean / std | 36 / 40.5 / 15.3 | 39 / 41.9 / 15.0 | **432 / 482.3 / 181.4** | **hospital_c very likely records age in months.** Dividing by 12 gives 36 / 40.2 / 15.1, which matches the other two. Its age skewness (0.69) is in line with the others, and skewness doesn't change with units, so this looks like a unit difference, not a different patient population. |
| Missing values | none | `Smoking` 34 (28%), `Hx Smoking` 9 (7.5%) | none | Missing values occur only at hospital_b. |
| Recurrence rate (Yes) | 31.1% (56) | 22.5% (27) | 30.1% (25) | The outcome rate differs between hospitals (the data isn't identically distributed across sites). |
| Male share | 21.7% (39) | 16.7% (20) | 14.5% (12) | Only 71 men in total across the federation. |
| Category levels missing at a hospital | `Stage` III | — | `Stage` IVA, `T` T4b, `Adenopathy` Posterior, `Physical Examination` Normal | These are rare levels that don't appear at some hospitals, not inconsistent coding. All hospitals still need one shared list of categories for encoding. |

## 5. Findings by dimension (one column per hospital)

### Data quality
| Metric | hospital_a | hospital_b | hospital_c | Meaning (direction) |
|---|---|---|---|---|
| Overall completeness | 1.000 | 0.979 | 1.000 | Higher is better. The only gaps are `Smoking` (0.717) and `Hx Smoking` (0.925) at hospital_b. |
| Duplicity | 0.022 (~4 rows) | 0.008 (~1 row) | 0.000 | Lower is better. With no ID column and mostly categorical data, these may be different patients who happen to have identical records rather than true duplicates. |
| Outliers (`Age`) | 0.000 | 0.008 (~1 patient) | 0.000 | Lower is better. Each hospital is checked against its own range, so the units problem at hospital_c doesn't show up as outliers. |
| Constant features | 0 / 17 | 0 / 17 | 0 / 17 | Every column carries some information at every hospital. |

**Across hospitals:** quality is high everywhere. hospital_b's smoking fields are the only gap.

### Data structure
| Metric (`Age`) | hospital_a | hospital_b | hospital_c | Meaning |
|---|---|---|---|---|
| Skewness | 0.83 | 0.60 | 0.69 | Mild right skew (a longer tail of older patients). |
| Excess kurtosis | −0.07 | −0.44 | −0.32 | Close to a normal bell curve, slightly lighter tails. |

**Across hospitals:** the age distribution has the same shape at every hospital. Only the scale differs, which supports the months explanation.

max-pairwise-correlation wasn't planned because `Age` is the only numeric column.

### Impact on AI
**Feature relevance:** Pearson correlation of each feature with `Recurred` (positive means linked to recurrence; further from 0 means stronger). Strongest features:

| Feature | hospital_a | hospital_b | hospital_c |
|---|---|---|---|
| Response = Structural Incomplete | **0.84** | **0.95** | **0.80** |
| Risk = Low | −0.69 | −0.68 | −0.77 |
| Response = Excellent | −0.67 | −0.67 | −0.66 |
| N = N0 | −0.62 | −0.55 | −0.70 |
| Adenopathy = No | −0.61 | −0.53 | −0.77 |
| N = N1b | 0.58 | 0.60 | 0.67 |
| Stage = I | −0.37 | −0.64 | −0.60 |
| Gender = M | 0.35 | 0.24 | 0.40 |
| Age | 0.19 | 0.40 | 0.25 |
| Hx Radiothreapy = Yes | 0.25 | 0.17 | **−0.07** |

- The same features matter at every hospital: treatment response, risk category, lymph-node status and stage.
- `Hx Radiothreapy` points the opposite way at hospital_c. Only 1 patient there has Yes, so that value isn't reliable.
- At hospital_b, the "missing" indicators for `Smoking` and `Hx Smoking` are only weakly linked to the outcome (−0.03 and −0.08). The missing values don't appear to depend on whether the patient recurred.

**Correlations:** Theil's U, from 0 to 1, where higher means one column largely predicts the other. Only pairs of categorical columns were returned. `Age` wasn't included because there's no second numeric column to pair it with.

| Pair | hospital_a | hospital_b | hospital_c | Meaning |
|---|---|---|---|---|
| Recurred given Response | **0.77** | **0.94** | 0.63 | `Response` almost determines the outcome at hospital_b |
| Adenopathy and N | 0.62 | 0.49 | 0.62 | Both describe lymph-node involvement; partly redundant |
| M and Stage | 0.67 | 0.57 | 0.77 | Metastasis status largely sets the stage; redundant |
| Pathology and T | 0.47 | 0.50 | 0.56 | Micropapillary tumours line up with small T categories |
| Recurred given Risk | 0.46 | 0.50 | 0.59 | Strong link to the outcome |

### Fairness & bias
| Metric | hospital_a | hospital_b | hospital_c | Meaning |
|---|---|---|---|---|
| Class imbalance (`Recurred`) | 0.38 | **0.55** | 0.40 | 0 means balanced, higher means more skewed. All hospitals have more "No" than "Yes"; hospital_b is the most skewed. |
| Representation, F:M ratio | 3.6 | 5.0 | **5.9** | 1.0 would be equal numbers. Women outnumber men everywhere, most of all at hospital_c. |
| Recurrence rate, men | 61.5% | 45.0% | 75.0% | |
| Recurrence rate, women | 22.7% | 18.0% | 22.5% | |
| Gap between groups (TSD) | 0.19 | 0.135 | **0.26** | 0 means equal rates. Men recur 2.5–3.3× as often as women at every hospital. |

- **Across hospitals:** the gender gap in recurrence appears at all three hospitals and is widest at hospital_c. That hospital also has the fewest men (12), so its rate for men is the least reliable.
- **What this measures:** these are recorded outcomes, not model predictions. A gap in the labels may reflect a real clinical difference rather than bias in how the data was collected. Whether it matters for your fairness goal is your call.

### Data governance / Privacy
Not in scope: you confirmed there are no quasi-identifiers and no ID column. The hospital-level-only metrics (hipaa-compliance, attribute-risk, differential-privacy and others) can't run across a federation.

## 6. Domain-grounded findings
Not applicable: you didn't provide domain literature.

## 7. Risks & flags
1. **`Age` is very likely in months at hospital_c** (ratio exactly 12.0). If this isn't fixed, a federated model will treat hospital_c's patients as roughly 12 times older, and `Age` will mislead the shared model.
2. **Possible label leakage from `Response`.** It's the strongest feature everywhere (r = 0.80–0.95, and U = 0.94 at hospital_b). `Response` is measured after treatment, and "Structural Incomplete" is close to the definition of persistent or recurring disease. Decide whether `Response` would actually be known at the moment you want to predict.
3. **Few men in the data:** 71 in total, and only 12 at hospital_c. Fairness estimates for men, especially per hospital, will be noisy.
4. **The outcome rate differs between hospitals** (22.5–31.1%), and hospital_b has the most imbalanced classes. Federated training may need to correct for this.
5. **Missing smoking data at hospital_b** (`Smoking` 28%, `Hx Smoking` 7.5%).
6. **Rare category levels are missing at some hospitals** (for example `Stage` III, `T` T4b). Without one shared list of categories, the hospitals' encoded features won't line up.
7. **Redundant feature pairs:** M/Stage, Adenopathy/N and Pathology/T.

## 8. Suggested next steps
These are suggestions; whether the data is ready is your decision. Remedies can't be run across a federation, so these are fixes each hospital would make to its own data:
- **hospital_c:** confirm the `Age` unit with the hospital. If it's months, divide by 12 before training, then re-run `summarize_dataset` to check that the medians line up.
- **hospital_b:** decide how to handle missing `Smoking` / `Hx Smoking`: an explicit "Unknown" category, imputation, or leaving the features out. Check whether the missing values come from a particular period or form.
- **All hospitals:** agree on one shared list of categories for every categorical column, including levels a hospital doesn't have.
- **All hospitals:** check whether the few duplicate rows (hospital_a about 4, hospital_b about 1) are separate patients.
- **Modelling:** decide whether to keep `Response`. Consider dropping one feature from each redundant pair. Use class weighting or stratified evaluation for `Recurred`.
- **Fairness:** report model performance separately for men and women. Pool the results across hospitals rather than reading each hospital alone, because there are so few men per hospital.

## 9. Appendix
- **Raw outputs:** the JSON from each call above is in this session. No files were written because I have no file-writing tool here, so the report and JSON haven't been saved to disk.
- **Tracking:** MLflow is off, so nothing was recorded.
- **Calls executed** (all with `profile="appfl:thyroid"`):
  1. `list_metrics()`, `list_remote_profiles()`, `list_appfl_federations()`
  2. `summarize_dataset`
  3. `run_data_quality_check` (completeness, duplicity, outliers)
  4. `run_aidrin_metric` with constant-feature-count, skewness, kurtosis
  5. `run_aidrin_metric` with class-imbalance (`target_column=Recurred`)
  6. `run_aidrin_metric` with feature-relevance (15 categorical columns, numerical `Age`, target `Recurred`)
  7. `run_aidrin_metric` with correlations (all 17 columns)
  8. `run_aidrin_metric` with statistical-rates (`y_true_column=Recurred`, `sensitive_attribute_column=Gender`)
  9. `run_aidrin_metric` with representation-rate (`columns=Gender`)
- **Remedied dataset:** none.

---

There are no further steps: custom metrics and remedies can't run across a federation, so the fixes in section 8 are for each hospital to apply itself. Would you like me to run any more built-in metrics across the hospitals, such as k-anonymity on `Age` + `Gender` or row-level-completeness?