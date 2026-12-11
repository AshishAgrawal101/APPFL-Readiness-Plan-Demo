# Dataset AI-Readiness Report: thyroid (APPFL federation, 3 hospitals)

Made by following AIDRIN's agent skill plus the federation add-on. Every command ran at each hospital, inside its APPFL client. Only the results below left the hospitals: no rows, no min/max values, no images. The agent was Claude Code (an AI) calling the tools with `assess.py --call`; Ashish answered its questions (section 8). The same Claude session built the demo federation, so it knew what was planted. That's why section 6 points out that the hospital summary flagged both planted problems on its own, before any agent judgment.

## 1. Dataset overview
- Federation: `appfl:thyroid`, the public UCI "Differentiated Thyroid Cancer Recurrence" data (383 patients, CC BY 4.0) split across three hospitals.
- Rows: hospital_a 180, hospital_b 120, hospital_c 83. Columns: 17 at every hospital.
- Schema (AIDRIN's parser): `Age` numeric; `Gender`, `Smoking`, `Hx Smoking`, `Hx Radiothreapy`, `Thyroid Function`, `Physical Examination`, `Adenopathy`, `Pathology`, `Focality`, `Risk`, `T`, `N`, `M`, `Stage`, `Response`, `Recurred` categorical.
- Category sets differ a little between hospitals: `Stage` has 5 values at hospital_b and 4 elsewhere, `T` has 6 at hospital_c and 7 elsewhere, `Physical Examination` and `Adenopathy` have one fewer value at hospital_c. That's expected with small sites, but a federated model needs one shared encoding.

## 2. Intended use
The user wasn't sure ("idk"). The plan assumed, and the user approved: train a model to predict `Recurred`, and check fairness across `Gender`.

## 3. Confirmed column roles
> Privacy and fairness results below are conditional on these role assignments.
- Target column: `Recurred`
- Sensitive attribute(s): `Gender`
- Quasi-identifiers: none (nothing is being published)
- ID column: none
- The user wasn't sure whether these roles are right ("idk") but approved the plan. Treat the fairness section as conditional on `Gender` being the attribute that matters.

## 4. Findings by dimension

### Data quality

| metric | hospital_a | hospital_b | hospital_c |
|---|---|---|---|
| overall completeness | 1.000 | **0.979** | 1.000 |
| `Smoking` completeness | 1.000 | **0.717** | 1.000 |
| `Hx Smoking` completeness | 1.000 | **0.925** | 1.000 |
| duplicity (share of repeated rows) | 0.022 | 0.008 | 0.000 |
| outliers (`Age`) | 0.000 | 0.008 | 0.000 |

Completeness is 1 at hospitals A and C. At hospital B, 28% of `Smoking` and 7.5% of `Hx Smoking` are blank (34 and 9 records). A few rows repeat at A and B, which can be real (patients with identical records in a mostly categorical table) or a double export. Outliers are low everywhere. Note that a value that's wrong at every row of one hospital (see `Age` below) doesn't look like an outlier within that hospital.

### Data structure

| metric | hospital_a | hospital_b | hospital_c |
|---|---|---|---|
| `Age` median (from the summary) | 36 | 39 | **432** |
| `Age` skewness | 0.83 | 0.60 | 0.69 |
| `Age` excess kurtosis | -0.07 | -0.44 | -0.32 |

The shape of `Age` is similar at all three hospitals (mildly right-skewed), but hospital_c's values are about 12 times larger. That strongly suggests ages recorded in months at hospital_c. See section 6.

### Impact on AI

Feature relevance (Pearson correlation of each one-hot feature with `Recurred`), for selected features (the full list is in `raw/feature_relevance.json`):

| feature | hospital_a | hospital_b | hospital_c |
|---|---|---|---|
| `Response_Structural Incomplete` | **0.84** | **0.95** | **0.80** |
| `Risk_Low` | -0.69 | -0.68 | -0.77 |
| `Response_Excellent` | -0.67 | -0.67 | -0.66 |
| `N_N0` | -0.62 | -0.55 | -0.70 |
| `Gender_M` | 0.35 | 0.24 | 0.40 |
| `Age` | 0.19 | 0.40 | 0.25 |

Associations between the categorical features (Theil's U, which is one-directional) are moderate: the largest are `Stage` vs `Risk` (0.40 to 0.54) and `Risk` vs `Response` (0.33 to 0.46). None is high enough to call two features redundant. `Age` was requested but AIDRIN returned no pairs for it.

Class imbalance of `Recurred` (Imbalance Degree, 0 = balanced): hospital_a 0.38, hospital_b 0.55, hospital_c 0.40. Recurrence is about 31%, 23% and 30% of records. The outcome isn't rare at any site, but hospital_b is more imbalanced than the others.

### Fairness & bias

| metric | hospital_a | hospital_b | hospital_c |
|---|---|---|---|
| women : men (representation ratio F to M) | 3.6 | 5.0 | **5.9** |
| men in the data (from the summary) | 39 | 20 | **12** |
| recurrence rate, women | 0.23 | 0.18 | 0.23 |
| recurrence rate, men | 0.62 | 0.45 | 0.75 |
| statistical-rate difference (TSD) | 0.19 | 0.14 | 0.26 |

Men are a small minority at every hospital, 12 to 39 patients per site. Men's recurrence rate is two to three times women's (about 3.3 times at hospital_c). With 12 men, hospital_c's 0.75 rests on 9 patients, so it can move a lot with a few records. Per-sex results from any single hospital will be noisy; pooling across hospitals is the main reason to federate.

### Data governance
Not run: `hipaa_compliance`. Its findings quote the identifiers it finds, so it should run inside each hospital before the data joins a federation.

### Privacy
Not run: no publishing intent, so no quasi-identifiers were confirmed (AIDRIN's skill requires them). `single_attribute_risk` and `multiple_attribute_risk` are never run across hospitals, because they score records one by one.

## 5. Domain-grounded findings
Not applicable: the user had no domain literature. AIDRIN's agentic pipeline can't run across hospitals in any case, because it runs model-written code on the data and sends a data profile to an outside LLM.

## 6. Risks & flags
The hospital summary's cross-site check (`raw/summarize_dataset.json`, `cross_site`) flagged items 1 and 3 automatically.

1. **`Age` at hospital_c looks like it's in months** (median 432 against 36 and 39, ratio about 12). Pooling it as is would make `Age` mean different things at different sites.
2. **`Response` is almost the outcome** (r = 0.80 to 0.95 for "Structural Incomplete"). It describes the response to treatment, recorded after the fact. If the model is meant to predict recurrence at diagnosis, including `Response` would leak the answer.
3. **`Smoking` is 28% blank at hospital_b** and nowhere else, so missingness is tied to one site.
4. **Few men at every site** (12 to 39). Per-sex measures at any one hospital are unstable.
5. Category sets differ slightly between hospitals (`Stage`, `T`, `Physical Examination`, `Adenopathy`).

## 7. Suggested next steps
These are suggestions; the readiness decision is yours.
- Ask hospital_c how `Age` is recorded. If it's months, hospital_c divides by 12 on its own data before training.
- Decide whether `Response` belongs in the model, based on when the prediction would be made.
- Ask hospital_b why `Smoking` is often blank (not collected, or not exported), and choose imputation or a "not recorded" category with everyone.
- Agree on one category list for each categorical column across the three hospitals.
- For fairness by sex, report per-sex results on the pooled federation rather than per hospital, and look at calibration by sex, since the groups are small.
- If any hospital will share data beyond the federation, run `hipaa_compliance` and the privacy metrics inside that hospital first.

## 8. Appendix

**Raw metric outputs** (as released by each hospital): `raw/summarize_dataset.json`, `raw/baseline.json`, `raw/class_imbalance.json`, `raw/feature_relevance.json`, `raw/correlations.json`, `raw/statistical_rates.json`, `raw/representation_rate.json`, `raw/skewness.json`, `raw/kurtosis.json`.

**Questions asked, as the skill requires, and the user's answers:**
- Domain literature? "No, standard checks."
- How will the data be used? "idk", so training plus fairness by `Gender` was proposed in the plan.
- Are these column roles right? "idk".
- Run this plan? "Yes, run this plan" (a dedicated yes/no covering the full metric list).

**Calls made** through the MCP server (every run command with `profile="appfl:thyroid"`):
1. `list_metrics()`, `list_appfl_federations()`
2. `summarize_dataset()`
3. `run_data_quality_check()`
4. `run_aidrin_metric(metric="class-imbalance", target_column="Recurred")`
5. `run_aidrin_metric(metric="feature-relevance", target_column="Recurred", cat_columns=<15 categorical features>, num_columns="Age")`
6. `run_aidrin_metric(metric="correlations", columns="Age,Gender,Stage,Risk,Response")`
7. `run_aidrin_metric(metric="statistical-rates", y_true_column="Recurred", sensitive_attribute_column="Gender")`
8. `run_aidrin_metric(metric="representation-rate", columns="Gender")`
9. `run_aidrin_metric(metric="skewness")`, `run_aidrin_metric(metric="kurtosis")`

**Remedied dataset:** none. Remedies aren't run across hospitals; each hospital applies its own fixes.

**What the demo planted** (`federations/thyroid/PLANTED.md`, not read during the assessment): hospital_b's blank `Smoking`/`Hx Smoking`, and hospital_c's `Age` in months. Both were found. The `Response` leak and the small numbers of men come from the real data.
