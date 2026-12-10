# Planning AIDRIN and APPFL readiness checks from a dataset description: write-up

*Ashish Agrawal, December 2026. Follow-up to the AIDRIN and APPFL plan from October ([PLAN.md](PLAN.md)).*

## The question

APPFL lets a federated server ask every client to compute readiness metrics, but someone still has to choose those metrics for each new dataset, and the server cannot look at the data to decide. AIDRIN's assistant does this choice well, but it does it by inspecting a data file. So I tested a narrower version: **can a proposer choose sensible APPFL readiness checks from a description of the dataset alone (column names, types and roles, with no patient rows), and can that choice be made safe enough to run without a person checking every name?**

## What I built

1. **A catalog of APPFL's 25 readiness checks** (from `ClientAgent.generate_readiness_report`), recording for each one what it needs (class labels, event labels, images) and what leaves the client. Most checks send only aggregates. Two can send a real record's value: `data_range` returns the minimum and maximum, and `outlier_detection_plot` draws each outlier point. Two send records outright: `data_sample_plot` sends pictures of 10 random records, and the `feature_space_distribution` combine metric sends the PCA coordinates of every record.
2. **A description format** with only those fields. Anything else (`rows`, `sample`, example values on a column) is rejected.
3. **Two proposers**: fixed rules, and Claude (Opus 5.5, structured output limited to catalog names, the description wrapped and marked as untrusted data).
4. **A checker** that every proposal goes through. It drops unknown names, record-sending checks (always), checks that can reveal one record's value (unless explicitly allowed), image checks on tabular data, and label checks the task cannot support, and it says why for each.
5. **An approval step**: proposing only saves a plan. Running needs `--run <saved plan> --approve`, re-checks the saved file, and refuses a plan made for a different description.
6. **A runner** that executes the approved plan with APPFL on four synthetic hospitals built from the description.
7. **324 test datasets in six folders** (`cases/`). Each is labeled with three facts a careful reader takes from the description's wording: values will be missing, the outcome is rare (5% or less), and sites measure differently (units, devices, assays). A written policy (`autoplan/policy.py`) turns those facts plus the task into the expected plan. For example, missing values rule out checks that break on missing values, and different measurement methods add `data_distribution_plot`.
   - `train` (14): written by me, used to build the rules.
   - `test` (16): written by me and frozen before tuning.
   - `blind` (24), `blind2` (30), `blind3` (40) and `blind4` (200): written by separate AI agents that were never shown the rules, the training data or the other cases, then frozen with SHA-256 hashes (`freeze.py`).
8. **AIDRIN in the same plan and the same run** (AIDRIN 2026.11.1):
   - *Planning.* AIDRIN's intent recommender (`aidrin.intent.recommend_metrics`, intent "training") gets a column profile built from the description, so it needs no data file. Every metric it recommends is listed in the plan as "runs at clients" or "not run" with a reason. Only eight metrics are on the allow list, each cut down to aggregates. `hipaa_compliance`, for example, is recommended as critical but not run, because its findings can quote the identifier it found. It belongs inside each hospital before joining, not in the federation. Duplicate and outlier metrics are skipped when every feature is coded, because identical rows are normal there.
   - *Approval.* The AIDRIN list is saved, reviewed and re-checked with the APPFL checks. A plan edited to add a metric that is not on the allow list is refused.
   - *Running.* At each client, AIDRIN runs inside APPFL as a CADRE module (`autoplan/aidrin_module.py`), APPFL's own hook for extra client metrics. The site's data is written to a temporary file on the client for AIDRIN to read, then deleted. Only the chosen aggregates and short flags go back, and they appear as extra columns in APPFL's HTML report.

## Results

**End to end.** All twelve tabular training cases were proposed, saved, re-checked and run with APPFL 1.12 and AIDRIN 2026.11.1 on four synthetic hospitals (`python -X utf8 run_cases.py`; Python 3.12, CPU, one process). Each hospital was built to have one problem, and each problem showed up in the results. Here are the rare-sepsis results (`results/runs/10_rare_sepsis.json`):

| site | records | APPFL completeness | outcome counts | APPFL class imbalance | APPFL outlier share | AIDRIN repeated rows | AIDRIN outlier share | AIDRIN flags |
|---|---|---|---|---|---|---|---|---|
| hospital_a | 400 | 1.00 | 274 / 126 | 0.26 | 0.00 | 0.0% | 0.3% | none |
| hospital_b (missing values) | 250 | **0.87** | 191 / 59 | 0.37 | 0.00 | 0.0% | 0.9% | 10.8% of values missing |
| hospital_c (rare outcome, repeated rows) | 120 | 0.99 | 117 / **3** | **0.67** | 0.00 | **4.2%** | 0.6% | 4.2% duplicate rows |
| hospital_d (small, entry errors) | **60** | 1.00 | 43 / 17 | 0.31 | **0.06** | 0.0% | **5.0%** | 5.0% outlying values; resp_rate skewness 4.8 |

The two tools complement each other:
- **Repeated rows.** Only AIDRIN sees hospital C's 5% repeated rows (for example, a double export). APPFL has no duplicate check.
- **Outliers.** APPFL's outlier shares of 0.00 for hospitals B and C cannot be trusted. Both have missing values, and APPFL counts zero outliers in any feature that has one (see the next section). AIDRIN skips missing values instead, so its 0.9% for hospital B is a real measurement.
- **Per-column results.** AIDRIN gives completeness and skewness column by column. APPFL's checks pool every feature into one number.

Across the twelve cases, AIDRIN's flags matched the planted problems at every site, with no failures. The only failing check was APPFL's `time_to_event_imbalance` on the survival case, which is problem 3 below.

**Rules proposer.** The first rules looked only at the task and column types. Every case got the same broad plan, so they never missed a check, but about a third of what they proposed was unneeded, and they could not tell when a check would break. The new rules (`autoplan/signals.py`) read the free text for the three facts. They parse rates written as "2%", "two percent", "one child in forty" or "0.4 per 1,000", handle negations ("the extract is complete", "gaps were imputed"), and ignore "missing" used as a clinical finding ("missing teeth").

How the score changed as I tuned, and why only the last row is a fair estimate:

| set | cases | who wrote it | first rules: exact plans | new rules: exact plans | fair? |
|---|---|---|---|---|---|
| train | 14 | me | – | 14 | no, tuned on it |
| test | 16 | me | 0 | 16 | no: I tuned until it passed |
| blind, first run | 24 | separate agent | 0 | **8** | yes, at the time |
| blind, after fixes | 24 | separate agent | – | 22 | no, tuned on it |
| blind2, one run | 30 | separate agent | 0 | 23 | yes, at the time |
| blind2, after fixes | 30 | separate agent | – | 30 | no, tuned on it |
| **blind3, one run** | **40** | separate agent | **0** | **28** (rules) / **32** (rules + sentence model) | **yes** |

"Exact" means the plan had every required check, nothing extra, and all three facts right. The drop from 16/16 to 8/24 shows how easily hand-written rules overfit text their author has already read. After that run I fixed the misses as general patterns and then scored blind2 once, without changing anything afterwards. On blind2:
- The new rules read the facts right in 23 of 30 cases. The first rules got 9, because they always say "no".
- Precision was 1.00 against 0.67.
- Required-check recall was 0.96 against 1.00. The new rules give lean plans, so a missed fact costs a check.
- All seven misses were about measurement differences or missing values, phrased in ways no pattern covered. One example is "hospitals 1–3 measure BNP; 4 and 5 measure NT-proBNP". Rare outcomes had no misses.

After blind2 I fixed those misses too, as general patterns: two groups of sites compared in one sentence ("UK practices report IFCC while US clinics report NGSP", "two centres … the third"), indirect missing data ("did not always fill this in", "many visits lack it"), and counts like "only 18 … across 1,050". Then I added a trained model (next paragraphs) and scored blind3 once.

**Training on thousands of real datasets (a negative result).** To go past hand-written rules for free, I downloaded every usable dataset description from OpenML: 3,289 real descriptions, each with facts OpenML measured from the data (927 have missing values; 287 of 1,115 classification datasets have a class at 5% or less). I trained a small text classifier on them (TF-IDF + logistic regression), saved as plain JSON so using it needs no extra libraries. Because it made results worse, its code and model are not included in the repository.

- **On OpenML** (a fixed 20% of datasets held out) it looked good: F1 0.74 for missing values and 0.69 for rare outcomes, against 0.23 and 0.09 for the rules.
- **On blind2, scored once**, adding it to the rules *lowered* exact plans from 23/30 to 15/30. It flagged missing values on 9 datasets whose text never says so.

The reason shows in its strongest words: "kaggle", "vivienda", "meta album", "images". The model learned which *families* of datasets tend to have missing data or rare classes, not how people *say* so. OpenML's labels describe the data, while this task is about what the description states. The two only partly overlap. Related datasets on both sides of the OpenML split probably also inflated its OpenML score.

So that model stays an opt-in for comparison (`--proposer rules+openml`). The lesson: thousands of labels only help if they label the same thing the task asks about.

**A sentence model trained on labels that match the task.** So I had three separate AI agents (never shown the rules or any case) write 1,199 sentences of dataset documentation, each labeled for the three facts, about half of them hard negatives ("no blank entries", "absent pulses", "a central lab ran every sample", "seen in one patient in five"). A small text model (TF-IDF + logistic regression, `training/train_sentences.py`) scores each sentence of a description. Two details mattered:
- **The rules can veto the model where it cannot read.** A word-count model cannot see negation or arithmetic, so a sentence the rules know says "complete", or that states a rate above 5%, cannot make the model flag missing values or a rare outcome.
- **Thresholds are set on whole descriptions, not sentences.** A description is flagged if any sentence passes, so per-sentence thresholds gave too many false alarms. The thresholds were chosen on 3,000 descriptions simulated from cross-validated sentence scores. I did not use the case folders: the rules were already tuned to get all 84 seen cases right, so those cases would always have said "turn the model off".

In cross-validation on the sentences, the combination raised F1 for site differences from 0.56 (rules) to 0.89, and for missing values from 0.76 to 0.84. Rare outcomes stayed about the same (0.86 to 0.88): the rules already do the arithmetic. **On blind3, scored once, rules + sentence model got 32/40 exact plans against 28/40 for the rules alone, 19/40 for the OpenML model and 0/40 for the first rules.** It is now the default. It needs no API, no network and no scikit-learn at run time; the model is a 4 MB JSON file of word weights.

The 8 blind3 misses: four "missing values" cases, two rare outcomes and two site differences. I have not looked at them closely or changed anything since, so blind3 stays a fair number for this version. To improve further, add labeled sentences to `training/sentences/`, run `python -X utf8 training/run_all.py`, and write a new blind set before claiming a new score.

**Pushing toward 99.9%.** I was asked for 99.9%. For reading free text that is not reachable, and it could not be shown even if it were: claiming 99.9% needs roughly 3,000 new cases in a row with no error. So I split the goal in two.

- **Safe plans: 100%, by design.** The policy only ever adds cheap aggregate checks when a fact is true. So the proposer now always includes the check a fact would add (for example `num_classes`, `data_distribution_plot`, `sharpness`) as a marked precaution when it did not see that fact. A misread fact can no longer remove a needed check, and the policy never adds a check that sends records or breaks on missing values. A test checks this on all 124 seen cases. On blind4 it held for 200 of 200.
- **Facts: as high as possible, and certain when stated.**
  - Descriptions may now state the facts outright (`"facts": {...}`), which makes them 100% right.
  - When the reader is unsure (the model is just below its threshold and the rules are silent), the plan asks a question and will not run until it is answered (`--answer missing_values=yes`). The band was set on simulated descriptions to ask about at most ~5% per fact.
  - Optionally (`--ask-ai`) Claude Haiku 5.5 answers instead of the user. Every answer, from a person or the API, is saved to a local index (`autoplan/label_index.json`). The same sentence is answered from there for free next time, and the next retrain learns from it, so API use shrinks with use.
- **More training data and better rules.** 800 more labeled sentences (now 1,999) focused on mixed documentation and hard minimal pairs. After blind3 had been scored once, I fixed its misses as general patterns, for example "Of 2,960 infants, 112 developed…", "present for about two thirds…", "not a blank", "Centres differ in pipeline".
- **A bigger, double-labeled test.** Four new agents wrote `blind4` (200 cases). Two other agents labeled the same 200 descriptions without seeing the first labels; they agreed on every fact in every case. So on this set the labels are not the limit; the reader is.

**blind4, scored once** (200 cases):

| proposer | safe plans | all three facts right | asked | right once questions are answered |
|---|---|---|---|---|
| first rules | 197 | 63 | – | 63 |
| rules + OpenML model | 200 | 112 | – | 112 |
| rules | 200 | 142 | – | 142 |
| **rules + sentence model** | **200** | **165 (82.5%)** | 28 | **172 (86%)** |

One honest wrinkle: my first blind4 run used a model trained before the last rule fixes and scored 162; the saved version, retrained by `training/run_all.py` with nothing changed after seeing blind4, scores 165. Training is deterministic. On the cases I had already seen (and tuned on), the same reader gets 122 of 124 right. The drop to about 82% on fresh cases is the honest gap between "fits what I've read" and "reads new text", and it is the number to quote. Errors by fact on blind4: missing values 19, site differences 11, rare outcomes 5. With 200 safe plans out of 200, a 95% lower bound on the safe-plan rate is about 98.5%; the design argument, not the sample, is what supports 100%.

To go beyond this without the API, the useful next data is real study documentation, not more synthetic sentences. Each `--answer` a team gives on real descriptions goes into the index and the next retrain.

**Two rounds: measure the facts instead of reading them.** Reading facts from how someone wrote a description tops out around 82.5% here. Most of what it misses can simply be measured at the hospitals. So before the plan, each hospital runs a short profile inside its APPFL client (`autoplan/profile_module.py`, through the same CADRE hook as AIDRIN) and sends back:
- record and outcome counts;
- the share of missing values per column;
- per-column quartiles.

These are the same kinds of numbers APPFL's `sample_size`, `class_distribution`, `completeness` and `feature_statistics_plot` already share. Nothing per patient leaves. Small counts are sent as they are, matching APPFL. The facts then come from the numbers (`autoplan/profile_round.py`):
- **Missing values:** any missing share above zero.
- **Rare outcome:** the smallest outcome class is 5% or less of all records pooled.
- **Site differences:** the middle half (first to third quartile) of a numeric column at one hospital does not overlap another's, and either the medians differ 1.8 times or more, or the gap is at least half a spread.

The first two are counted, so they replace the text reading. For site differences, a "yes" from either the numbers or the text wins. Small calibration offsets do not show in quartiles, so the text still matters there.

To score it, `evaluate_profile.py` builds four hospitals for each blind4 case whose data matches the answer key. The hospitals also have ordinary differences: sizes from 80 to 800, different patient mixes in every column, and outcome rates sometimes just above the 5% line. Site differences were drawn as unit mix-ups (40%), device offsets of 0.25 to 2.5 standard deviations, or scale changes of 1.1 to 1.6 times. I set the site rule on blind3's simulated hospitals (it had five false alarms at first) and then ran blind4 once:

| | description only | two rounds |
|---|---|---|
| all three facts right | 165 / 200 (82.5%) | **179 / 200 (89.5%)** |
| right once questions are answered | 172 | **180** |
| cases with a question | 28 | **4** |
| wrong: missing values / rare / site differences | 19 / 5 / 11 | 5 / 6 / 10 |
| safe plans | 200 | 200 |

What the hospital numbers could and could not see:
- **Unit mix-ups:** 18 of 18 caught.
- **Large device offsets:** 2 of 3 caught.
- **Small offsets and scale changes:** 8 of 24 caught.
- **False alarms:** 1 in 111 cases without a difference.

Of the 21 remaining misses:
- **6 are outcome rates near the 5% line.** The simulated data landed on the other side, so on real data the measurement would be the truth.
- **8 are image datasets**, where only label counts are profiled and the text decides.
- **6 are small device differences that neither the numbers nor the text caught.**
- **1 is the false alarm.**

Two caveats. These hospitals are simulated from the answer key, so missing values and rare outcomes are close to right by construction, and the site-difference result depends on the kinds of differences I chose to simulate. A real federated run would be the proper test.

**Claude proposer.** Not run yet: this computer has no Claude API credentials. It gets the same flag definitions and plan policy, is tested with a fake client, and can be scored on the same held-out set with `python -X utf8 evaluate.py --proposer claude --cases cases/blind4`. Claude was not tuned on blind4 either, so this would be a fair comparison against 165/200.

**Safety checks.** The tests (120, none needing credentials) confirm the following:
- record-sending checks never pass, even with permission
- a check that can reveal a record's value passes only with `--allow-individual-values`
- descriptions carrying rows or example values are refused
- a saved plan edited to add `feature_space_distribution` is refused at run time
- a plan made for one dataset cannot be run on another
- nothing reaches a client without `--approve`
- AIDRIN metrics off the allow list (such as `hipaa_compliance`) are refused in a saved plan and are not run by the client module
- what the AIDRIN module returns is aggregates only: a distinctive value planted in one record never appears in it, and no plots or example rows are included
- the hospital profile holds only counts, missing shares and quartiles (a planted extreme value never appears), and APPFL's client returns the same profile as the direct calculation
- measured facts replace the text, except that a measured "no" for site differences keeps a "yes" from the text, and facts stated in the description still win over both

## Things I found in APPFL along the way

Running real plans turned up four problems in APPFL 1.12 (all on `main` as of commit `b512102`, 25 November 2026). I reproduced each one on small synthetic data:

1. **Missing values break or silently skew several checks.** With 10% of values missing:
   - `feature_statistics_plot` and `feature_space_distribution` raise errors. Because `generate_readiness_report` computes everything in one call, one error loses that hospital's entire report, including its `completeness` value, the check meant to catch missing data.
   - `variance`, `skewness`, `entropy` and `kurtosis` return `nan`.
   - `outlier_proportion` silently reports 0 for any feature with a missing value, because the percentiles become `nan` and every comparison is false.

   My runner now runs each check on its own, so a failure is recorded per check and the rest still arrive.
2. **Misspelled metric names are silently ignored.** Six example configs (under `mnist_dr`, `adult` and `config_gc/mnist_dr`) turn on `sparsity` or `outlier_propotion`. The client reads only `overall_sparsity` and `outlier_proportion`, so those checks never run, with no error or warning. The checker in this repository refuses unknown names for exactly this reason.
3. **`time_to_event_imbalance` crashes whenever the dataset has a `data_label` attribute**, which is how APPFL's own datasets are built. In that case the client turns the labels into plain lists with `.tolist()`, and the metric then calls `.numpy()` on each one. It works only when the dataset has no `data_label` attribute.
4. **`outlier_detection_plot` fails with more than 14 features**, because the box plots are drawn in a fixed 2 × 7 grid. The checker now refuses it for wider data.

There is also one privacy point. `class_distribution` and `class_distribution_plot` send exact counts, and in the rare-sepsis run hospital C reported 3 positive cases. That is the same small-cell problem you pointed out in the calibration module, and the same fix (suppress or merge counts below 5 or 10) would apply here.

The catalog records each of these as a known problem, and both proposers see them. The rules proposer now uses `data_distribution_plot` instead of `feature_statistics_plot`.

## Limitations

- **The labels are still judgments.** The blind cases were written and labeled by AI agents that never saw the rules, which removes the worst bias (me writing rules for text I had read). But the descriptions are synthetic, the labels are one reader's call, and the policy that turns labels into plans is mine. Forty cases is also small: one more miss moves the score by 2.5 points. The training sentences were also written by AI agents, so the model may know their style better than real documentation. Real dataset descriptions from APPFL or AIDRIN users, labeled by someone on the team, would be a better test.
- The synthetic hospitals are simple. Real sites differ in ways a description cannot show.
- The proposer can only act on what a description says. If no one writes down that a site measures in different units, the readiness metrics have to catch it.
- APPFL's checks treat all inputs as one tensor, so completeness, skewness and similar values mix every feature together. AIDRIN's module now gives these per column, but only for metrics on its allow list.
- The AIDRIN allow list and its "sends only aggregates" summaries are my reading of AIDRIN's outputs. The AIDRIN team should review them before they are trusted with real data.
- AIDRIN's plan uses one intent ("training"). AIDRIN offers others (publishing, benchmarking, curation), which would change what it recommends.
- Everything ran in one process. I have not tried this over gRPC.

## Next steps I would suggest

1. **Fix the four APPFL problems above.** These are small, separate pull requests: validate `dr_metrics` names and warn on unknown ones; compute each metric inside its own try/except; ignore `nan` in the statistics and outlier checks; fix the `time_to_event_imbalance` label handling; let the box-plot grid grow with the number of features. I would be glad to do these if they would be useful.
2. **Small-cell suppression for `class_distribution`**, reusing the threshold from the calibration module.
3. **Independent expected plans.** If someone on the APPFL or AIDRIN team wrote the expected checks for three or four of these datasets without seeing either proposer, the Claude comparison would mean much more.
4. **Grow the AIDRIN side with the AIDRIN team.** The guidance and the duplicate, completeness and outlier metrics now run through APPFL's CADRE hook. Next would be:
   - `representation_rate` on the description's `subgroup` columns, once there is agreement on what may be shared;
   - a duplicate-removal remedy that runs only with approval;
   - running `hipaa_compliance` inside each hospital before it joins, as a gate rather than a shared metric.
5. **Try both rounds over gRPC on real data**, with the server planning and the clients profiling and running. That would also give a real-data score for the site-difference rule, which is only tested on simulated hospitals here.
