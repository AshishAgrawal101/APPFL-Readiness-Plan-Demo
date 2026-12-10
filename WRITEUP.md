# Choosing AIDRIN and APPFL readiness checks without seeing the data

*Ashish Agrawal, December 2026. This follows up on the AIDRIN and APPFL plan I sent in October ([PLAN.md](PLAN.md)).*

## The question

APPFL lets a federated server ask every client to compute data-readiness metrics, but someone still has to decide which metrics to ask for, and the server can't look at the data to decide. AIDRIN is good at making that choice, but it makes it by inspecting a data file.

So the question I set out to answer was: can a tool pick sensible readiness checks for a new federated dataset without seeing the patient data, and can it be made safe enough that a person only has to approve the plan rather than check every item by hand?

## The short answer

Mostly, yes. The version I ended up with works in two rounds. First, each hospital sends a short summary of its data. The tool reads three facts from those summaries and from the written description, then proposes a plan of APPFL checks and AIDRIN metrics. A person approves it, and the hospitals run it, with AIDRIN running inside each APPFL client.

On 200 test datasets it had never seen, every plan was safe, and it got all three facts right in 179 of them (89.5%). Working from the written description alone, it gets 165 (82.5%). The test datasets are made-up descriptions written by AI agents, and the hospitals are simulated, so I'd treat these numbers as promising rather than proven.

## What I built

**A catalog of APPFL's readiness checks.** APPFL 1.12 has 25 of them in `ClientAgent.generate_readiness_report`. For each one I recorded what it needs (class labels, event labels, images) and what it actually sends to the server. Most send only summary numbers. Two can send a real patient's value: `data_range` returns the minimum and maximum, and `outlier_detection_plot` draws each outlier point. Two send records outright: `data_sample_plot` sends pictures of 10 random records, and `feature_space_distribution` sends the PCA coordinates of every record.

**A description format** with column names, types, roles and free-text notes. Anything that looks like data (`rows`, `sample`, example values) is rejected, so patient records can't slip in that way.

**A reader and a policy.** The reader works out three facts:
- whether values will be missing;
- whether the outcome is rare (5% or less);
- whether sites measure things differently (units, devices, assays).

A written policy (`autoplan/policy.py`) then turns those facts and the task into a list of required checks. For example, if values are missing, checks that break on missing values are left out. If sites measure differently, `data_distribution_plot` is added.

**A checker** that every proposed plan goes through, whether it came from the rules or from Claude. It drops unknown check names, checks that send records (always), checks that could reveal one patient's value (unless explicitly allowed), image checks on tabular data, and label checks the task can't support. It gives a reason for each one it drops.

**An approval step.** Proposing only saves a plan file. Running it needs `--run <plan> --approve`. The file is checked again at that point, and it's refused if it was made for a different dataset.

**AIDRIN inside APPFL.** AIDRIN 2026.11.1 has an intent-based recommender (`aidrin.intent.recommend_metrics`). I give it a column profile built from the description, so it doesn't need a data file. Every metric it recommends shows up in the plan, marked either "runs at clients" or "not run" with a reason. I only allowed eight metrics to run at clients, and each one is cut down to summary numbers before anything leaves the hospital. For example, AIDRIN rates `hipaa_compliance` as critical, but I don't run it through the federation, because its results can quote the identifier it found. That scan makes more sense inside each hospital before it joins.

At each client, AIDRIN runs through APPFL's CADRE module hook (`autoplan/aidrin_module.py`), which is APPFL's own way to add custom client-side metrics. The hospital's data is written to a temporary file so AIDRIN can read it, then deleted. AIDRIN's results show up as extra columns in APPFL's HTML report.

**A hospital summary round** (`autoplan/profile_module.py` and `profile_round.py`), described further down. It also runs through the CADRE hook.

**324 test datasets** in `cases/`, each labeled with the three facts:
- `train` (14) and `test` (16): written by me.
- `blind` (24), `blind2` (30), `blind3` (40) and `blind4` (200): written by separate AI agents that never saw my rules, the training data or the other cases. Each set has SHA-256 hashes (`freeze.py`), so anyone can check the cases haven't changed since they were committed.

## Running it end to end

All 12 tabular training cases ran from start to finish: propose, save, re-check, approve, then run with APPFL 1.12 and AIDRIN on four synthetic hospitals. Hospital A is clean, and each of the others has problems planted in it: B has missing values, C has a few missing values, a rare outcome and repeated rows, and D is small with some entry errors. Here's the rare-sepsis case (`results/runs/10_rare_sepsis.json`):

| hospital | records | APPFL completeness | outcome counts | APPFL class imbalance | APPFL outlier share | AIDRIN repeated rows | AIDRIN outlier share | AIDRIN flags |
|---|---|---|---|---|---|---|---|---|
| A | 400 | 1.00 | 274 / 126 | 0.26 | 0.00 | 0.0% | 0.3% | none |
| B (missing values) | 250 | 0.87 | 191 / 59 | 0.37 | 0.00 | 0.0% | 0.9% | 10.8% of values missing |
| C (rare outcome, repeated rows) | 120 | 0.99 | 117 / 3 | 0.67 | 0.00 | 4.2% | 0.6% | 1.0% of values missing; 4.2% duplicate rows |
| D (small, entry errors) | 60 | 1.00 | 43 / 17 | 0.31 | 0.06 | 0.0% | 5.0% | 5.0% outlying values; resp_rate skewness 4.8 |

The two tools cover different things:
- Only AIDRIN noticed hospital C's repeated rows, the kind of thing a double export would cause. APPFL doesn't have a duplicate check.
- APPFL reports 0.00 outliers for hospitals B and C, but that number can't be trusted, because APPFL counts zero outliers in any column with a missing value (more on this below). AIDRIN skips the missing values, so its 0.9% for hospital B is a real measurement.
- AIDRIN gives completeness and skewness column by column, while APPFL pools every column into one number.

Across the 12 runs, AIDRIN flagged the missing values at every hospital that had them, and hospital C's repeated rows in 11 of them. The 12th dataset is all yes/no columns, where identical rows are normal, so the duplicate check is left out on purpose. AIDRIN has no flag for a rare outcome; APPFL's class counts cover that. The only check that failed in any run was APPFL's `time_to_event_imbalance` on the survival dataset, which is an APPFL bug (number 3 below).

One thing to know about `run_cases.py`: it approves each plan automatically so all 12 can run in one go. With `propose.py`, a person has to pass `--approve`.

## Reading the facts from the description

This took the most work.

My first rules only looked at the task and the column types, so every dataset got the same broad plan. They never missed a check, but about a third of what they proposed wasn't needed, and they couldn't tell when a check would break.

The newer rules (`autoplan/signals.py`) read the free text. They understand rates written as "2%", "two percent", "one child in forty" or "0.4 per 1,000". They handle negations like "the extract is complete" and "gaps were imputed", and they ignore "missing" when it's a medical finding, as in "missing teeth".

The scores along the way are a good lesson in how easy it is to fool yourself:

| set | cases | first rules | new rules | fair? |
|---|---|---|---|---|
| my own 30 cases | 30 | 0 | 30 | no, I tuned until they passed |
| blind, first run | 24 | 0 | 8 | yes, at the time |
| blind2, one run | 30 | 0 | 23 | yes, at the time |
| blind3, one run | 40 | 0 | 28 (rules) / 32 (rules + text model) | yes |

These count "exact" plans: every required check, nothing extra, and all three facts right. Going from all 30 of my own cases to 8 of 24 on someone else's showed me how quickly hand-written rules overfit to text you've already read. After each blind set, I fixed the misses as general patterns rather than one-off fixes, then used a brand-new set for the next score. For example, one miss was "hospitals 1–3 measure BNP; 4 and 5 measure NT-proBNP", which became a general pattern for two groups of sites being compared in one sentence.

**An experiment that didn't work.** To go past hand-written rules for free, I downloaded every usable dataset description from OpenML: 3,289 real descriptions, each with facts OpenML had measured from the data. I trained a small text classifier on them. On held-out OpenML data it looked good (F1 of 0.74 for missing values, against 0.23 for the rules). But on blind2 it made things worse, dropping exact plans from 23 to 15 of 30. Its strongest words were things like "kaggle" and "images". It had learned which families of datasets tend to have missing data, not how people describe it. So it isn't included. The lesson for me was that lots of labels only help if they label the same thing you're asking about.

**A text model that did work.** I had three separate AI agents write sentences in the style of dataset documentation, each labeled for the three facts. About half were tricky negatives like "no blank entries", "absent pulses" or "seen in one patient in five". I trained a small model (TF-IDF plus logistic regression, in `training/train_sentences.py`) to score each sentence of a description. It's stored as plain JSON, about 6 MB of word weights, so it needs no API, no network and no scikit-learn to run.

Two things made it work. First, the rules can overrule the model where a word-counting model can't follow the meaning: if a sentence says the data is complete, or gives a rate above 5%, the model can't flag it. Second, I set the thresholds on whole descriptions rather than single sentences, using 3,000 simulated descriptions, because per-sentence thresholds gave too many false alarms.

On blind3, rules plus the text model got 32 of 40 exact plans, against 28 for the rules alone.

## Making it safe, and testing it properly

It's tempting to aim for something like 99.9% accuracy. For reading free text, I don't think that's reachable, and you couldn't show it even if it did: you'd need about 3,000 new cases in a row with no mistakes. So I split the goal into two parts.

Safe plans can be 100%, by design. The policy only ever adds cheap summary checks when a fact is true. So whenever the tool doesn't see a fact, it includes that fact's check anyway and marks it as a precaution. A misread can then cost a warning, but never a needed check. A test checks this on all 124 cases I'd already seen. To be clear, this is a guarantee of the design, not something the test results prove on their own: the same policy writes both the expected plans and the tool's plans.

The facts themselves should be as accurate as possible, and certain when someone states them:
- A description can state the facts directly (`"facts": {...}`), and then they're always used.
- When the tool is unsure, it asks a question, and the plan can't run until someone answers. I set this so it asks about no more than about 5% of facts.
- Optionally, `--ask-ai` lets Claude Haiku 5.5 answer instead. Every answer, from a person or from the API, is saved to a local index (`autoplan/label_index.json`). The same sentence is never asked about twice, and the next retrain learns from it, so API use goes down over time.

I also added 800 more training sentences (1,999 in total) and wrote a bigger test set. Four new agents wrote `blind4` (200 cases), and two other agents labeled the same 200 descriptions without seeing the first labels. They agreed on every fact in every case. That shows the labels are consistent, though not that they're right, since both sets of labelers were AI agents.

Scored once on blind4:

| reader | safe plans | all three facts right | asked a question | right once questions are answered |
|---|---|---|---|---|
| first rules | 197 | 63 | – | 63 |
| rules + OpenML model | 200 | 112 | – | 112 |
| rules | 200 | 142 | – | 142 |
| rules + text model | 200 | 165 (82.5%) | 28 | 172 (86%) |

One thing I should mention: my very first blind4 run scored 162, because it used a model trained before my last rule fixes. Retraining with nothing changed after seeing blind4 gives 165, and training gives the same model every time. On the 124 cases I'd already seen and tuned on, the same reader gets 119 right (`results/seen/`). The drop to about 82% on new cases is the real gap between "fits what I've read" and "reads new text", so 82.5% is the number I'd quote for this mode. Most of the misses were about missing values (19) and site differences (11), with 5 about rare outcomes.

## Measuring the facts instead of reading them

Reading the description seemed to top out around 82.5%. But most of what it missed is something you can just measure at the hospitals. So I added a first round: before any plan is made, each hospital runs a short summary inside its APPFL client and sends back three things:
- record and outcome counts;
- the share of missing values in each column;
- the quartiles of each numeric column.

These are similar to what APPFL's `sample_size`, `class_distribution` and `completeness` already send. No patient records are included, but two things are worth knowing. Small counts are sent as they are, the same way APPFL does it. And at a very small hospital, a quartile can be exactly one patient's value, the same issue `data_range` has with its minimum and maximum. Rounding the quartiles would be an easy fix.

The facts then come straight from the numbers:
- **Missing values:** any column at any hospital with a missing share above zero.
- **Rare outcome:** the smallest outcome class is 5% or less of all records combined.
- **Site differences:** for some numeric column, the middle half of the values at one hospital doesn't overlap the middle half at another, and either the medians differ by 1.8 times or more (which is what a unit mix-up looks like) or the gap is at least half the width of that middle half.

Missing values and rare outcomes are counted directly, so they replace whatever the text said. Site differences are different. A lab whose machine reads a few percent high won't show up in quartiles, so if either the numbers or the text says the sites differ, I go with "yes".

To test this, `evaluate_profile.py` builds four hospitals for each blind4 case so that their data matches the case's answer key. I also gave the hospitals the normal kinds of variation real ones have: sizes from 80 to 800, different patient mixes, and outcome rates that sometimes sit just above 5%. When a case has a site difference, I simulated it as a unit mix-up (40% of the time), a device offset of 0.25 to 2.5 standard deviations, or a 1.1 to 1.6 times scale change. I tuned the site rule on blind3's simulated hospitals first, where it started with five false alarms, and then ran blind4 once:

| | description only | with hospital summaries |
|---|---|---|
| all three facts right | 165 / 200 (82.5%) | 179 / 200 (89.5%) |
| right once questions are answered | 172 | 180 |
| cases where it asked a question | 28 | 4 |
| wrong about missing / rare / site differences | 19 / 5 / 11 | 5 / 6 / 10 |
| safe plans | 200 | 200 |

On site differences, the hospital numbers alone caught:
- unit mix-ups: 18 of 18 in tabular datasets;
- large device offsets: 2 of 3;
- smaller offsets and scale changes: 8 of 24;
- (7 more were in image datasets, where there's nothing numeric to compare.)

They raised a false alarm in 1 of the 111 cases with no difference.

Of the 21 cases it still got wrong:
- 6 had an outcome rate close to 5%, where the simulated data landed on the other side of the line. With real data, the measured rate would be the truth.
- 8 were image datasets, where the summary only has label counts, so the text still decides.
- 2 were small device differences that neither the numbers nor the text picked up.
- 5 were false alarms about site differences. Four came from the description's wording: the numbers said "no", but a "yes" from the text wins. The other one came from the numbers.

That rule trades false alarms for missed differences on purpose. A false alarm only adds one cheap chart to the plan.

Two caveats here. Because I built the hospitals from the answer key, missing values and rare outcomes are close to right almost automatically. And the site-difference result depends on which kinds of differences I chose to simulate. A run on real federated data would be the proper test.

## Claude as the reader

I haven't been able to run this yet, because this computer doesn't have Claude API credentials. The Claude reader gets the same fact definitions and plan policy, and it's tested with a fake client. It can be scored on the same test set with `python -X utf8 evaluate.py --proposer claude --cases cases/blind4`. Since Claude wasn't tuned on blind4 either, it would be a fair comparison.

## What the tests check

There are 120 tests, and none of them need an API key. Among other things, they check that:
- checks that send records never get through, even with permission;
- a check that could reveal one patient's value only gets through with `--allow-individual-values`;
- descriptions with rows or example values in them are refused;
- a plan edited by hand to add `feature_space_distribution`, or AIDRIN's `hipaa_compliance`, is refused when it runs;
- a plan made for one dataset can't be run on another;
- nothing reaches a hospital without `--approve`;
- the AIDRIN module and the hospital summary only return summary numbers (an unusual value planted in one record never appears in the output);
- APPFL's client returns the same summary as calculating it directly;
- measured facts replace the text, except that a measured "no" for site differences doesn't override a "yes" from the text, and facts stated in the description always win.

## Problems I ran into in APPFL

Running real plans turned up four problems in APPFL 1.12. All of them are still on `main` as of commit `b512102` (25 November 2026), and I reproduced each one on small synthetic data.

1. **Missing values break or quietly skew several checks.** With 10% of values missing:
   - `feature_statistics_plot` and `feature_space_distribution` raise errors. Since `generate_readiness_report` computes everything in one call, a single error loses that hospital's whole report, including `completeness`, the very check meant to catch missing data.
   - `variance`, `skewness` and `kurtosis` return `nan`.
   - `outlier_proportion` reports 0 for any column with a missing value, because the percentiles become `nan` and every comparison comes out false.

   My runner works around this by running each check separately, so one failure doesn't take the rest down with it. My policy leaves out the checks that crash, but it still includes `outlier_proportion`, so with missing values that number should be read with care (as in the hospital B and C rows above).
2. **Misspelled metric names are silently ignored.** Six example configs (under `mnist_dr`, `adult` and `config_gc/mnist_dr`) turn on `sparsity` or `outlier_propotion`. The client only knows `overall_sparsity` and `outlier_proportion`, so those checks just never run, with no warning. That's why the checker here refuses unknown names.
3. **`time_to_event_imbalance` crashes whenever the dataset has a `data_label` attribute**, which is how APPFL's own datasets are built. The client turns the labels into plain lists with `.tolist()`, and the metric then calls `.numpy()` on them. My plans still ask for it on survival data, since it's the right check once this is fixed.
4. **`outlier_detection_plot` fails with more than 14 features**, because the box plots go in a fixed 2 × 7 grid. The checker refuses it for wider datasets.

There's also a privacy point. `class_distribution` and `class_distribution_plot` send exact counts. In the rare-sepsis run, hospital C reported 3 positive cases, which at a small hospital could point to real people. Suppressing or merging counts below 5 or 10 would fix it.

## Limitations

- The answer keys are still judgments. The blind cases were written and labeled by AI agents that never saw my rules, which removes the worst bias, but the descriptions are synthetic and the policy that turns facts into plans is mine. The training sentences were also written by AI agents, so the model may know their style better than real documentation. Real dataset descriptions from APPFL or AIDRIN users would be a much better test.
- The synthetic hospitals are simpler than real ones.
- The list of AIDRIN metrics I allow at clients, and how I cut each one down to summary numbers, are my own reading of AIDRIN's outputs. The AIDRIN team should look them over before they're trusted with real data.
- The AIDRIN recommendations use a single intent ("training"). AIDRIN supports others, like publishing or benchmarking, which would change what it recommends.
- Everything ran in one process on my laptop. I haven't tried it over gRPC.

## What I'd suggest next

1. **Fix the four APPFL problems above.** Each is a small, separate pull request: warn on unknown metric names, run each metric in its own try/except, ignore `nan` in the statistics and outlier checks, fix the label handling in `time_to_event_imbalance`, and let the box-plot grid grow with the number of features. I'd be glad to do these if they'd be useful.
2. **Suppress small counts in `class_distribution`.**
3. **Get independent expected plans.** If someone on the APPFL or AIDRIN team wrote the expected checks for a few of these datasets without seeing the tool's output, the comparison would mean a lot more.
4. **Expand the AIDRIN side with the AIDRIN team.** For example: `representation_rate` on the subgroup columns once there's agreement on what can be shared, a duplicate-removal fix that only runs with approval, and running `hipaa_compliance` inside each hospital as a check before it joins.
5. **Try both rounds over gRPC on real data.** That would also give a real score for the site-difference rule, which so far has only been tested on simulated hospitals.
