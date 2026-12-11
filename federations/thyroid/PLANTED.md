# What was changed in this demo federation

The data is the public UCI "Differentiated Thyroid Cancer Recurrence" dataset
(383 patients, CC BY 4.0, https://archive.ics.uci.edu/dataset/915), split at
random into three hospitals (180 / 120 / 83). Two problems were planted so the
assessment has something to find:

- hospital_b: 34 of 120 `Smoking` values (28%) and 9 of 120 `Hx Smoking` values (7.5%) are blank.
- hospital_c: `Age` is stored in months instead of years.

The original data also has some identical rows already (about 5% overall).
This file is for people checking the demo; the assessment never reads it.
