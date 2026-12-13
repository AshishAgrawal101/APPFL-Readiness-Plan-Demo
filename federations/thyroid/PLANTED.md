# What I changed in this demo

The data is the public UCI thyroid cancer recurrence dataset (383 patients, CC BY 4.0, https://archive.ics.uci.edu/dataset/915), split at random into three hospitals of 180, 120 and 83 patients. I planted two problems:

- hospital_b: 34 of 120 `Smoking` values and 9 of 120 `Hx Smoking` values are blank.
- hospital_c: `Age` is in months instead of years.

The assessment never reads this file.
