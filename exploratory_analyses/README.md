# Exploratory analyses of October 2026

These analyses were carried out on 1 and 2 October 2026, about two months before the main analyses were defined. They led to the choice of the long eyes-closed block and of channel-level relative band power, and they had already shown a similar separation and a limited transfer to the second offender cohort. The main analyses are therefore not an independent confirmation.

[`exploratory_results.csv`](exploratory_results.csv) lists all of them, whatever their outcome. The main steps were:

| Step | Comparison | Result |
|---|---|---|
| 05, alpha reactivity (declared the primary test at that time) | 70 offenders vs 66 controls | rank-biserial r = −0.08 (95% CI −0.28 to 0.11), p = 0.395 |
| 03, 14 region-of-interest features | sg vs cg, 45/66 | AUC 0.53 |
| 07 B, channel-level relative band power, four epochs | sg vs cg, 45/55 | AUC 0.73 |
| 07e, channel-level relative band power, long eyes-closed block | sg vs cg, 45/55 | AUC 0.75 |
| 07f, transfer of the 07e model | sg2 vs held-out cg, 24/55 | AUC 0.58, p = 0.104 |

Group codes: `sg` = offenders recorded in the first period, `sg2` = offenders recorded in the second period, `cg` = controls. The analyses with 55 controls used the 100 participants who occur in both the recordings and the precomputed features of the dataset. Values are rounded to four decimals. The column `original_file` names the result file from which each row was taken; only the files that the main analyses reuse are part of this repository.
