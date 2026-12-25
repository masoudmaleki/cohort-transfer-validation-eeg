# Analysis definitions

The analyses in this repository were defined in writing before they were carried out, with two exceptions: the comparisons of block 5, whose values had already been calculated when the block was written, and the exploratory analyses of October 2026, which are listed in [`exploratory_analyses/`](../exploratory_analyses/README.md).

The definitions were written in Turkish and committed to the authors' version-control history at the times given below. This file is an English translation; references to local files and working notes were left out. The original text and the complete version history are available from the authors on request. [`commit_record.csv`](commit_record.csv) lists the commits that contain definitions, code, results, tables and figures.

| Block | Contents | Commit | Time (UTC+3) | Written |
|---|---|---|---|---|
| 1 (Y TANIMLARI) | Y-F and Y1–Y9, decision rules | f8dd968 | 2026-12-04 21:14:31 | before any result of block 1 |
| 2 (Y EK TANIMLARI) | Y5b, Y10, listings from saved files | 82aa163 | 2026-12-05 16:25:41 | after Y1–Y9, before Y5b and Y10 |
| 3 (Y ŞEKİL VE TABLO TANIMLARI) | summary files, tables, figures | b960ab0 | 2026-12-05 16:53:29 | after Y1–Y10; no new model |
| 4 (Z TANIMLARI) | sensitivity analyses Z0–Z6 | e7295fc | 2026-12-24 23:23:30 | after Y1–Y10, before Z0–Z6 except as stated in the block |
| 5 (Z EK TANIMLARI) | comparisons Z7, final tables and figures | 619bf83 | 2026-12-25 11:59:16 | after Z0–Z6 and after the values of Z7 had been calculated |

Group codes: `sg` = offenders recorded in the first period (45 in the analysis sample), `sg2` = offenders recorded in the second period (24), `cg` = controls (66).

---

## Block 1. Main analyses, Y-F and Y1–Y9

### Common settings

- **Segments.** The long eyes-closed block (465 s, starting 5 s after the third eyes-closed marker; four non-overlapping parts of 116.25 s; preprocessed recordings) and the four published epochs C1, O1, C2 and O2 (C eyes closed, O eyes open).
- **Features.** Set B: relative band power in delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz) and beta (13–30 Hz), with the power from 1 to 30 Hz as the denominator; Welch spectra with 4-s Hann windows and 50% overlap; 128 channels × 4 bands = 512 features. Set A: base-10 logarithm of the absolute band power.
- **Samples.** S111: sg 45 and cg 66, that is, all sg and cg participants with a long block. S135: S111 and sg2 24. Four sg participants with short recordings (1009, 1013, 1020, 1021) and sub-1084sg2 have no long block.
- **Pipeline P.** StandardScaler → SelectKBest (`f_classif`; k ∈ {10, 50, 100, 500}, or all features if there are fewer) → SVC with a radial basis function kernel (C ∈ {0.1, 1, 10}). Outer loop: StratifiedGroupKFold(5, shuffled) × 20 repetitions, seed `M7.SEED + r`. Inner loop: StratifiedGroupKFold(5). A row is one participant × part; the participant score is the mean of the decision values of the rows.
- **CTV function.** In every outer fold it trains P, scores the held-out source participants and all participants of the target cohort, and returns the fold number, participant, group and score. Y1, Y2, Y3, Y3b, Y4, Y6 and Y8 use this function (without a target cohort, only the source is scored).
- **Main statistic.** Participant-level AUC averaged over repetitions: one AUC per repetition from the scores of all outer folds, then the mean of the 20 repetitions.
- **95% confidence interval (CI).** Percentile interval of a class-stratified participant bootstrap of the observed scores (2000 resamples, `default_rng(20261204)`). The AUCs of the 20 repetitions are computed on the same resample and averaged. The models are not retrained; this is stated as a limitation.
- **Permutation test.** Labels are shuffled between participants; each permutation has 20 repetitions with seeds `M7.SEED + 900000 + 50·i + r`; the statistic is the same as the observed one; p = (k + 1)/(N + 1).
- **Further metrics.** Participant level, threshold 0, offenders positive: balanced accuracy, sensitivity, specificity, F1 score and Golden Distance.
- The participant scores of every observed repetition and fold are saved. No correction for multiple comparisons; all p values other than that of Y1a are descriptive.

### Y-F. Features and their verification

- Sets B and A of the long block for S135; sets B and A of the epochs for S111 and the 24 sg2 participants.
- Feature check: for participants who also occur in files saved earlier, the largest absolute difference must be at most 1e-10; otherwise the script stops.
- Method check: the CTV function is applied to the 100 participants of an earlier analysis (07e), with the 24 sg2 participants as the target and the same seeds. (1) The transfer AUC of every fold must agree with the saved value (07f) to 1e-12; otherwise the script stops. (2) The participant AUC of every repetition must agree with the saved value (07e) to 1e-12. If (1) holds but (2) does not, the CTV function follows the training path of the earlier transfer function, the source AUC is taken from the same models, and the difference is reported.
- Additional check: the cell channel–SVM–no exclusion of Y6 must be identical to Y1a (1e-12).

### Y1. Main model

- Y1a: sg vs cg; S111; long block, set B; N = 1000 permutations.
- Sensitivity models (S111; N = 200): Y1b eyes-closed epochs (C1, C2); Y1c eyes-open epochs (O1, O2); Y1d all epochs; Y1e long block, set A.

### Y2. All offenders

- sg and sg2 (69) vs cg (66); S135; long block, set B; N = 1000.

### Y3. Cohort-transfer validation (same run as Y1a; target cohort sg2, 24 participants)

- S_k: AUC between the held-out cg and the held-out sg in fold k. T_k: AUC between the same held-out cg and all sg2 in fold k. S̄ and T̄: means over the 100 folds. TRR = (T̄ − 0.5)/(S̄ − 0.5). Δ = S̄ − T̄.
- Joint bootstrap: 2000 resamples, `default_rng(20261204)`; multinomial weights for cg (66), sg (45) and sg2 (24) in a weighted AUC, the same weights in all folds. Percentile CIs for T̄, S̄, Δ and TRR; one-sided bootstrap p for Δ > 0 as the proportion of resamples with Δ ≤ 0. A fold whose weights sum to zero is left out of that resample.
- Permutation p of T̄: null distribution of T̄ from the models of the Y1a permutations (training labels shuffled; true held-out cg against sg2; N = 1000).
- Y3b: source sg2 (24) vs cg (66), target sg (45). Nested AUC of sg2 vs cg and fold-wise AUC of the held-out cg against all sg (reverse transfer); N = 200.

### Y4. Nuisance variables (S111; sg vs cg; seeds of Y1a)

- Variables: age (participants file), clock time of the recording (hour + minute/60), muscle index (median slope of the spectrum from 30 to 40 Hz).
- Y4a: these three variables only; StandardScaler → L2 logistic regression (C ∈ {0.01, 0.1, 1, 10}; five inner folds).
- Y4b: set B plus the three variables, which always enter the model (feature selection acts on the EEG columns only); pipeline P. Paired differences Y4b − Y4a and Y4b − Y1a per repetition, with mean and bootstrap CI.
- Y4c: removal of the three variables as the first step of the pipeline. In the training controls, each feature is regressed on age, clock time and muscle index; the coefficients are applied to all rows; the residuals enter P. The step is repeated in the inner folds. In the permutations, "control" follows the shuffled label. N = 200.

### Y5. Associations within groups (descriptive)

- Scores: mean of the 20 repetitions of Y1a; for sg2, mean over all folds and repetitions of Y3.
- In each group: Spearman correlation of the score with the recording date (days from 2021-01-01), the clock time and age.
- Within sg: users vs non-users of cocaine, cannabis and alcohol; within cg: socioeconomic stratum 1 vs ≥ 2 and alcohol users vs non-users; rank-biserial r.
- 95% CIs from 2000 bootstrap resamples; no correction.

### Y6. Spatial resolution (S111; long block; seeds of Y1a; no permutations)

- Resolution: channel (512 features); region, the mean over each of the 32-channel BioSemi blocks A, B, C and D (4 × 4 = 16 features); global, the mean over the 128 channels (4 features).
- Classifier: P with the SVC; L2 logistic regression with the same feature-selection grid and C ∈ {0.01, 0.1, 1, 10}.
- Channel exclusion: none, or the participant-wise rule (FOOOF R² < 0.9 or robust z of the muscle index > 3). At channel level, excluded channels are imputed with the training median inside the pipeline; at region and global level, only the kept channels are averaged.
- Reference row: 14 region-of-interest features (posterior and global × 7) with L2 logistic regression.
- 3 × 2 × 2 = 12 cells and the reference row.

### Y7. Topography (465-s block)

- Base-10 logarithm of the relative band power per channel; sg (45) vs cg (66). Cluster-based permutation test per band (independent two-sample t; two-sided; cluster-forming threshold at p < 0.01; 5000 permutations; seed 20261204).
- Channel adjacency from the channel positions of one recording. The channel order must be the same in all 135 participants; otherwise the script stops.
- Y7b: the same test after removing age, clock time and muscle index by a regression estimated in the controls. Y7c: sg2 (24) vs cg (66), descriptive.
- Output: list of clusters (band, sign, channels, cluster p, peak t, Hedges' g, share of channels in the C block) and Hedges' g per channel and band.

### Y8. Frontal channels (S111; long block, set B; P; N = 200)

- Y8a: without the C block (384 features). Y8b: A block only (128 features).

### Y9. Leakage with the precomputed features of the dataset

- N1 (feature selection on all data) and N2 (feature selection within the training folds) with row-wise 5-fold cross-validation; random forest and SVM; 10 repetitions; participant-level and row-level AUC.
- The same design with shuffled labels: 200 permutations × 1 repetition (descriptive, not a test).

### Decision rules, fixed before the results

1. AUC of Y1a < 0.65 or p of Y1a > 0.05: stop (report the method only).
2. Otherwise, if the AUC of Y1a is ≥ 0.70 and p ≤ 0.01: AUC of Y4c ≥ 0.65, continue; AUC of Y4c < 0.65, shift the focus to CTV and the nuisance variables.
3. All other cases (0.65 ≤ AUC of Y1a < 0.70, or 0.01 < p ≤ 0.05): shift the focus as in rule 2.

- The statement "averaging over regions removes the pattern" is used only if, without channel exclusion, channel resolution exceeds region resolution by at least 0.10 AUC with both classifiers in Y6.
- The statement "the pattern is concentrated anteriorly" is used only if Y7 has a cluster with p < 0.0125 (Bonferroni for four bands) in at least one band and more than half of its channels lie in the C block.

**Outcome.** Y1a: AUC 0.766, p < 0.001 (N = 1000). Y4c: AUC 0.745. Rule 2 applied: continue. Channel minus region resolution was 0.096 with the SVC and 0.171 with logistic regression, so the first statement was not used. No cluster met the second criterion, so that statement was not used either.

---

## Block 2. Supplementary definitions, Y5b and Y10

Written after Y1–Y9 had been seen; descriptive, no decision rule.

- **Y5b, subsets (no retraining).** From the saved held-out scores of Y1a (20 repetitions), with the same statistic and CI: (a) sg without cocaine and cannabis use vs all cg; (b) sg with cocaine or cannabis use vs all cg; (c) sg and cg aged 15–18 years. Expected numbers of participants: 14/66, 31/66 and 39/64.
- **Y10, validation level (segment-level split).** Data, rows, steps and grid of Y1a. The rows are split without group information: outer StratifiedKFold(5, shuffled, `M7.SEED + r`), inner StratifiedKFold(5, shuffled, `M7.SEED + r + 17·f`), 20 repetitions. Row score: held-out decision value; participant score: mean of the four held-out decision values of the participant. Shuffled labels: 200 permutations × 1 repetition; mean and 2.5th and 97.5th percentiles (descriptive).
- **Listings from saved files (no new model).** Nested AUC of Y3b; fold tables of Y3 and Y3b; frequencies of the selected hyperparameters of Y1a and Y4c; comparison of Y9 with the subject-wise cells of 04b; characteristics of the S135 sample.

## Block 3. Summary files, tables and figures

No new model. Three summary files are computed from saved files and compared with values calculated separately from the same saved files; the script stops if they differ by more than 1e-6.

1. Paired difference Y4c − Y1a: mean −0.020539, CI −0.073098 to 0.029271, range over repetitions −0.077104 to 0.031650.
2. Fold summary of Y3 and Y3b: number of folds, number of folds with T_k < S_k (97 of 100 in Y3), smallest and largest S_k, T_k and S_k − T_k.
3. Summary of Hedges' g for Y7, Y7b and Y7c per band: mean, smallest and largest g, number of channels with |g| ≥ 0.4; per test, the largest |g| and the number of C-block channels among the 10 and 20 largest |g|.

Tables and figures are generated only from result files and checkpoints.

---

## Block 4. Sensitivity analyses, Z0–Z6

Written after Y1–Y10 had been seen and before the results below; exploratory.

### Purpose and limits of interpretation

- The analyses show how much the separation of Y1a and the transfer gap of Y3 depend on the recording period, the control group, the assignment to folds and single participants. Y1a and Y3 with the original folds remain the main results. No Z result replaces them, whether better or worse.
- Fixed before the results: sg (July–September 2021) and cg (February–September 2022) were not recorded in the same period. No Z result, whatever its direction, shows that the separation of Y1a is specific to offending. Two AUCs of similar size do not show that two models use the same information.
- No decision thresholds. All Z results are reported whatever their direction; Z2b and Z3a are given next to the main results. p values are descriptive and not corrected for multiple comparisons.

### Known when this block was written

- All results of Y1–Y10, including the plot of the control scores against the recording date.
- From the event markers and group labels alone, without EEG features or model scores: the timing patterns of Z1 and their distribution over the groups, and approximate AUCs of models that use timing only. SVM with six variables: sg–cg 0.92; transfer to sg2 0.53; within pattern 1 0.84; between the two control waves 0.99; sg2 vs the early wave 0.58. SVM without the time of the first marker: sg–cg 0.92; transfer to sg2 0.42; within pattern 1 0.78. Logistic regression (sg–cg; pattern 1): six variables 0.88 and 0.64; five durations 0.88 and 0.58. Random forest (tried, not used): 0.96 and 0.86. Pairs of sg and cg participants with similar timing were also sought; only about 12 pairs were found, and they are not used.
- The numbers of Z0a (from labels and seeds only) and the point values of Z5b and Z5c for sg vs cg.
- A small simulation of the coverage of the intervals with synthetic data had been tried; it is not used.
- Not known: Z0b, Z0c, Z2, Z3, Z4, Z5a, the intervals and sg2 values of Z5b and Z5c, and Z6.

### Common settings

- Data: long block, set B, four rows per participant; participants in alphabetical order; pipeline P and its grid as in block 1.
- **Original folds:** StratifiedGroupKFold of scikit-learn 1.7.1, as in the CTV function.
- **New folds:** built from the list of participants, not from the rows. Outer: StratifiedKFold(5, shuffled, seed s) on the participants. Inner: StratifiedKFold(5, shuffled, seed s + 17·f) on the outer training participants, where f is the outer fold. All rows of a participant move together.
- 20 repetitions with s = `M7.SEED + r`; AUC, CI, CTV quantities, joint bootstrap and permutations as in block 1.

### Z0. Assignment to folds

- Reason: in scikit-learn 1.7.1, StratifiedGroupKFold with shuffling does not keep the class proportions (corrected in 1.8.0). In the observed runs the participants are ordered by class, so the folds are balanced; with shuffled labels they are not. In addition, participants with consecutive identifiers almost never fall into the same fold.
- Z0a (no training): smallest and largest number of positive participants per outer fold, and the number of outer and inner folds with a single class, in the permutations of Y1a, Y2 and Y3b; share of consecutive identifiers in the same outer fold in the 20 observed repetitions of Y1a.
- Z0b: Y1a and Y3 with the new folds: AUC, S̄, T̄, Δ and their intervals; N = 1000 for the AUC and T̄. Mean, standard deviation and 95th percentile of the original and new null distributions are given side by side.
- Z0c: sg2 (24) vs cg (66), target sg (45), with the new folds; no permutations.

### Z1. Recording timing (no EEG features)

- Source: event markers in the preprocessed recordings of the 135 participants; time = (latency − 1)/sampling rate, not rounded.
- Six variables: time of the first marker, t1; durations of the 60-s blocks closed, open, closed, open, K1, A1, K2, A2; duration of the long eyes-closed block, K3. In sub-2019cg the marker that ends K3 is missing, and K3 is a missing value.
- Timing pattern (a descriptive classification found by inspecting the durations and the dates): K2 ≥ 59.82 s, pattern 3; otherwise K3 > 490 s, pattern 2; otherwise pattern 1. The numbers of participants are also given for limits of 59.80 and 59.86 s.
- Timing-only model: median imputation → StandardScaler → SVC (radial basis function, C ∈ {0.1, 1, 10}); no feature selection; one row per participant; recording date and clock time are not variables. Outer folds: those saved for Y1a; inner folds: StratifiedKFold(5, shuffled, `M7.SEED + r + 17·f`). Target sg2. AUC, S̄, T̄, Δ and intervals. The SVM is the main timing-only model because the EEG model uses the same classifier.
- Descriptive additions for sg–cg (target sg2) and for sg–cg within pattern 1: the SVM without t1, and L2 logistic regression with six and with five variables.
- The main timing-only model with the new folds in three further comparisons: sg vs cg within pattern 1; early vs late controls; sg2 vs early controls.
- Listing of the file headers without interpretation: EEGLAB version, reference, number of independent components and processing history.

### Z2. Same timing pattern

- Z2a (no training): with the saved scores of Y1a, sg participants of pattern 1 against the controls of patterns 1, 2 and 3 separately, and controls of pattern 1 against controls of pattern 2: AUC and CI. A value near 0.5 in the last comparison shows that the main model does not score the two patterns differently. No separate classifier is trained for them.
- Z2b: training from scratch with the participants of pattern 1 only (sg–cg); P; new folds; AUC, CI; N = 1000.
- Z2c (control for the number of participants): the sg participants of Z2b with the same number of controls drawn at random from all 66; 100 draws, `default_rng(20261224)`; P, new folds, 20 repetitions per draw. Median and 2.5th and 97.5th percentiles of the draws; share of draws with an AUC not above that of Z2b.
- Limit: within pattern 1, the recordings of 2021 and 2022 also differ in timing. Z2 examines the coarse difference in patterns only and does not show that the recording conditions were equal.

### Z3. Two waves of controls

- Early wave: controls recorded before 2022-05-01; late wave: all others. No control was recorded in the roughly eight weeks between them.
- Z3a (negative control): early vs late wave; P; new folds; AUC, CI; N = 1000. It asks how well participants of the same group are separated by their recording period alone.
- Z3b (two-sided CTV): source sg (45) and late wave; target sg2 (24) and early wave; P; new folds; 20 repetitions; no permutations. In every outer fold, four AUCs from the scores of the same model: A00 held-out sg vs held-out late controls; A10 all sg2 vs held-out late controls; A01 held-out sg vs all early controls; A11 all sg2 vs all early controls. Means over the 100 folds and the differences A00 − A10, A00 − A01 and A00 − A11. Joint bootstrap with 2000 resamples and multinomial weights for sg, late controls, sg2 and early controls; a fold in which one of the four AUCs cannot be computed is left out for all four.
- In A11 neither group was seen in training, and timing hardly separates the two groups. The early controls belong to pattern 3; they were also part of earlier analyses and are not an independently recruited cohort.

### Z4. Adjusted transfer

- Y4c is repeated with sg2 as the target (original folds, seeds of Y1a). The coefficients are estimated only in the training controls and applied to sg2. S̄, T̄, Δ and intervals. The source scores must agree with the saved scores of Y4c to 1e-10; otherwise the script stops.

### Z5. Participants (no training; saved scores of Y1a and Y3)

- Z5a: each of the 135 participants is left out of the evaluation once; smallest and largest S̄, T̄ and Δ; also for the 24 sg2 participants only. The participants are not removed from the training of the models.
- Z5b: at threshold 0, sensitivity, specificity, balanced accuracy and the mean number of misclassified participants (Y1a), and the share of sg2 participants with a score above 0 (Y3), with 95% CIs from 2000 resamples. The threshold is not changed.
- Z5c, Golden Distance (accuracy, sensitivity, specificity, F1 score; 0 is ideal; threshold 0): sg–cg from Y1a; for sg2, sensitivity from the sg2 scores and specificity from the cg scores of the same repetition, with 24 and 66 participants; difference sg2 − sg and its CI with common cg weights. Reference: the Golden Distance of the metrics expected when every participant is assigned at random with probability one half (45/66).

### Z6. Number of participants

- 24 participants drawn at random from the 45 sg vs the 66 controls; 100 draws, `default_rng(20261225)`; P; new folds; 20 repetitions. Median and 2.5th and 97.5th percentiles; share of draws with an AUC not above that of Z0c.

---

## Block 5. Comparisons Z7, final tables and figures

Written after the results of Z0–Z6 had been seen; descriptive; no new EEG model.

- **Reason.** The table of timing results had no comparison of sg2 with all controls. The transfer row alone (0.52) would have suggested that timing does not separate sg2 from the controls, which is not the case. For Z3b, the effect of exchanging the control wave had been defined for sg only (A00 − A01), not for sg2.
- **Known when this block was written.** All results of Z0–Z6, and the values of Z7 themselves, which had been calculated separately: Z7a 0.145 (0.012 to 0.272); Z7b 0.719 (0.627 to 0.803); Z7c 0.763 and 0.790. Also calculated, not used in the tables: A01 − A11 0.200 (0.085 to 0.318); the timing-only model for sg2 vs cg with the new folds 0.694, with five durations 0.688 and with logistic regression 0.706; sg2 vs late controls 0.856.
- **Z7a.** A10 − A11 from the saved scores of Z3b: sg2 and the models are held fixed, and the late controls are replaced by the early controls. Mean over the 100 folds; CI from the joint bootstrap of Z3b.
- **Z7b.** Timing only, sg2 (24) vs cg (66), with the main timing-only model and the outer folds saved for Y3b; 20 repetitions; AUC and CI; no permutations. The EEG counterpart is the saved AUC of Y3b.
- **Z7c.** Reference value of the Golden Distance for random assignment, also at the class ratio 24/66.
- Permutation p values of the reverse direction (Y3b) are not shown in the tables: with the original folds, 714 of the 100,000 inner folds of these permutations contained a single class, and the intervals include 0.5 anyway. The saved values remain in the result files.
- The 2.5th and 97.5th percentiles of the 100 draws in Z2c and Z6 are not called confidence intervals.

---

## Implementation details and deviations

Block 1

1. Y1e: set A of the long block was computed with the segment, Welch settings and bands of set B and the logarithm of the band power.
2. Y9: the row-wise pipelines use five folds, set through a module constant; the code of 04b was not changed. Shuffled labels follow the common permutation procedure.
3. Y6: median imputation was added at the start of the pipeline in all cells with channel exclusion and in the reference row, whose individual alpha frequency can be missing. The reference row uses the logistic regression of Y6.
4. L2 logistic regression: up to 10,000 iterations, otherwise the defaults of scikit-learn 1.7.1.
5. Y3b: the joint bootstrap of Y3 was applied, because the definition gave no method for its CI.
6. Y4b: standardization of all columns, then feature selection on the EEG columns only. Y4c: residualization, standardization, feature selection, SVC.
7. Y5: rank-biserial r = 2U₁/(n₁n₂) − 1, positive when the first subgroup has higher scores. The bootstrap resampled participants for the Spearman correlations and the two subgroups separately for the rank-biserial correlations.
8. Y7: equal-variance two-sample t; Hedges' g of a cluster from the participant means over its channels; the same seed for all bands and comparisons; Y7c with features that were not adjusted.
9. Bootstrap: indices were drawn within classes and converted to count weights, the same for the 20 repetitions.

Block 4

1. Z0a: "inner fold with a single class" refers to the test part of the inner fold. Consecutive identifiers are neighbours in the alphabetical order of S111.
2. Z1, additions within pattern 1: the saved outer folds of Y1a were restricted to the participants of pattern 1.
3. Z3b: order of the target participants, sg2 and then the early controls.
4. Z5b: the CI of the number of misclassified participants uses the same bootstrap draws as weights.
5. Z5c: true and false positives and negatives of sg2 follow from sensitivity × 24 and specificity × 66; the reference value uses the expected counts.
6. Changes to the code after its first commit: incomplete draws are skipped in the interim summary of Z2c and Z6; the rule that removes identifiers from the processing history in the header listing of Z1 was corrected, because it had also matched part of the EEGLAB version string of one participant. The correction affects the header listing only. More detail (in Turkish) is given in `analysis/Z_sapmalar_v1_2026-12-24.md`.
