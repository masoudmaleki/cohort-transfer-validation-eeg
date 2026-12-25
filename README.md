# Cohort-transfer validation (CTV) of resting-state EEG classification

Python code, time-stamped analysis definitions and result files for cohort-transfer validation of resting-state EEG classification, applied to an open dataset of juvenile offenders and controls (OpenNeuro ds006923).

## Overview

Machine-learning studies of electroencephalography (EEG) usually validate a model on people who were recorded together with its training data. This cannot show whether a separation holds in another cohort. Cohort-transfer validation (CTV) adds this test to subject-wise nested cross-validation. In every outer fold, the model trained on a source cohort and the controls scores the held-out source participants and all participants of a second cohort that never entered training, both against the same held-out controls. CTV reports the mean source AUC, the mean transfer AUC and their difference, the transfer gap, with intervals from a joint participant bootstrap.

The gap contains every difference between the two cohorts, including differences in how they were recorded. This repository therefore also contains a companion model that uses only the timing of the recording blocks and no EEG, and a two-sided variant in which a whole recording wave of controls is kept out of training as well.

## Key results

1. **Within the source cohort**, EEG separated 45 offenders (`sg`) from 66 controls (`cg`) with an AUC of 0.77 (95% CI 0.69–0.83). At the fixed threshold, sensitivity was 0.46 and specificity 0.86.
2. **In the second offender cohort** (`sg2`, 24 participants), the AUC declined by 0.18 (0.07–0.30) to 0.59 (0.47–0.70). It is uncertain whether any discrimination above chance remained.
3. **Recording timing alone**, without any EEG, separated `sg` from `cg` with an AUC of 0.92 (0.87–0.96), and this model did not transfer to `sg2` (0.52, 0.40–0.63). The two groups were recorded in different periods.

The separation could therefore not be shown to be specific to offending. Sources: `analysis/Y1_sonuc_v1_2026-12-04.csv`, `analysis/Y3_sonuc_v1_2026-12-04.csv` and `analysis/Z1_sonuc_v1_2026-12-24.csv`.

## Data

Polo A, León-Becerra E, Pino M, Viloria-Porto J. Dataset of Electroencephalograms of Juvenile Offenders. OpenNeuro ds006923, version 1.0.0, CC0, https://doi.org/10.18112/openneuro.ds006923.v1.0.0.

The dataset is not distributed here. The scripts expect it, unchanged, in a folder named `v1.0.0/` at the root of the repository. It can be downloaded with [openneuro-py](https://github.com/hoechenberger/openneuro-py):

```
pip install openneuro-py
openneuro-py download --dataset ds006923 --tag 1.0.0 --target-dir v1.0.0
```

The analyses used the NEMAR mirror of the dataset (https://doi.org/10.82901/nemar.on006923). Its 3034 files were compared by size and SHA-256 with the OpenNeuro release; the result is in `analysis/11_integrity_v1_2026-10-03_results.csv`.

## Requirements

Python 3.13 and the packages in `requirements.txt`, pinned to the versions used for the results:

```
git clone https://github.com/masoudmaleki/cohort-transfer-validation-eeg.git
cd cohort-transfer-validation-eeg
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Repository layout

| Path | Contents |
|---|---|
| `analysis/` | Scripts and saved results (features, scores, folds, permutation records, result tables) |
| `analysis_definitions/` | English translation of the time-stamped analysis definitions, implementation details and the list of commits |
| `exploratory_analyses/` | Results of the exploratory analyses that preceded the main analyses |
| `outputs/tables/`, `outputs/figures/` | Tables (LaTeX, CSV) and figures (PDF, PNG) generated from the saved results |
| `MANIFEST.csv` | Size and SHA-256 of every file |
| `PROVENANCE.md` | How the repository was prepared |

In `analysis/`, the prefix `Y` marks the main analyses, `Z` the sensitivity analyses, and `01`–`11` the earlier steps whose functions or outputs they use (data audit, feature extraction, audit of the precomputed features, integrity check). `metrics_gd.py` computes the Golden Distance (https://doi.org/10.1007/s40998-025-00870-x).

## Reproducing the results

### (a) Tables and figures from the saved results

This takes one to two minutes and trains no model. Two files of the dataset are needed: `v1.0.0/participants.tsv` and, for Figure 4 only, `v1.0.0/sub-1005sg/eeg/sub-1005sg_task-restingstate_desc-preprocessed_eeg.set` (channel positions).

```
python analysis/Y_ozet_ek_v1_2026-12-05.py
python analysis/Z_tablolar_v2_2026-12-25.py
python analysis/Z_sekiller_v2_2026-12-25.py
```

With the pinned package versions, the tables are reproduced byte for byte. The figures use Arial if it is installed and Liberation Sans or DejaVu Sans otherwise.

| Output | Main sources in `analysis/` |
|---|---|
| Table 1, characteristics | `Tablo1_S135`, `Z1_zamanlama_v2` |
| Table 2 and Figure A1, subject-wise classification | `Y1_sonuc`, `Y2_sonuc`, `Y4_sonuc`, `Y5b_altkume`, `Y8_sonuc` |
| Table 3, recording timing | `Z_gercek_ckpt`, `Y_gercek_ckpt`, `Z7_ek_sonuc` |
| Table 4 and Figure 3, cohort transfer and validation levels | `Y3_sonuc`, `Y3_katlar`, `Z_gercek_ckpt`, `Z7_ek_sonuc`, `Y10_seviye` |
| Table 5, spatial resolution | `Y6_sonuc` |
| Table A1, robustness | `Z_gercek_ckpt`, `Z_altorneklem_ckpt`, `Z0b_perm_ckpt` |
| Table A2 and Figure 2, model scores within cohorts and over time | `Y5_grup_ici`, `Z1_zamanlama_v2` |
| Table A3, validation levels and leakage | `Y10_seviye`, `Y9_sonuc`, `Y9_P_karsilastirma`, `Y1a_perm_ckpt` |
| Table A4 and Figure 4, topography | `Y7_topografi` |

### (b) Full pipeline from the recordings

All commands are run from the root of the repository with the dataset in `v1.0.0/`. Run times refer to 15 worker processes on a laptop computer with 16 logical cores.

| Step | Command (`python analysis/…`) | Purpose | Time |
|---|---|---|---|
| 1 | `01_data_audit_v2_2026-10-01.py` | recording metadata and event markers | minutes |
| 2 | `02_features_v2_2026-10-01.py --workers 8`, then `02_features_v3_roi_2026-10-01.py` | spectra, muscle index, channel exclusion, region-of-interest features | minutes |
| 3 | `04a_excel_audit_v1_2026-10-01.py`, then `04b_leakage_v1_2026-10-01.py --jobs 15` | audit of the precomputed features; leakage cells | minutes |
| 4 | `07_amplitude_decomp_v1_2026-10-02.py --jobs 15`, `07de_transfer_longblock_v1_2026-10-02.py`, `07f_longblock_transfer_v1_2026-10-02.py` | epoch and long-block features, reference values for the method check | about 1 h |
| 5 | `11_integrity_v1_2026-10-03.py` (optional) | comparison of the dataset with the file manifest | minutes |
| 6 | `YF_ozellik_v1_2026-12-04.py` | features of the main analyses and their verification | 1 min |
| 7 | `Y_calistir_v1_2026-12-04.py --stage real`, then `--stage perm` | main analyses; permutations | 4 min; 11 h |
| 8 | `Y9_sizinti_v1_2026-12-04.py --stage real`, then `--stage perm` | leakage with the precomputed features | 8 min |
| 9 | `Y5_grup_ici_v1_2026-12-04.py`, `Y7_topografi_v1_2026-12-04.py` | associations within groups; topography | 1 min |
| 10 | `Y_rapor_v1_2026-12-04.py --mode final`, `Y_ek_v1_2026-12-05.py` | result files | 1 min |
| 11 | `Y10_seviye_v1_2026-12-05.py --stage run`, then `--stage report` | segment-level split | 2 min |
| 12 | `Z_zamanlama_v1_2026-12-24.py` | recording timing and file headers | minutes |
| 13 | `Z_calistir_v1_2026-12-24.py --stage katlama`, `--stage gercek`, `--stage altorneklem`, `--stage perm` | sensitivity analyses; permutations | 15 min; 3 min; 20 min; 6 h |
| 14 | `Z_rapor_v1_2026-12-24.py --mode final`, `Z_ek_v1_2026-12-25.py` | result files of the sensitivity analyses | 2 min |
| 15 | the commands of (a) | tables and figures | 1 min |

Every repetition and permutation has its own seed, so the number of worker processes does not change the results. The long steps save each finished repetition or permutation and skip it when they are started again. Because the saved records are part of the repository, a step finds its work already done; to recompute it, delete its record and result files in a copy of the repository first. `Z_sinama_v1_2026-12-24.py` tests the functions of the sensitivity analyses with synthetic data. The scripts also write logs and reports in Turkish, which are not included here.

## Using the CTV functions

`ctv` in `analysis/Y_ctv_v1_2026-12-04.py` returns the scores of every outer fold, and `joint_transfer` in `analysis/Y_rapor_v1_2026-12-04.py` turns them into the CTV quantities with their intervals:

```
ctv(X, y, groups, seed, kind="svc", Xt=None, gt=None) -> list of folds
```

- `X` (rows × features) and `y` (1 = case, 0 = control) are the rows of the source cohort and the controls; `groups` gives the participant index of each row (0…n−1). Several rows per participant are allowed.
- `Xt` and `gt` are the rows and participant indices (0…m−1) of the second cohort. With `Xt=None`, only the source participants are scored.
- `seed` fixes the folds. `kind="svc"` is the main pipeline: standardization, selection of k ∈ {10, 50, 100, 500} features and an SVM with C ∈ {0.1, 1, 10}, tuned in the inner loop.
- Each fold holds the held-out source participants and their scores (`src`, `s_src`), the participants of the second cohort and their scores (`tgt`, `s_tgt`) and the selected hyperparameters (`best`).

Example with synthetic data (about a minute, no dataset needed):

```python
import importlib, sys
sys.path.insert(0, "analysis")
import numpy as np
YC = importlib.import_module("Y_ctv_v1_2026-12-04")      # ctv
YR = importlib.import_module("Y_rapor_v1_2026-12-04")    # joint_transfer

rng = np.random.default_rng(0)
n_neg, n_pos, n_tgt, n_seg, p = 40, 30, 20, 4, 60        # controls, source cases, second cohort, rows per participant, features
effect = np.zeros(p); effect[:6] = 1.0
y_subj = np.r_[np.zeros(n_neg, int), np.ones(n_pos, int)]
mu = rng.normal(size=(n_neg + n_pos, p)) + y_subj[:, None] * effect
X = np.repeat(mu, n_seg, axis=0) + rng.normal(scale=0.5, size=(len(mu) * n_seg, p))
y = np.repeat(y_subj, n_seg)
g = np.repeat(np.arange(len(mu)), n_seg)
mu_t = rng.normal(size=(n_tgt, p)) + 0.4 * effect         # second cohort with a weaker effect
Xt = np.repeat(mu_t, n_seg, axis=0) + rng.normal(scale=0.5, size=(n_tgt * n_seg, p))
gt = np.repeat(np.arange(n_tgt), n_seg)

folds = {r: YC.ctv(X, y, g, seed=20261001 + r, kind="svc", Xt=Xt, gt=gt) for r in range(20)}
res, S_k, T_k = YR.joint_transfer(dict(y_subj=y_subj, tids=list(range(n_tgt))), folds, final=False, fam=None)
for name, key, ci in [("source AUC", "S_bar", "S"), ("transfer AUC", "T_bar", "T"), ("transfer gap", "Delta", "D")]:
    print(f"{name:13s} {res[key]:.3f}  (95% CI {res[ci + '_lo']:.3f} to {res[ci + '_hi']:.3f})")
```

Output:

```
source AUC    0.934  (95% CI 0.885 to 0.976)
transfer AUC  0.708  (95% CI 0.585 to 0.828)
transfer gap  0.226  (95% CI 0.101 to 0.353)
```

## File names

File names and code comments are in Turkish. sonuc = results, katlar = folds, skorlar = scores, ckpt = saved records of finished runs, calistir = run, gercek = observed run, altorneklem = random subsamples, ozellik = features, grup_ici = within groups, topografi = topography, kumeler = clusters, sizinti = leakage, seviye = validation level, zamanlama = timing, kisiler = participants, basliklar = file headers, katlama = assignment to folds, altkume = subsets, ic_ice = nested, tekrar = repetition, hiperparametre = hyperparameters, sinama = test, rapor = report, ek = supplementary, ozet = summary, sapmalar = implementation details, tablolar = tables, sekiller = figures.

## Use of AI

The analysis code was written with an AI coding agent (Claude Code, Anthropic; models Claude Opus 5.5 and 5.6) under the direction of the authors, who reviewed and approved every analysis, decision rule and interpretation.

## Intended use

The results describe group differences under research conditions and do not support any use of EEG to classify individuals as offenders.

## Citation, license and contact

Please cite this repository with the metadata in `CITATION.cff` ("Cite this repository" on GitHub). The code is released under the MIT License; the dataset is released under CC0 by its authors. Contact: Negin Melek (negin.melek@gumushane.edu.tr).
