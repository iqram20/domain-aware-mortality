# Responsible Domain-Aware Hybrid Framework for Postoperative Mortality Prediction

Research implementation accompanying the manuscript **A Responsible Domain-Aware Hybrid Framework for Interpretable Prediction of Postoperative Mortality Using Multimodal Perioperative Data** (Iqram Hussain and Jahowa Islam, manuscript in preparation/submission).

## Overview

The framework estimates 30-day postoperative mortality using preoperative and intraoperative electronic health records (EHRs). It combines a uniformly fused Domain-Aware Residual Network (Uniform DARN) with XGBoost, using development out-of-fold (OOF) predictions for calibration, blend optimization and operating-threshold selection.

Eight domains are represented: demographics, diagnoses, durations, interactions, intraoperative physiology, medications, preoperative laboratories and procedures. Uniform DARN uses independent domain encoders and fixed statistical fusion (mean, standard deviation, maximum and root-mean-square), not learned attention weights.

## Study design and manuscript results

The corrected INSPIRE cohort excludes ASA physical status 6 organ-donor encounters. The manuscript reports:

| Cohort | Encounters | Deaths |
|---|---:|---:|
| Overall | 99,834 | 235 |
| Development | 79,867 | 188 |
| Locked holdout | 19,967 | 47 |

Five-fold cross-fitting within development uses fold-training-only preprocessing, variance filtering and supervised feature selection. The components are trained in parallel, calibrated and blended using development predictions; the final blend is calibrated before locked-holdout evaluation.

| Hybrid blend holdout metric | Manuscript value |
|---|---:|
| AUROC | 0.9746 |
| AUPRC | 0.2959 |
| Brier score | 0.001959 |
| Development-defined threshold | 0.003909 |
| Sensitivity | 91.5% |
| Specificity | 94.1% |
| Positive predictive value | 3.53% |
| Encounters flagged | 6.10% |
| Deaths detected | 43/47 |

These are manuscript-reported internal-validation results, not an independent rerun of the code. The small event count limits subgroup precision; external validation is required.

## Repository structure

- [src/](src/): temporal-safe dataset construction and strict-OOF model training/evaluation.
- [figures/](figures/): analysis and plotting scripts.
- [tables/](tables/): cohort table generation.
- [analysis/](analysis/): supplementary analyses, publication-package builders and integrity checks.

Start with [dataset construction](src/build_temporal_safe_mortality_dataset.py), followed by the [strict-OOF modeling pipeline](src/Mortality_DARN_full_pipe_v6_temporal_safe_strict_oof.py). Inspect script arguments and configure local dataset/run paths before execution. The repository does not currently provide a pinned environment manifest.

## Interpretability and Responsible AI

- Direct GradientSHAP for Uniform DARN and TreeSHAP for XGBoost.
- Feature- and domain-level attribution, correlation and clustering.
- Fitted-model domain masking and full leave-one-domain-out retraining, which answer different questions.
- Discrimination, calibration, clinical alert burden, error analysis and exploratory subgroup auditing.

Attributions describe component behavior, not causal effects. Subgroup audits do not establish fairness or clinical safety.

## Supplementary materials for the current manuscript

| Item | Description |
|---|---|
| Figure S1 | Error patterns and clinical operating characteristics of the primary hybrid model |
| Figure S2 | Exploratory subgroup specificity and positive predictive value |
| Figure S3 | Tail-focused calibration |
| Figure S4 | Descriptive eye/ear diagnosis sensitivity analysis |
| Supplementary Data S1 | Complete fold-specific list of variance-filtered-out transformed features |

The current manuscript uses four supplementary figures. Existing publication-package scripts may retain older figure numbering or additional analyses; reconcile their output with the current captions rather than assuming numbering is interchangeable.

### Supplementary Data S1

The training pipeline already exports `variance_filtered_out_features_all_folds.csv` in the completed run directory (columns: `fold`, `feature`, `variance`, `retained`). The full audit is saved as `variance_filter_all_folds.csv`, with per-fold audits named `variance_filter_features.csv`.

Use the actual completed run corresponding to the manuscript, not a different run. For the reported 2,661 transformed features per fold and retained counts of 1,298, 1,304, 1,299, 1,304 and 1,301, the expected excluded counts are 1,363, 1,357, 1,362, 1,357 and 1,360 (6,799 rows total). Check these against the saved audit before submission.

```bash
RUN_DIR=/path/to/verified/manuscript/run
cp "$RUN_DIR/variance_filtered_out_features_all_folds.csv" Supplementary_Data_S1.csv
```

This is a feature-level audit, not a patient-level dataset. The actual CSV and final supplementary figure document are not included in this repository at this update.

## Data availability

INSPIRE v1.3: https://physionet.org/content/inspire/1.3/

Obtain the source data directly from PhysioNet under its applicable data-use terms. Do not redistribute patient-level records.

## Intended use

Research evaluation of risk stratification at the end of surgery or in the immediate postoperative period. The model may identify encounters warranting additional clinician review or enhanced surveillance, but is not intended to replace clinical judgment or autonomously determine treatment, surgical cancellation or ICU allocation. External validation and prospective evaluation are necessary before clinical implementation.

## Citation

Hussain I, Islam J. *A Responsible Domain-Aware Hybrid Framework for Interpretable Prediction of Postoperative Mortality Using Multimodal Perioperative Data.* Manuscript; publication details pending.

## Authors

- **Iqram Hussain** — Department of Anesthesiology, Weill Cornell Medicine, Cornell University, New York, USA.
- **Jahowa Islam** — Department of Science, Borough of Manhattan Community College, The City University of New York, New York, USA.

## Reuse

No explicit repository license was present in the inspected repository tree. INSPIRE remains subject to its own data-use terms.
