# ROGII Wellbore Geology Prediction

Selected on: 2026-06-20

## Basic Info

- Competition name: ROGII Wellbore Geology Prediction
- Kaggle URL: https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction
- Competition slug: `rogii-wellbore-geology-prediction`
- Domain: engineering ML / geoscience / structured sequence regression
- Deadline: 2026-08-05 23:59 UTC
- Entry deadline: 2026-07-29 23:59 UTC
- Evaluation metric: RMSE
- Target column: `tvt`
- Submission format: `id,tvt`
- Status: active; rules accepted, data downloaded, v001 through v007 evaluated; v006 frozen as the final model

## Fit For MSc Application

- Technical concepts demonstrated: sequence/tabular regression, validation design, feature engineering, model comparison, error analysis, uncertainty discussion.
- Engineering concepts demonstrated: well trajectory interpretation, geological reference-log correlation, physically meaningful prediction under partial observation.
- Domain relevance to intended programs: suitable for data science, AI, industrial engineering, petroleum/geological engineering, and broader engineering analytics programs.
- Why this competition is feasible before September 2026: final deadline is 2026-08-05, leaving most of August for repository polishing, CV packaging, and interview preparation.
- Portfolio story in one sentence: Built a reproducible machine learning pipeline to predict geological position along horizontal wells from drilling and reference-log data, emphasizing validation rigor, physical plausibility, and explainable engineering decisions.

## Baseline Plan

- Data files:
  - `train/{WELLNAME}__horizontal_well.csv`
  - `train/{WELLNAME}__typewell.csv`
  - `train/{WELLNAME}.png`
  - `test/{WELLNAME}__horizontal_well.csv`
  - `test/{WELLNAME}__typewell.csv`
  - `sample_submission.csv`
- Target column: `TVT` in train, submitted as lowercase `tvt`
- ID column: `id`, formatted as `{WELLNAME}_{row_index}`
- Metric implementation: RMSE
- First baseline model:
  - Start with `TVT_input` interpolation and nearby trajectory/log features.
  - Add well-level grouped validation.
  - Progress to gradient boosting once data structure is inspected.
- First deliverable completed: 2026-06-20.
- Current public score: 9.927.
- Current public rank: 2739 / 4986 (top 54.9%) as of 2026-07-16.
- Reference threshold: 9.533 was the top-50% cutoff as of 2026-07-16.
- Final modeling decision: keep v006; v007 failed both pre-registered 0.35 RMSE effect-size checks and was not submitted.

## Improvement Log

| Date | Version | Change | Local CV | Public LB | Notes |
| --- | --- | --- | --- | --- | --- |
| 2026-06-20 | v0 | Project scaffold | - | - | Waiting for Kaggle API token and competition choice |
| 2026-06-20 | v1 | Selected ROGII as primary competition | - | - | Data download blocked until competition rules are accepted on Kaggle |
| 2026-06-20 | v2 | `TVT_input` interpolation baseline | 19.1005 | 15.883 | Kaggle submission ref 53875498 |
| 2026-07-14 | audit | Re-evaluated competition choice | - | rank 4041 / 4882 | Keep ROGII; require a top-50% checkpoint by 2026-07-21 |
| 2026-07-15 | beam ablation | Seven constrained beam variants and ensembles | 15.7747 | not submitted | Only 0.85% better than flat; insufficient evidence to submit |
| 2026-07-15 | v002 | Deterministic surface/trajectory particle-filter ensemble | 13.3166 | 12.070 | Rank 3188 / 4930; submission ref 54702522 |
| 2026-07-15 | v003 | Grouped XGBoost residual over `pf_all_mean` | 12.8653 | 12.506 | Local improvement did not transfer; rejected; submission ref 54705694 |
| 2026-07-15 | overlap audit | Formation contact without fallback | overlap-only 0.0069 | no score | Hidden notebook rerun had different wells and failed; submission ref 54706668 |
| 2026-07-15 | v003b | Matched contact override with particle fallback | - | 12.070 | Same as v002, confirming hidden scoring used fallback; submission ref 54706935 |
| 2026-07-15 | v004 | Likelihood-ranked 8-seed particle paths with regularized convex blend | 12.8408 fixed / 12.9485 nested OOF | 11.539 | New best; rank 3105 / 4937; submission ref 54710525 |
| 2026-07-15 | v005 | Dense cross-well formation surfaces blended with v004 | 11.5177 fixed / 11.5993 OOF / 11.7181 holdout | 10.375 | New best; rank 2903 / 4941; submission ref 54714127 |
| 2026-07-16 | v006 | Five-feature well-level reliability gate over the fixed v004/v005 trajectory | 10.8147 fixed / 10.8834 OOF / 11.1830 holdout | 9.927 | New best; rank 2739 / 4986; submission ref 54751434 |
| 2026-07-16 | v007 | One-sample-per-neighbor-well balanced spatial KNN blended into fixed v006 | +0.0349 development OOF / +0.0674 confirmation / +0.0480 full blend OOF | not submitted | Pre-registered negative result; stable across folds but below both 0.35 promotion thresholds |
