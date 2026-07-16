# Kaggle Competition Portfolio Project

This repository turns a Kaggle competition into a reproducible portfolio project for MSc applications in engineering, data science, AI, or related STEM programs.

## Project Goal

By September 2026, this project should show:

- a clearly selected Kaggle problem with a measurable leaderboard metric;
- a reproducible baseline and improvement history;
- documented feature engineering, model selection, validation, and error analysis;
- clean code that can be reviewed by admissions committees or interviewers;
- a concise CV-ready project story with evidence, not only a notebook screenshot.

## Current Status

- Workspace: `C:\Users\w\Desktop\kaggle`
- Local GPU detected: NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM
- Local Python detected: Python 3.14.3
- Kaggle CLI: installed as a Python module (`python -m kaggle`)
- Kaggle authentication: configured and verified
- Selected competition: ROGII Wellbore Geology Prediction
- v001 interpolation baseline: Public LB 15.883, rank 4041 / 4882
- v002 deterministic particle-filter ensemble: Public LB 12.070, rank 3188 / 4930 on 2026-07-15
- v002 local full-well RMSE: 13.3166 over 3,783,989 hidden-interval rows from all 773 training wells
- v003 grouped XGBoost residual: local OOF 12.8653 but Public LB 12.506; rejected after transfer regression
- v003b matched-contact override with particle fallback: Public LB 12.070; confirms hidden scoring wells do not share the visible overlap
- v004 regularized multi-seed particle blend: fixed local RMSE 12.8408, nested well-level OOF 12.9485, and Public LB 11.539
- v005 dense cross-well formation blend: fixed local RMSE 11.5177, five-fold OOF 11.5993, 579-well holdout 11.7181, and Public LB 10.375
- v006 reliability-gated spatial blend: fixed local RMSE 10.8147, locked five-fold OOF 10.8834, frozen 579-well holdout 11.1830, and Public LB 9.927
- v007 well-balanced spatial neighbors: pre-registered negative result; confirmation gain 0.0674 and full blend-OOF gain 0.0480 versus required 0.35; not submitted
- Current rank: 2739 / 4986 (top 54.9%) on 2026-07-16
- Modeling decision: retain v006 as the final competition model and finish the application-ready reproducibility package
- Confirmed advanced stack: CUDA-enabled `xgboost 3.3.0` and `numba 0.66.0`; LightGBM, CatBoost, Optuna, SHAP, and Plotly are not currently installed

![ROGII v006 results](reports/figures/rogii_v006_results.png)

## Recommended Workflow

1. Validate on the real hidden `TVT_input` intervals of all training wells.
2. Compare flat, constrained beam-search, and physics-informed particle-filter signals.
3. Analyze per-well failures before adding grouped residual learning and spatial features.
4. Submit only changes supported by full-well validation.
5. Record every meaningful experiment and public-method source.
6. Freeze the solution after the 2026-08-05 deadline and package the repository for applications.

## Repository Layout

```text
.
|-- AGENTS.md                      # Fast handoff for future coding agents
|-- COMPETITION.md                 # Current competition profile and results
|-- data/                          # Raw/interim/processed data; ignored by Git
|-- docs/                          # Strategy, audit, and CV packaging
|-- kaggle_kernel/                 # v001 notebooks-only baseline
|-- kaggle_kernel_particle/        # v002 self-contained particle-filter kernel
|-- kaggle_kernel_residual/        # v003 grouped XGBoost kernel
|-- kaggle_kernel_contact/         # overlap audit with particle fallback
|-- kaggle_kernel_multiseed/       # v004 deterministic multi-seed inference kernel
|-- kaggle_kernel_spatial/         # v005 dense cross-well formation kernel
|-- kaggle_kernel_spatial_gate/    # v006 reliability-gated spatial kernel
|-- models/                        # Local model artifacts; ignored by Git
|-- outputs/                       # Submissions and public artifacts
|-- reports/                       # Environment and experiment reports
|-- scripts/                       # Setup and helper commands
`-- src/kaggle_portfolio/          # Reusable project code
```

## Quick Start

```powershell
cd C:\Users\w\Desktop\kaggle
python scripts/check_environment.py
python -m kaggle competitions submissions -c rogii-wellbore-geology-prediction
```

To refresh the available competition list:

```powershell
python scripts/list_competitions.py --limit 50
```

For the selected ROGII competition:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_rogii.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_baseline.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_alignment.ps1 -Mode validate
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_residual.ps1 -Mode validate
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_multiseed.ps1 -Mode validate
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_spatial_blend.ps1 -Mode validate
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_spatial_gate.ps1 -Mode validate
powershell -ExecutionPolicy Bypass -File scripts/push_rogii_particle_kernel.ps1
powershell -ExecutionPolicy Bypass -File scripts/push_rogii_spatial_gate_kernel.ps1
```

The leakage-controlled v006 selection protocol can be rebuilt from raw data with:

```powershell
python scripts/build_rogii_v005_gram_cache.py
python scripts/experiment_rogii_v006_features.py --partition discovery
python scripts/experiment_rogii_v006_discovery.py
python scripts/experiment_rogii_v006_features.py --partition holdout --output data/interim/rogii_v006_holdout_features.csv
python scripts/experiment_rogii_v006_holdout.py
python scripts/plot_rogii_results.py
```

The pre-registered v007 negative experiment can be reproduced with:

```powershell
python scripts/experiment_rogii_v007_balanced.py --mode cache --partition development
python scripts/experiment_rogii_v007_balanced.py --mode select
python scripts/experiment_rogii_v007_balanced.py --mode cache --partition confirmation
python scripts/experiment_rogii_v007_balanced.py --mode audit
```

The v007 selection workflow must not read the confirmation partition until `--mode select` has frozen the development-only weights. v007 failed its predeclared effect-size thresholds, so it has no deployment Kernel or Kaggle submission.

ROGII is a notebooks-only competition, so the Kaggle submission must be produced by a Kaggle Notebook. The local CSV is used for validation and format checks; the actual competition submission should come from the pushed kernel output named `submission.csv`.

## Notes

Beam search and particle filtering are established methods derived from clearly cited public ROGII references; they are not claimed as novel algorithms. The portfolio contribution is the reproducible implementation, full-well validation, deterministic kernel packaging, ablation evidence, and subsequent error-driven modeling work.
