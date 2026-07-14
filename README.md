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
- First public score: 15.883, rank 4041 / 4882 on 2026-07-14
- Immediate target: score <= 9.605 (top 50% threshold on 2026-07-14)
- Baseline stack available now: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyterlab`
- Advanced stack to install later if needed: `xgboost`, `lightgbm`, `catboost`, `optuna`, `shap`, `plotly`

## Recommended Workflow

1. Rebuild validation to mimic missing `TVT_input` intervals at well level.
2. Add geometry, Gamma Ray, and typewell-alignment features.
3. Compare reproducible tabular and signal-alignment baselines.
4. Submit only changes supported by cross-validation.
5. Record every meaningful experiment in `reports/experiments.md`.
6. Freeze the competition solution after the 2026-08-05 deadline and package the repository for applications.

## Repository Layout

```text
.
|-- AGENTS.md                      # Fast handoff for future coding agents
|-- COMPETITION.md                 # Current competition profile and results
|-- data/                          # Raw/interim/processed data; ignored by Git
|-- docs/                          # Strategy, audit, and CV packaging
|-- kaggle_kernel/                 # Notebooks-only competition entry point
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
powershell -ExecutionPolicy Bypass -File scripts/push_rogii_kernel.ps1
```

ROGII is a notebooks-only competition, so the Kaggle submission must be produced by a Kaggle Notebook. The local CSV is used for validation and format checks; the actual competition submission should come from the pushed kernel output named `submission.csv`.

## Notes

This project intentionally starts with a robust tabular baseline because it is fast, auditable, and easy to explain. If the selected competition is image, NLP, audio, or time-series heavy, add a task-specific pipeline under `src/kaggle_portfolio/` and keep the same documentation and experiment discipline.
