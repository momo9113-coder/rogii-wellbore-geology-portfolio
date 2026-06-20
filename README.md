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
- Kaggle token: not configured yet
- Baseline stack available now: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyterlab`
- Advanced stack to install later if needed: `kaggle`, `xgboost`, `lightgbm`, `catboost`, `optuna`, `shap`, `plotly`

## Recommended Workflow

1. Configure Kaggle API access.
2. Pick one competition using the scoring rubric in `docs/01_competition_selection_zh.md`.
3. Download competition data into `data/raw/<competition-slug>/`.
4. Run a simple baseline from `src/kaggle_portfolio/baseline_tabular.py`.
5. Commit each meaningful improvement with a short experiment note.
6. Polish the final repository and CV story using `docs/03_github_cv_packaging_zh.md`.

## Repository Layout

```text
.
├── COMPETITION.md                 # Current chosen competition profile
├── data/                          # Raw/interim/processed data; ignored by Git
├── docs/                          # Strategy, timeline, and CV packaging
├── models/                        # Local trained model artifacts; ignored by Git
├── notebooks/                     # Exploration and reporting notebooks
├── outputs/                       # Submissions, reports, public artifacts
├── reports/                       # Environment and experiment reports
├── scripts/                       # Setup and helper commands
└── src/kaggle_portfolio/          # Reusable project code
```

## Quick Start After Kaggle Token Is Ready

```powershell
cd C:\Users\w\Desktop\kaggle
python scripts/check_environment.py
python -m pip install -r requirements.txt
python -m pip install -r requirements-advanced.txt
```

To list available competitions after the Kaggle token is configured:

```powershell
python scripts/list_competitions.py --limit 50
```

After choosing a competition:

```powershell
# Example:
# kaggle competitions download -c <competition-slug> -p data/raw/<competition-slug>
# Expand-Archive data/raw/<competition-slug>/<downloaded-file>.zip -DestinationPath data/raw/<competition-slug> -Force

python src/kaggle_portfolio/baseline_tabular.py `
  --data-dir data/raw/<competition-slug> `
  --output outputs/submissions/baseline.csv
```

For the selected ROGII competition:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/download_rogii.ps1
powershell -ExecutionPolicy Bypass -File scripts/run_rogii_baseline.ps1
powershell -ExecutionPolicy Bypass -File scripts/push_rogii_kernel.ps1
```

If the download step returns `403`, open the competition page and accept the rules first:
https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction

ROGII is a notebooks-only competition, so the Kaggle submission must be produced by a Kaggle Notebook. The local CSV is used for validation and format checks; the actual competition submission should come from the pushed kernel output named `submission.csv`.

## Notes

This project intentionally starts with a robust tabular baseline because it is fast, auditable, and easy to explain. If the selected competition is image, NLP, audio, or time-series heavy, add a task-specific pipeline under `src/kaggle_portfolio/` and keep the same documentation and experiment discipline.
