# Project Handoff

Last updated: 2026-07-14.

## Scope

This repository is the Kaggle portfolio project. Do not turn it into a general portfolio monorepo. Other GitHub portfolio projects belong in separate workspaces and conversations.

## Read First

1. `README.md`
2. `COMPETITION.md`
3. `docs/07_competition_reaudit_2026-07-14_zh.md`
4. `reports/experiments.md`
5. `reports/environment_snapshot.json`

## Current State

- Competition: `rogii-wellbore-geology-prediction`
- Deadline: 2026-08-05 23:59 UTC
- Metric: RMSE, lower is better
- Submission mode: Kaggle Notebook only
- Kaggle kernel: `momo9113/rogii-tvt-input-interpolation-baseline`
- First submission ref: `53875498`
- Score/rank on 2026-07-14: 15.883, rank 4041 / 4882
- Near-term target: <= 9.605 (top 50% threshold on 2026-07-14)
- Git branch: `master`
- Git remote: not configured as of 2026-07-14

## Local Tooling

- Run Kaggle as `python -m kaggle`; `kaggle.exe` is not on PATH.
- Python: 3.14.3
- Core packages already installed: numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, JupyterLab
- GPU: RTX 5060 Laptop GPU, 8 GB
- Installed PyTorch is CPU-only; do not assume CUDA works.
- Git is configured locally/globally. Do not overwrite identity settings.
- GitHub CLI, Conda, uv, and the VS Code `code` command are not available.

## Data And Secrets

- Raw data is under `data/raw/rogii-wellbore-geology-prediction/` and is ignored by Git.
- Kaggle authentication is already configured under the user profile.
- Never print, copy, or commit Kaggle tokens.
- Do not commit raw competition data or large model artifacts.

## Useful Commands

```powershell
cd C:\Users\w\Desktop\kaggle
python scripts/check_environment.py
python -m kaggle competitions submissions -c rogii-wellbore-geology-prediction
python src/kaggle_portfolio/rogii_baseline.py
python -m kaggle kernels status momo9113/rogii-tvt-input-interpolation-baseline
git status --short
```

## Working Rule

Prioritize validation quality, per-well error analysis, and reproducibility over submission volume. Record each material experiment in `reports/experiments.md` and commit coherent milestones only.
