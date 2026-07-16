# Project Handoff

Last updated: 2026-07-16.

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
- Baseline kernel: `momo9113/rogii-tvt-input-interpolation-baseline`
- Physics benchmark kernel: `momo9113/rogii-deterministic-particle-filter-v002`, version 1
- Evaluated v003 kernel: `momo9113/rogii-grouped-xgboost-residual-v003`, version 1
- Overlap audit kernel: `momo9113/rogii-formation-contact-overlap-v003`, version 2
- Physics-only benchmark: `momo9113/rogii-multi-seed-particle-blend-v004`, version 1
- Dense spatial benchmark: `momo9113/rogii-dense-spatial-particle-blend-v005`, version 1
- Best kernel: `momo9113/rogii-reliability-gated-spatial-blend-v006`, version 1
- First submission ref: `53875498`
- Current submission ref: `54751434`
- Score/rank on 2026-07-16: 9.927, rank 2739 / 4986 (top 54.9%)
- v003 XGBoost ref `54705694` scored 12.506 and was rejected.
- v003b fallback ref `54706935` scored 12.070, identical to v002.
- v004 fixed local RMSE is 12.8408; nested well-level OOF is 12.9485; Public LB is 11.539.
- v005 fixed local RMSE is 11.5177; five-fold OOF is 11.5993; 579-well holdout is 11.7181; Public LB is 10.375.
- v006 fixed local RMSE is 10.8147; locked five-fold OOF is 10.8834; frozen 579-well holdout is 11.1830; Public LB is 9.927.
- v007 balanced-neighbor KNN improved the one-shot confirmation set by 0.0674 and full blend OOF by 0.0480, failed both pre-registered 0.35 thresholds, and was not submitted.
- Modeling is frozen at v006; near-term work is reproducibility, evidence, and application-ready packaging.
- Git branch: `main`
- Git remote: `https://github.com/momo9113-coder/rogii-wellbore-geology-portfolio.git`

## Local Tooling

- Run Kaggle as `python -m kaggle`; `kaggle.exe` is not on PATH.
- Python: 3.14.3
- Confirmed modeling packages: NumPy, pandas, SciPy, Numba 0.66.0, and XGBoost 3.3.0.
- LightGBM, CatBoost, Optuna, SHAP, and Plotly are not currently installed in the active Python 3.14 environment.
- XGBoost has a CUDA 12.9 build; verify actual GPU execution per pipeline.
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
python src/kaggle_portfolio/rogii_alignment.py --mode validate
python src/kaggle_portfolio/rogii_residual.py --mode validate
python src/kaggle_portfolio/rogii_multiseed.py --mode validate
python src/kaggle_portfolio/rogii_spatial_blend.py --mode validate
python src/kaggle_portfolio/rogii_spatial_gate.py --mode validate
python scripts/experiment_rogii_v007_balanced.py --mode audit
python -m kaggle kernels status momo9113/rogii-reliability-gated-spatial-blend-v006
git status --short
```

## Working Rule

Prioritize validation quality, per-well error analysis, and reproducibility over submission volume. v003 showed that a 3.4% grouped-OOF gain can regress on the hidden leaderboard distribution. v004 addressed within-well robustness; v005 added cross-well formation evidence; v006 added a five-feature well-level gate under the same fixed 194/579 discovery-holdout split. v007 then tested a separately pre-registered balanced-neighbor signal and stopped after its one-shot confirmation gain missed both effect-size thresholds. Do not tune v006 or v007 against opened validation results, and do not submit v007. Treat v006 as final, document each material experiment in `reports/experiments.md`, and commit coherent milestones only.
