# Experiment Log

## 2026-06-20 - Competition Selection

Selected `rogii-wellbore-geology-prediction` as the primary competition.

Reasoning:

- Featured Kaggle competition with a real engineering problem.
- Deadline on 2026-08-05 leaves time for August GitHub and CV polishing.
- RMSE regression target is clear and explainable.
- Data structure supports meaningful validation, feature engineering, and error analysis.

Current blocker:

- Kaggle CLI authentication works, but file download returns 403 until competition rules are accepted in the Kaggle web UI.

Next experiment:

- Download data after accepting rules.
- Inspect well-level file structure.
- Build a naive `TVT_input` interpolation baseline.

## 2026-06-20 - Baseline Design

Implemented a ROGII-specific baseline design:

- Use `TVT_input` as the primary signal.
- Fill hidden evaluation zones with linear interpolation and bidirectional fill.
- Generate Kaggle submission rows in `id,tvt` format.
- Add a local tail-masking validation routine for a first leakage-aware sanity check.

This baseline is intentionally simple. It creates a reproducible lower bound before adding trajectory, Gamma Ray, geology-surface, and typewell correlation features.
