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

## 2026-06-20 - First Local Baseline Run

Downloaded and inspected ROGII data after accepting competition rules.

Data observations:

- The local public test folder contains 3 example wells.
- `sample_submission.csv` has 14,151 rows.
- Train horizontal well files include `MD`, `X`, `Y`, `Z`, geological surface columns, `TVT`, `GR`, and `TVT_input`.
- Test horizontal well files include `MD`, `X`, `Y`, `Z`, `GR`, and `TVT_input`.
- `TVT_input` has large missing regions, matching the evaluation-zone setup.

Baseline result:

- Method: linear interpolation over `TVT_input`.
- Local tail-mask RMSE: 19.1005.
- Validation points: 1,018,140.
- Generated submission rows: 14,151.
- Missing IDs filled: 0.

Submission note:

- Direct CSV upload is not accepted because this is a notebooks-only competition.
- Added a Kaggle script kernel under `kaggle_kernel/` to generate `/kaggle/working/submission.csv`.
- Kaggle kernel v3 completed successfully.
- Official submission reference: `53875498`.
- Final status: complete.
- Public score: 15.883.
- Public rank on 2026-07-14: 4041 / 4882.

## 2026-07-14 - Competition Direction Re-audit

Decision: keep ROGII as the primary Kaggle project.

Evidence:

- The competition is Featured and presents a real engineering/signal-alignment problem.
- The project already has authenticated data access, local data, a working Kaggle kernel, and one scored submission.
- Current thresholds are 9.605 for top 50%, 7.568 for top 30%, and 7.243 for top 20%.
- Public discussions indicate that both tabular models and non-tabular alignment methods can reach scores near 7, so material improvement is feasible within the remaining time.
- Replacing the project with a Playground competition would improve short-term ranking odds but weaken differentiation for an engineering MSc portfolio.

Risk control:

- By 2026-07-21, require either a credible CV <= 9.5 or Public LB <= 9.605.
- If that checkpoint fails, stop leaderboard chasing and package ROGII as a rigorous engineering case study rather than starting another large competition.

## 2026-07-15 - Beam Search Ablation

Implemented a self-contained constrained GR-to-typewell beam-search family after auditing the public methods listed in `docs/08_public_method_sources.md`.

Full-well validation on the actual hidden `TVT_input` intervals of all 773 training wells:

- Evaluation rows: 3,783,989.
- Flat last-known-TVT baseline RMSE: 15.9099.
- Best beam ensemble RMSE: 15.7747.
- Relative improvement over flat: 0.85%.

Decision: do not submit the beam-only candidate because the gain is too small to distinguish from leaderboard transfer noise.

## 2026-07-15 - Deterministic Particle Filtering

Added two physics-informed state estimators with fixed random seeds:

- Surface-state filter tracks `TVT + Z` and updates particle weights from typewell GR likelihood.
- Trajectory-state filter tracks TVT velocity with a learned relationship to well-path `dZ/dMD`.
- The selected candidate, `pf_all_mean`, averages tight surface, wide surface, and trajectory estimates to reduce wrong-branch failures.

Full-well validation on all 773 training wells:

- Flat baseline pooled RMSE: 15.9099.
- Beam ensemble pooled RMSE: 15.7747.
- `pf_all_mean` pooled RMSE: 13.3166.
- `pf_all_mean` median per-well RMSE: 8.5682.
- `pf_all_mean` P90 per-well RMSE: 20.0421.
- Relative pooled-RMSE improvement over flat: 16.3%.
- Runtime: 167.8 seconds for 3,783,989 validation rows on the local machine.

Decision: promote `pf_all_mean` to the v002 notebook-only submission. The method is a reproducible public-method reimplementation with independent local ablation, not claimed as a novel particle-filter algorithm.

## 2026-07-15 - v002 Public Leaderboard Result

- Kaggle kernel: `momo9113/rogii-deterministic-particle-filter-v002`, version 1.
- Submission reference: `54702522`.
- Public LB RMSE: 12.070.
- Previous v001 Public LB RMSE: 15.883.
- Public improvement: 3.813 RMSE, or 24.0%.
- Rank after scoring: 3188 / 4930 (top 64.7%).
- Top-50% threshold at the same leaderboard snapshot: 9.567.

The public score improved in the same direction as local full-well validation, with a larger relative gain. The next round should target wrong-branch outliers using grouped residual learning and spatial formation evidence; v002 remains the auditable physics-informed benchmark.
