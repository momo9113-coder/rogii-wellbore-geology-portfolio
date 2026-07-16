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

## 2026-07-15 - v003 Residual Model and Data Audit

Implemented a grouped native XGBoost residual model over `pf_all_mean` using only fields present in the test files:

- Candidate disagreement and particle-filter deltas.
- GR rolling statistics and GR-to-typewell alignment residuals.
- MD/Z/X/Y trajectory geometry and known-prefix summary statistics.
- Three deterministic well-grouped OOF folds; training rows use a fixed stride of five while validation scores every hidden row.

Full 773-well OOF result:

- v002 `pf_all_mean` baseline RMSE: 13.3166.
- Raw XGBoost residual RMSE: 12.8713.
- OOF-calibrated residual blend RMSE: 12.8653 with blend weight 0.8973.
- Relative improvement over v002: 3.39%.
- Median per-well RMSE: 8.4351; P90 per-well RMSE: 19.0585.

A spatial formation-plane transfer candidate was rejected after a 30-well ablation: its pooled RMSE was approximately 81, far worse than the flat baseline. The code is retained as a negative experiment, not used in v003.

Data audit finding: the current public test contains exactly the same 14,151 input rows as three training wells, and the training `TVT` target is present for all of them. This is recorded as a competition-data overlap, but v003 does not copy those labels; the main method remains a test-field-only residual model and the overlap is not treated as generalization evidence.

The v003 local CSV and single-file kernel produce identical SHA-256 output.

Official outcomes:

- v003 grouped XGBoost, submission `54705694`: Public LB 12.506. This regressed from v002 despite the grouped-OOF improvement, so it was rejected.
- Contact-only audit, submission `54706668`: no score. Kaggle's hidden-data rerun used different wells and the first kernel failed because it assumed matching train typewell geology.
- v003b matched contact with deterministic particle-filter fallback, submission `54706935`: Public LB 12.070, exactly equal to v002. The hidden scoring data used the fallback path rather than the visible overlap.

Decision: retain v002 as the best competition model. The third round is a negative but useful result: row-grouped OOF was directionally insufficient for leaderboard transfer, and visible train/test overlap cannot be used as evidence about Kaggle's hidden rerun data.

## 2026-07-15 - v004 Robust Multi-Seed Particle Blend

The fourth round explicitly targeted well-distribution shift rather than adding another row-level booster.

Rejected diagnostics:

- Public length/trajectory bins selected `pf_all_mean` in every one of six bins; no gain over v002.
- A 256-row visible-prefix self-verification gate worsened full-well RMSE from 13.3166 to 14.1974 despite an apparent gain on the first 150 wells.
- Standalone `TVT + Z` surface extrapolation was unstable: the constant-surface candidate scored 107.49 and higher-order polynomial projections were substantially worse.

Promoted method:

- Run eight deterministic 128-particle wide-surface filters with seeds 0 through 7.
- Rank seed paths by cumulative GR observation likelihood and retain top-1, top-2, and top-4 ensemble signals.
- Blend these with flat, two beam paths, and the three v002 particle trajectories.
- Fit nonnegative weights with a penalty toward the v002 equal-particle solution.
- Select the penalty through nested five-fold well-level validation; the median selected penalty is 0.1.

Full 773-well results over 3,783,989 hidden-interval rows:

- v002 `pf_all_mean`: 13.3166 RMSE.
- v004 fixed robust blend: 12.8408 RMSE, a 3.57% improvement.
- Nested well-level OOF: 12.9485 RMSE.
- Every outer fold improved over its corresponding v002 fold.
- The maximum difference between refitted and frozen deployment weights is `4.8e-7`.
- Local module and generated single-file kernel produced identical 14,151-row submissions with SHA-256 `24A68C2B4451EFEDA3C60059C603418181F1A5C410C9EAAD0E8CE194C2182AEA`.

Official outcome:

- Kaggle kernel: `momo9113/rogii-multi-seed-particle-blend-v004`, version 1.
- Submission reference: `54710525`.
- Public LB RMSE: 11.539, improving v002 by 0.531 RMSE or 4.40%.
- Rank after scoring: 3105 / 4937 (top 62.9%).
- Top-50% threshold at the same snapshot: 9.566.
- Kaggle's output had identical IDs and differed from the local output by at most `7.28e-12` due to floating-point environment details.

Decision: promote v004 as the best competition model. The gain is smaller than the local fixed-blend estimate but transfers in the correct direction, unlike the v003 row-level residual model. The next round should seek a new candidate family rather than retune these blend weights.

## 2026-07-15 - v005 Dense Cross-Well Formation Blend

The fifth round added a genuinely different error source: geological formation surfaces inferred from neighboring training wells. Validation excludes every target well's own formation samples, matching inference on unseen hidden wells.

Method audit on a fixed discovery subset of 194 evenly spaced wells:

- A one-point-per-well local plane model remained weak: best standalone RMSE 24.68 and spatial-only blend 14.52.
- Sampling 60 trajectory points per training well materially improved spatial diversity.
- The best standalone dense candidate was still weak at 16.59, but a dense-only convex blend reached 12.06, indicating useful error cancellation.
- Four spatial candidates were frozen before the holdout run: EGFDL with k=10/20/40 and ASTNL with k=40, using full- or late-prefix offsets.
- With `lambda=0.3` shrinkage toward v004, discovery-subset five-fold OOF improved from 12.283 to 11.380.

Pre-registered validation on the other 579 wells:

- v004: 13.0211 RMSE.
- Frozen discovery weights: 11.7181 RMSE, a 1.3030 reduction.

Full 773-well results over 3,783,989 hidden-interval rows:

- v004 fixed blend: 12.8408 RMSE.
- v005 fixed blend: 11.5177 RMSE, a 10.30% improvement.
- Five-fold OOF: 11.5993 RMSE; every fold improved over v004.
- Final weight: 78.93% v004 and 21.07% dense formation candidates.
- Refitted and frozen deployment weights are identical at stored precision.
- Local module and generated single-file kernel produced identical submissions with SHA-256 `C5FE8FFFAD28474331B2C41F53556DBA987A69C507B9080AECEFA79921DD3AA9`.
- Kaggle output preserved every ID and differed from local predictions by at most `7.28e-12`.

Official outcome:

- Kaggle kernel: `momo9113/rogii-dense-spatial-particle-blend-v005`, version 1.
- Submission reference: `54714127`.
- Public LB RMSE: 10.375, improving v004 by 1.164 RMSE or 10.09%.
- Rank after scoring: 2903 / 4941 (top 58.8%).
- Top-50% threshold at the same snapshot: 9.567, leaving a 0.808 RMSE gap.
- The public improvement closely matched the 10.30% full-well local improvement.

Decision: promote v005 as the best competition model. The pre-registered holdout and leaderboard agree that cross-well formation evidence adds a transferable signal rather than merely improving in-sample blending.

## 2026-07-16 - v006 Reliability-Gated Spatial Blend

The sixth round targeted the remaining failure mode in v005: one global spatial weight is applied even when cross-well formation evidence is weak or locally inconsistent. The new predictor keeps the v004 and v005 trajectories fixed and learns only one well-level gate:

`prediction = v004 + alpha * (v005 - v004)`, with `alpha` clipped to `[0.0, 1.5]`.

Leakage-controlled protocol:

- The original sorted-well discovery split remained frozen: indices divisible by four form 194 discovery wells, and the other 579 wells form an external holdout.
- Full `TVT` is overwritten with missing values before feature generation; gate features use only `TVT_input`, trajectory fields, and training-well formation surfaces.
- The target well is excluded from every spatial-neighbor query.
- A 60/40 split inside the observed prefix simulates tail prediction and provides target-safe pseudo-validation features.
- Four low-capacity ridge-gate families and seven predeclared penalties were compared only on discovery wells.
- The selected hybrid gate uses five well-level features: pseudo-optimal alpha, pseudo RMSE ratio, prefix spatial residual scale, k=20 neighbor distance, and spatial-candidate disagreement.
- The frozen model uses `lambda=0.3`; no feature, threshold, or penalty changed after the external holdout was opened.

Discovery results:

- v005 fixed RMSE: 10.9763.
- Frozen gate five-fold OOF: 10.5478, improving by 0.4285 RMSE.
- Every discovery fold improved over fixed v005.
- A clipped per-well oracle reached 9.6242, confirming meaningful headroom for well-level gating.

One-shot external holdout on 579 wells:

- v004: 13.0211 RMSE.
- Public v005 fixed weights: 11.6923 RMSE.
- Frozen discovery-only v006 gate: 11.1830 RMSE.
- External improvement over v005: 0.5092 RMSE, exceeding the pre-registered 0.4 promotion threshold.
- The frozen gate file SHA-256 was `9346F2E24FBF0767B423C47FFC65A0B76A86C75AFDA3E71080E23BAD30FC8A5D` before and after the holdout run.

Locked full five-fold OOF after the holdout decision:

- v005: 11.5177 RMSE.
- v006: 10.8834 RMSE, improving by 0.6343.
- All five folds improved, and v006 passed the pre-registered `<= 11.2` OOF threshold.

Final full-data fit over 3,783,989 hidden-interval rows:

- v004: 12.8408 RMSE.
- v005: 11.5177 RMSE.
- v006: 10.8147 RMSE, a further 0.7030 reduction from v005.
- Mean fitted gate alpha: 1.4112; 589 wells reached the upper bound and four reached the lower bound. Most wells benefit from stronger spatial correction, while the reliability features suppress a small set of risky wells.
- v006 improved 507 of 773 wells (65.6%); median per-well RMSE fell from 7.0175 to 6.8147 and P90 fell from 16.2515 to 15.1493 versus v005.
- All four wells gated back to `alpha=0` improved, with a median per-well reduction of 10.36 RMSE, showing that the reliability fallback catches rare but severe spatial failures.
- Formal source and generated single-file Kernel produced byte-identical local submissions with SHA-256 `078E601B8F86EE3FE95761B17EA7C398F8323388731F7722020D1B55AD624CEA`.
- Kaggle output preserved every ID, contained no non-finite predictions, and differed from local predictions by at most `9.09e-12`.

Official submission:

- Kaggle kernel: `momo9113/rogii-reliability-gated-spatial-blend-v006`, version 1.
- Submission reference: `54751434`.
- Public LB RMSE: 9.927, improving v005 by 0.448 RMSE or 4.32%.
- Rank after scoring: 2739 / 4986 (top 54.9%).
- Top-50% threshold at the same snapshot: 9.533, leaving a 0.394 RMSE gap and 246 ranks.

Decision: promote v006 as the new best competition model. The public gain is smaller than the full-fit local estimate but closely matches the frozen holdout direction and magnitude. Further work should add a distinct candidate signal or improve spatial-surface composition rather than retune the now-open gate protocol.

## 2026-07-16 - v007 Well-Balanced Spatial Neighbor Audit

The seventh and final modeling round tested whether dense spatial candidates were being dominated by repeated samples from the same nearby well. For each query point, the new KNN retained at most one nearest formation sample per source well before selecting 8, 16, or 32 unique neighboring wells. The v006 predictor remained fixed and received a regularized convex blend with four predeclared balanced-neighbor candidates.

Pre-registered protocol:

- The protocol was committed before development selection with SHA-256 `3060B656961922B9435A2DF9E6ACABF3F54755CC0759B82057024B9AEBCD2B92`.
- A deterministic SHA-256 rule assigned 596 wells to development and 177 wells to a one-shot confirmation partition; the previous v006 holdout was not reused for selection.
- Candidate definitions, 60 samples per training well, a 640-sample tree fetch, penalties `0.1/0.3/1/3/10`, and the three promotion checks were frozen in advance.
- Promotion required at least 0.35 RMSE improvement on both the confirmation partition and locked full-data blend OOF, with no full-data fold worse than v006.
- The v007 selection workflow did not read confirmation targets; confirmation metrics were computed once after the development choice and weights were frozen, and no hyperparameter changed afterward.

Development-only selection:

- Five-fold OOF improved from 11.11444 for fixed v006 to 11.07956, a reduction of only 0.03488 RMSE.
- Penalty `3.0` was selected because all five development folds were non-worse than v006.
- The frozen blend retained 98.47% weight on v006; each new candidate received less than 0.7%, already indicating weak incremental signal.
- The frozen report's original Windows-byte SHA-256 was `D81DEEE0899604EB81EAB6A0A6AB22A5F65FAB4C940BBE2A1C98A417707BBA8C`; its line-ending-neutral JSON SHA-256 is `1B96912078395A75883EDD66007BBAAF3B0D8AF2A6F107EFC5848DAF41805238`. Both identify the same frozen JSON content.

One-shot audit:

- On 177 confirmation wells, RMSE moved from 9.71382 to 9.64638, improving by 0.06744 rather than the required 0.35.
- Locked five-fold blend OOF over all 773 wells moved from 10.81472 to 10.76672, improving by 0.04799; every fold was non-worse than fixed v006.
- Because v006 had already been refit on all 773 training wells before v007 was designed, this audit estimates the incremental value of the newly frozen blend weights; it is not a fresh untouched estimate of v006's absolute generalization.
- The confirmation and full-OOF magnitude checks failed, while the fold-stability check passed.
- The audit records `promoted: false`, no post-audit full weights, and no post-confirmation tuning.
- A post-audit portability check found that Git CRLF conversion could change raw JSON byte hashes across checkouts. JSON hashes now normalize CRLF to LF, while NPZ cache hashes remain raw-byte hashes; this does not alter the protocol, weights, predictions, or promotion decision.

Decision: reject v007 for deployment. No Kaggle Kernel or leaderboard submission will be created. The balanced-neighbor construction is directionally useful but largely redundant with v006, and its one-shot confirmed incremental gain is far below the amount needed to close the 0.394 Public LB gap to the top-50% threshold. v006 remains the final competition model; the negative result is retained as evidence of pre-registration, leakage control, and disciplined stopping under diminishing returns.
