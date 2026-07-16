# Public Method Sources

This project uses public Kaggle discussions and notebooks as benchmarks and method references. Public benchmark reproduction is recorded separately from original project work.

Sources consulted on 2026-07-15:

- Mahdi Ravaghi, `Wellbore Geology Prediction | LightGBM`
  - https://www.kaggle.com/code/ravaghi/wellbore-geology-prediction-lightgbm
  - Reference for the constrained GR-to-typewell beam-search family, the surface-state and trajectory-state particle-filter families, and well-grouped validation design.
- Mahdi Ravaghi, `Wellbore Geology Prediction | Ridge`
  - https://www.kaggle.com/code/ravaghi/wellbore-geology-prediction-ridge
  - Reference for likelihood-ranked multi-seed surface filters. The v004 implementation independently reduces the compute budget to eight fixed seeds, adds nested well-level validation, and regularizes the convex weights toward the v002 equal-particle blend.
- Chris Deotte, `XGB Starter - [CV 15]`
  - https://www.kaggle.com/code/cdeotte/xgb-starter-cv-15
  - Reference for residual learning, test-available features, and GroupKFold by well.
- Bernardus, `ROGII LB7295 Public Rebuild`
  - https://www.kaggle.com/code/bernubritz/rogii-lb7295-public-rebuild
  - Reference for the formation-contact overlap audit and for understanding the current public benchmark complexity and external-artifact dependencies.
- ROGII public discussion, `Score Without Tabular Models`
  - https://www.kaggle.com/competitions/rogii-wellbore-geology-prediction/discussion/717573
  - Evidence that non-tabular alignment methods can be competitive.
- Parthenos, `9.251 ROGII-Wellbore Geology Prediction: DWT-based`
  - https://www.kaggle.com/code/nihilisticneuralnet/9-251-rogii-wellbore-geology-prediction-dwt-based
  - Audited as a dynamic-time-warping and stacked-model reference. Its artifact-dependent tabular stack and unstable standalone surface projection were not adopted in v004.
- Konbu17, `ROGII plane fit formation top knn`
  - https://www.kaggle.com/code/konbu17/rogii-plane-fit-formation-top-knn
  - Reference for transferring formation surfaces from neighboring training wells. v005 uses a separate dense-sampling KNN implementation, excludes the target well during validation, and confirms the blend on a pre-registered 579-well holdout.

The implementation in `src/kaggle_portfolio/rogii_alignment.py` is maintained in this repository, uses fixed seeds for reproducibility, and is validated locally on all available training wells. Beam search, particle filtering, and neighboring-well surface transfer are established method families and are not represented as novel algorithms. The v006 contribution is a project-specific, low-capacity reliability gate with a frozen discovery/holdout protocol. Implementation choices, validation analysis, error segmentation, and model selection are documented in `reports/experiments.md`.
