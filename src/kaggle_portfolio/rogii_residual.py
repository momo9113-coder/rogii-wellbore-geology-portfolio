from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import (  # noqa: E402
    COMPETITION,
    gr_noise_scale,
    predict_candidates,
    prepare_typewell,
    robust_slope,
    typewell_path,
    well_paths,
)


DEFAULT_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "device": "cuda",
    "max_depth": 8,
    "min_child_weight": 20.0,
    "eta": 0.035,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 20.0,
    "reg_alpha": 0.25,
    "max_bin": 256,
    "seed": 20260715,
}

CANDIDATE_NAMES = [
    "pf_surface_tight",
    "pf_surface_wide",
    "pf_surface_mean",
    "pf_tvt",
    "pf_all_mean",
    "beam_mean",
    "flat",
    "pf_wide_hold15",
    "pf_mean_hold15",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII grouped XGBoost residual model over the particle-filter baseline."
    )
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
        help="Extracted ROGII competition data directory.",
    )
    parser.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=600)
    parser.add_argument("--early-stopping", type=int, default=60)
    parser.add_argument(
        "--report",
        default="reports/rogii_residual_validation.json",
    )
    parser.add_argument(
        "--per-well-report",
        default="reports/rogii_residual_per_well.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/submissions/rogii_v003_xgb.csv",
    )
    return parser.parse_args()


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))


def finite_value(value: float, fallback: float = 0.0) -> float:
    return float(value) if np.isfinite(value) else fallback


def rolling_values(series: pd.Series, window: int, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rolling = series.rolling(window, center=True, min_periods=1)
    mean = rolling.mean().iloc[index].to_numpy(dtype=np.float32)
    std = rolling.std().fillna(0.0).iloc[index].to_numpy(dtype=np.float32)
    return mean, std


def build_well_features(
    horizontal_path: Path,
    split: str,
) -> tuple[pd.DataFrame, np.ndarray | None, str]:
    horizontal = pd.read_csv(horizontal_path)
    typewell = pd.read_csv(typewell_path(horizontal_path))
    well_id = horizontal_path.name.split("__", 1)[0]
    evaluation_indices, candidates = predict_candidates(horizontal, typewell)
    evaluation = horizontal.loc[evaluation_indices].copy()
    known = horizontal[horizontal["TVT_input"].notna()].copy()
    if evaluation.empty or len(known) < 10:
        raise ValueError("Well needs a known prefix and hidden evaluation rows.")

    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    last_known = known.iloc[-1]
    last_tvt = float(last_known["TVT_input"])
    last_md = float(last_known["MD"])
    last_x = float(last_known["X"])
    last_y = float(last_known["Y"])
    last_z = float(last_known["Z"])
    gr_full = (
        pd.to_numeric(horizontal["GR"], errors="coerce")
        .interpolate(limit_direction="both")
        .fillna(float(np.mean(typewell_gr)))
    )
    gr_eval = gr_full.iloc[evaluation_indices].to_numpy(dtype=np.float32)
    md_eval = pd.to_numeric(evaluation["MD"], errors="coerce").to_numpy(dtype=np.float32)
    z_eval = pd.to_numeric(evaluation["Z"], errors="coerce").to_numpy(dtype=np.float32)
    x_eval = pd.to_numeric(evaluation["X"], errors="coerce").to_numpy(dtype=np.float32)
    y_eval = pd.to_numeric(evaluation["Y"], errors="coerce").to_numpy(dtype=np.float32)

    flat = np.asarray(candidates["flat"], dtype=np.float32)
    baseline = np.asarray(candidates["pf_all_mean"], dtype=np.float32)
    frame: dict[str, np.ndarray] = {}

    def add(name: str, values: np.ndarray | float) -> None:
        if np.isscalar(values):
            frame[name] = np.full(len(evaluation), float(values), dtype=np.float32)
        else:
            frame[name] = np.asarray(values, dtype=np.float32)

    add("baseline", baseline)
    for name in CANDIDATE_NAMES:
        candidate = np.asarray(candidates[name], dtype=np.float32)
        add(f"delta_{name}", candidate - flat)
    stacked = np.vstack([np.asarray(candidates[name]) for name in CANDIDATE_NAMES])
    add("candidate_mean_delta", np.mean(stacked, axis=0) - flat)
    add("candidate_std", np.std(stacked, axis=0))
    add("surface_vs_tvt", candidates["pf_surface_mean"] - candidates["pf_tvt"])
    add("surface_vs_beam", candidates["pf_surface_mean"] - candidates["beam_mean"])
    add("tvt_vs_flat", candidates["pf_tvt"] - flat)

    md_since = md_eval - last_md
    add("md_since", md_since)
    add("md_since_norm", md_since / max(float(md_eval[-1] - last_md), 1.0))
    add("row_frac", np.arange(len(evaluation), dtype=np.float32) / max(len(evaluation) - 1, 1))
    add("z", z_eval)
    add("dx", x_eval - last_x)
    add("dy", y_eval - last_y)
    add("dz", z_eval - last_z)
    add("dxy", np.sqrt((x_eval - last_x) ** 2 + (y_eval - last_y) ** 2))
    add("tvt_input_last", last_tvt)
    add("known_len", len(known))
    add("eval_len", len(evaluation))

    horizontal_gr = gr_full.astype(float)
    for window in (5, 21, 51, 101):
        mean, std = rolling_values(horizontal_gr, window, evaluation_indices)
        add(f"gr_mean_{window}", mean)
        add(f"gr_std_{window}", std)
    add("gr", gr_eval)
    add("gr_diff_1", horizontal_gr.diff().fillna(0.0).iloc[evaluation_indices].to_numpy())
    add("gr_diff_5", horizontal_gr.diff(5).fillna(0.0).iloc[evaluation_indices].to_numpy())
    add("gr_diff_15", horizontal_gr.diff(15).fillna(0.0).iloc[evaluation_indices].to_numpy())
    add("gr_lag_5", horizontal_gr.shift(5).bfill().iloc[evaluation_indices].to_numpy())
    add("gr_lead_5", horizontal_gr.shift(-5).ffill().iloc[evaluation_indices].to_numpy())
    add("gr_minus_last", gr_eval - float(gr_full.iloc[known.index[-1]]))

    candidate_names_for_log = ["flat", "pf_surface_mean", "pf_tvt", "pf_all_mean", "beam_mean"]
    for name in candidate_names_for_log:
        reference_gr = np.interp(candidates[name], typewell_tvt, typewell_gr)
        add(f"gr_minus_tw_{name}", gr_eval - reference_gr)
        gradient = np.gradient(typewell_gr, typewell_tvt)
        add(f"tw_gradient_{name}", np.interp(candidates[name], typewell_tvt, gradient))

    known_tvt = pd.to_numeric(known["TVT_input"], errors="coerce").to_numpy(dtype=np.float64)
    known_gr = gr_full.iloc[known.index].to_numpy(dtype=np.float64)
    known_reference = np.interp(known_tvt, typewell_tvt, typewell_gr)
    known_residual = known_gr - known_reference
    known_valid = np.isfinite(known_residual)
    known_rmse = float(np.sqrt(np.mean(known_residual[known_valid] ** 2))) if known_valid.any() else 0.0
    known_bias = float(np.mean(known_residual[known_valid])) if known_valid.any() else 0.0
    add("known_gr_sigma", gr_noise_scale(known, typewell_tvt, typewell_gr))
    add("known_gr_rmse", known_rmse)
    add("known_gr_bias", known_bias)
    add("known_gr_last", float(known_gr[-1]))
    add("typewell_min", float(typewell_tvt.min()))
    add("typewell_max", float(typewell_tvt.max()))
    add("typewell_range", float(typewell_tvt.max() - typewell_tvt.min()))
    add("typewell_gr_mean", float(typewell_gr.mean()))
    add("tvt_slope_recent", np.clip(robust_slope(known.tail(200)["MD"], known.tail(200)["TVT_input"]), -1.0, 1.0))

    result = pd.DataFrame(frame).replace([np.inf, -np.inf], np.nan)
    for column in result.columns:
        median = result[column].median()
        result[column] = result[column].fillna(0.0 if not np.isfinite(median) else median)
    result = result.astype(np.float32)
    target = None
    if split == "train":
        target = pd.to_numeric(evaluation["TVT"], errors="coerce").to_numpy(dtype=np.float32)
    return result, target, well_id


def build_dataset(
    data_dir: Path,
    split: str,
    max_wells: int | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[str], list[str]]:
    paths = well_paths(data_dir, split)
    if max_wells is not None:
        paths = paths[:max_wells]
    frames: list[pd.DataFrame] = []
    targets: list[np.ndarray] = []
    wells: list[str] = []
    row_wells: list[str] = []
    started = time.time()
    for position, path in enumerate(paths, start=1):
        frame, target, well_id = build_well_features(path, split)
        frames.append(frame)
        row_wells.extend([well_id] * len(frame))
        if target is not None:
            targets.append(target)
        wells.append(well_id)
        if position == 1 or position % 100 == 0 or position == len(paths):
            print(f"Built {split} features {position}/{len(paths)} in {time.time() - started:.1f}s")
    if not frames:
        raise ValueError(f"No usable {split} wells found in {data_dir}.")
    matrix = pd.concat(frames, ignore_index=True).to_numpy(dtype=np.float32)
    target_array = np.concatenate(targets).astype(np.float32) if targets else None
    return matrix, target_array, np.asarray(row_wells), wells, list(frames[0].columns)


def group_folds(row_wells: np.ndarray, n_folds: int) -> np.ndarray:
    unique_wells = sorted(np.unique(row_wells).tolist())
    if len(unique_wells) < n_folds:
        raise ValueError("Number of wells must be at least the number of folds.")
    fold_by_well = {well: index % n_folds for index, well in enumerate(unique_wells)}
    return np.asarray([fold_by_well[well] for well in row_wells], dtype=np.int8)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    rounds: int,
    early_stopping: int,
) -> tuple[xgb.Booster, int]:
    train_matrix = xgb.DMatrix(x_train, label=y_train, missing=np.nan)
    valid_matrix = xgb.DMatrix(x_valid, label=y_valid, missing=np.nan)
    model = xgb.train(
        DEFAULT_PARAMS,
        train_matrix,
        num_boost_round=rounds,
        evals=[(valid_matrix, "valid")],
        verbose_eval=False,
        early_stopping_rounds=early_stopping,
    )
    best_iteration = int(model.best_iteration) if model.best_iteration is not None else rounds - 1
    return model, best_iteration


def validate_model(
    x: np.ndarray,
    target: np.ndarray,
    row_wells: np.ndarray,
    folds: int,
    stride: int,
    rounds: int,
    early_stopping: int,
) -> tuple[dict[str, object], np.ndarray, list[xgb.Booster], int, float]:
    fold_ids = group_folds(row_wells, folds)
    residual_target = target - x[:, 0]
    sampled = np.zeros(len(row_wells), dtype=bool)
    sampled[:: max(stride, 1)] = True
    oof_residual = np.full(len(target), np.nan, dtype=np.float32)
    models: list[xgb.Booster] = []
    best_iterations: list[int] = []
    for fold in range(folds):
        train_mask = (fold_ids != fold) & sampled
        valid_mask = fold_ids == fold
        print(
            f"Training fold {fold + 1}/{folds}: "
            f"train={int(train_mask.sum()):,}, valid={int(valid_mask.sum()):,}"
        )
        model, best_iteration = train_model(
            x[train_mask],
            residual_target[train_mask],
            x[valid_mask],
            residual_target[valid_mask],
            rounds,
            early_stopping,
        )
        oof_residual[valid_mask] = model.predict(
            xgb.DMatrix(x[valid_mask], missing=np.nan),
            iteration_range=(0, best_iteration + 1),
        ).astype(np.float32)
        models.append(model)
        best_iterations.append(best_iteration + 1)

    baseline = x[:, 0].astype(np.float64)
    prediction = baseline + oof_residual
    valid = np.isfinite(oof_residual)
    baseline_rmse = rmse(target[valid], baseline[valid])
    model_rmse = rmse(target[valid], prediction[valid])
    true_residual = target[valid].astype(np.float64) - baseline[valid]
    model_residual = oof_residual[valid].astype(np.float64)
    denominator = float(np.sum(model_residual * model_residual))
    blend_alpha = (
        float(np.sum(true_residual * model_residual) / denominator)
        if denominator > 1e-9
        else 0.0
    )
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    blend_prediction = baseline[valid] + blend_alpha * model_residual
    blend_rmse = rmse(target[valid], blend_prediction)
    clipped_residual = np.clip(oof_residual, -120.0, 120.0)
    clipped_rmse = rmse(target[valid], baseline[valid] + clipped_residual[valid])
    alpha_grid = {}
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        alpha_grid[str(alpha)] = rmse(
            target[valid],
            baseline[valid] + alpha * model_residual,
        )
    summary = {
        "rows": int(valid.sum()),
        "wells": int(len(np.unique(row_wells))),
        "folds": folds,
        "training_stride": stride,
        "baseline_rmse": baseline_rmse,
        "xgb_rmse": model_rmse,
        "blend_alpha": blend_alpha,
        "blend_rmse": blend_rmse,
        "blend_grid_rmse": alpha_grid,
        "xgb_clipped_rmse": clipped_rmse,
        "relative_improvement": (baseline_rmse - model_rmse) / baseline_rmse,
        "best_iterations": best_iterations,
        "mean_best_iteration": float(np.mean(best_iterations)),
    }
    return summary, oof_residual, models, int(round(np.mean(best_iterations))), blend_alpha


def per_well_report(
    target: np.ndarray,
    baseline: np.ndarray,
    prediction: np.ndarray,
    row_wells: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for well in sorted(np.unique(row_wells)):
        mask = row_wells == well
        rows.append(
            {
                "well": well,
                "rows": int(mask.sum()),
                "baseline_rmse": rmse(target[mask], baseline[mask]),
                "xgb_rmse": rmse(target[mask], prediction[mask]),
                "improvement": rmse(target[mask], baseline[mask])
                - rmse(target[mask], prediction[mask]),
            }
        )
    return pd.DataFrame(rows)


def create_submission(
    data_dir: Path,
    models: list[xgb.Booster],
    x_test: np.ndarray,
    test_wells: np.ndarray,
    output_path: Path,
    iterations: int,
    blend_alpha: float,
) -> dict[str, object]:
    residual = np.zeros(len(x_test), dtype=np.float32)
    test_matrix = xgb.DMatrix(x_test, missing=np.nan)
    for model in models:
        model_rounds = min(iterations, model.num_boosted_rounds())
        residual += model.predict(
            test_matrix,
            iteration_range=(0, model_rounds),
        ).astype(np.float32) / len(models)
    prediction = x_test[:, 0] + blend_alpha * np.clip(residual, -120.0, 120.0)

    sample = pd.read_csv(data_dir / "sample_submission.csv")
    prediction_by_id: dict[str, float] = {}
    offset = 0
    for horizontal_path in well_paths(data_dir, "test"):
        horizontal = pd.read_csv(horizontal_path)
        evaluation_indices = horizontal.index[horizontal["TVT_input"].isna()].to_numpy()
        well_id = horizontal_path.name.split("__", 1)[0]
        count = len(evaluation_indices)
        for row_index, value in zip(evaluation_indices, prediction[offset : offset + count]):
            prediction_by_id[f"{well_id}_{row_index}"] = float(value)
        offset += count
    submission = sample[["id"]].copy()
    submission["tvt"] = submission["id"].astype(str).map(prediction_by_id)
    missing = int(submission["tvt"].isna().sum())
    if missing:
        raise ValueError(f"Missing {missing} submission predictions.")
    submission["tvt"] = submission["tvt"].astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return {
        "output": str(output_path),
        "rows": int(len(submission)),
        "missing_ids": missing,
        "prediction_min": float(submission["tvt"].min()),
        "prediction_max": float(submission["tvt"].max()),
        "prediction_mean": float(submission["tvt"].mean()),
    }


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)

    x_train, target, row_wells, train_wells, feature_names = build_dataset(
        data_dir,
        "train",
        args.max_wells,
    )
    if target is None:
        raise ValueError("Training target is unavailable.")
    report: dict[str, object] = {
        "method": "grouped XGBoost residual over pf_all_mean",
        "data_dir": str(data_dir),
        "feature_names": feature_names,
        "xgboost_params": DEFAULT_PARAMS,
    }
    models: list[xgb.Booster] = []
    iterations = args.rounds
    blend_alpha = 1.0
    if args.mode in {"validate", "both"}:
        validation, oof_residual, models, iterations, blend_alpha = validate_model(
            x_train,
            target,
            row_wells,
            args.folds,
            args.stride,
            args.rounds,
            args.early_stopping,
        )
        report["validation"] = validation
        oof_prediction = x_train[:, 0] + blend_alpha * oof_residual
        valid = np.isfinite(oof_residual)
        well_report = per_well_report(
            target[valid],
            x_train[valid, 0],
            oof_prediction[valid],
            row_wells[valid],
        )
        report["per_well"] = {
            "mean_baseline_rmse": float(well_report["baseline_rmse"].mean()),
            "mean_xgb_rmse": float(well_report["xgb_rmse"].mean()),
            "median_xgb_rmse": float(well_report["xgb_rmse"].median()),
            "p90_xgb_rmse": float(well_report["xgb_rmse"].quantile(0.9)),
        }
        report_path = Path(args.report)
        per_well_path = Path(args.per_well_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        per_well_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        well_report.to_csv(per_well_path, index=False)
        print(json.dumps(report, indent=2))

    if args.mode in {"submit", "both"}:
        x_test, _, test_row_wells, _, _ = build_dataset(data_dir, "test", None)
        if not models:
            sampled = np.zeros(len(row_wells), dtype=bool)
            sampled[:: max(args.stride, 1)] = True
            model, _ = train_model(
                x_train[sampled],
                target[sampled] - x_train[sampled, 0],
                x_train[~sampled][: min(10000, (~sampled).sum())],
                (target - x_train[:, 0])[~sampled][: min(10000, (~sampled).sum())],
                args.rounds,
                args.early_stopping,
            )
            models = [model]
        result = create_submission(
            data_dir,
            models,
            x_test,
            test_row_wells,
            Path(args.output),
            iterations,
            blend_alpha,
        )
        report["submission"] = result
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
