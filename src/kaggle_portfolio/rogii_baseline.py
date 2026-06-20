from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COMPETITION = "rogii-wellbore-geology-prediction"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROGII wellbore geology baseline.")
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
        help="Downloaded and extracted ROGII data directory.",
    )
    parser.add_argument(
        "--output",
        default="outputs/submissions/rogii_tvt_input_interpolation.csv",
        help="Submission CSV path.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of each training well tail masked for local validation.",
    )
    return parser.parse_args()


def well_id_from_path(path: Path) -> str:
    return path.name.split("__", 1)[0]


def prediction_zone(frame: pd.DataFrame, sample_ids: set[str] | None, well_id: str) -> pd.Series:
    if sample_ids is not None:
        ids = pd.Series([f"{well_id}_{idx}" for idx in frame.index], index=frame.index)
        return ids.isin(sample_ids)
    if "TVT" in frame.columns:
        return frame["TVT"].isna()
    if "TVT_input" in frame.columns:
        return frame["TVT_input"].isna()
    raise ValueError("Cannot infer prediction zone. Expected TVT or TVT_input column.")


def interpolate_tvt_input(frame: pd.DataFrame) -> pd.Series:
    if "TVT_input" not in frame.columns:
        raise ValueError("Expected TVT_input column in horizontal well data.")
    values = pd.to_numeric(frame["TVT_input"], errors="coerce")
    predictions = values.interpolate(method="linear", limit_direction="both")
    if predictions.isna().any():
        fallback = float(values.dropna().median()) if values.notna().any() else 0.0
        predictions = predictions.fillna(fallback)
    return predictions


def build_submission(data_dir: Path, output_path: Path) -> dict[str, object]:
    sample_path = data_dir / "sample_submission.csv"
    test_dir = data_dir / "test"
    if not sample_path.exists():
        raise FileNotFoundError(f"Missing sample submission: {sample_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    sample = pd.read_csv(sample_path)
    required_columns = {"id", "tvt"}
    if set(sample.columns) != required_columns:
        raise ValueError(f"Expected sample submission columns {required_columns}, got {list(sample.columns)}")

    sample_ids = set(sample["id"].astype(str))
    predictions: dict[str, float] = {}

    for path in sorted(test_dir.glob("*__horizontal_well.csv")):
        well_id = well_id_from_path(path)
        frame = pd.read_csv(path)
        interpolated = interpolate_tvt_input(frame)
        zone = prediction_zone(frame, sample_ids, well_id)
        for row_idx, value in interpolated[zone].items():
            predictions[f"{well_id}_{row_idx}"] = float(value)

    submission = sample.copy()
    missing_ids = [row_id for row_id in submission["id"].astype(str) if row_id not in predictions]
    if missing_ids:
        fallback = float(np.median(list(predictions.values()))) if predictions else 0.0
        for row_id in missing_ids:
            predictions[row_id] = fallback

    submission["tvt"] = submission["id"].astype(str).map(predictions).astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    return {
        "output": str(output_path),
        "rows": int(submission.shape[0]),
        "test_wells": len(list(test_dir.glob("*__horizontal_well.csv"))),
        "missing_ids_filled": len(missing_ids),
        "prediction_min": float(submission["tvt"].min()),
        "prediction_max": float(submission["tvt"].max()),
        "prediction_mean": float(submission["tvt"].mean()),
    }


def local_tail_validation(data_dir: Path, validation_fraction: float) -> dict[str, float]:
    train_dir = data_dir / "train"
    if not train_dir.exists():
        return {}

    y_true: list[float] = []
    y_pred: list[float] = []

    for path in sorted(train_dir.glob("*__horizontal_well.csv")):
        frame = pd.read_csv(path)
        if "TVT" not in frame.columns or "TVT_input" not in frame.columns:
            continue

        known_target = frame["TVT"].notna()
        target_indices = frame.index[known_target].to_list()
        if len(target_indices) < 20:
            continue

        validation_size = max(10, int(len(target_indices) * validation_fraction))
        validation_indices = target_indices[-validation_size:]

        masked = frame.copy()
        masked.loc[validation_indices, "TVT_input"] = np.nan
        predictions = interpolate_tvt_input(masked)

        y_true.extend(pd.to_numeric(frame.loc[validation_indices, "TVT"], errors="coerce").dropna().tolist())
        y_pred.extend(predictions.loc[validation_indices].tolist())

    if not y_true:
        return {}

    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean(errors**2)))
    return {
        "local_tail_validation_rmse": rmse,
        "local_tail_validation_points": int(len(y_true)),
    }


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    report = {
        "baseline": "TVT_input linear interpolation",
        "data_dir": str(data_dir),
        **local_tail_validation(data_dir, args.validation_fraction),
        **build_submission(data_dir, output_path),
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "rogii_baseline_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
