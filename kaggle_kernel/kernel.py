from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_PATH = Path("/kaggle/working/submission.csv")


def find_input_dir() -> Path:
    expected = Path("/kaggle/input/rogii-wellbore-geology-prediction")
    if (expected / "sample_submission.csv").exists():
        return expected

    input_root = Path("/kaggle/input")
    candidates = sorted(input_root.rglob("sample_submission.csv")) if input_root.exists() else []
    if candidates:
        return candidates[0].parent

    raise FileNotFoundError("Could not find sample_submission.csv under /kaggle/input")


def well_id_from_path(path: Path) -> str:
    return path.name.split("__", 1)[0]


def interpolate_tvt_input(frame: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(frame["TVT_input"], errors="coerce")
    predictions = values.interpolate(method="linear", limit_direction="both")
    if predictions.isna().any():
        fallback = float(values.dropna().median()) if values.notna().any() else 0.0
        predictions = predictions.fillna(fallback)
    return predictions


def main() -> None:
    input_dir = find_input_dir()
    sample = pd.read_csv(input_dir / "sample_submission.csv")
    sample_ids = set(sample["id"].astype(str))
    predictions: dict[str, float] = {}

    for path in sorted((input_dir / "test").glob("*__horizontal_well.csv")):
        well_id = well_id_from_path(path)
        frame = pd.read_csv(path)
        interpolated = interpolate_tvt_input(frame)
        row_ids = pd.Series([f"{well_id}_{idx}" for idx in frame.index], index=frame.index)
        zone = row_ids.isin(sample_ids)
        for row_idx, value in interpolated[zone].items():
            predictions[f"{well_id}_{row_idx}"] = float(value)

    missing_ids = [row_id for row_id in sample["id"].astype(str) if row_id not in predictions]
    if missing_ids:
        fallback = float(np.median(list(predictions.values()))) if predictions else 0.0
        for row_id in missing_ids:
            predictions[row_id] = fallback

    submission = sample.copy()
    submission["tvt"] = submission["id"].astype(str).map(predictions).astype(float)
    submission.to_csv(OUTPUT_PATH, index=False)

    print(
        {
            "output": str(OUTPUT_PATH),
            "input_dir": str(input_dir),
            "rows": int(submission.shape[0]),
            "missing_ids_filled": len(missing_ids),
            "prediction_min": float(submission["tvt"].min()),
            "prediction_max": float(submission["tvt"].max()),
            "prediction_mean": float(submission["tvt"].mean()),
        }
    )


if __name__ == "__main__":
    main()
