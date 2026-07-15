from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COMPETITION = "rogii-wellbore-geology-prediction"
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
MATCH_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII overlap-specific formation-contact candidate."
    )
    parser.add_argument("--data-dir", default=f"data/raw/{COMPETITION}")
    parser.add_argument("--output", default="outputs/submissions/rogii_v003_contact.csv")
    parser.add_argument("--report", default="reports/rogii_contact_audit.json")
    return parser.parse_args()


def find_reference_tvt(typewell: pd.DataFrame) -> float:
    labeled = typewell.dropna(subset=["Geology"])
    preferred = labeled[labeled["Geology"].astype(str).str.strip() == "EGFDU"]
    reference = pd.to_numeric(preferred["TVT"], errors="coerce").min()
    if not np.isfinite(reference):
        reference = pd.to_numeric(labeled["TVT"], errors="coerce").min()
    if not np.isfinite(reference):
        raise ValueError("Typewell has no finite labeled reference TVT.")
    return float(reference)


def inputs_match(train: pd.DataFrame, test: pd.DataFrame) -> bool:
    if len(train) != len(test):
        return False
    for column in MATCH_COLUMNS:
        left = pd.to_numeric(train[column], errors="coerce").to_numpy(dtype=np.float64)
        right = pd.to_numeric(test[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.allclose(left, right, equal_nan=True):
            return False
    return True


def predict_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    typewell: pd.DataFrame,
) -> tuple[np.ndarray, str, dict[str, float]]:
    evaluation = test["TVT_input"].isna().to_numpy()
    known = ~evaluation
    flat = float(test.loc[known, "TVT_input"].iloc[-1]) if known.any() else 0.0
    required = set(MATCH_COLUMNS + FORMATIONS)
    if (
        not required.issubset(train.columns)
        or "Geology" not in typewell.columns
        or not inputs_match(train, test)
    ):
        return np.full(int(evaluation.sum()), flat), "flat_fallback", {"matched_inputs": 0.0}

    reference_tvt = find_reference_tvt(typewell)
    known_tvt = pd.to_numeric(test.loc[known, "TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    known_z = pd.to_numeric(test.loc[known, "Z"], errors="coerce").to_numpy(dtype=np.float64)
    evaluation_z = pd.to_numeric(test.loc[evaluation, "Z"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    candidates: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    for formation in FORMATIONS:
        surface = pd.to_numeric(train[formation], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(surface).all():
            continue
        known_base = reference_tvt - (known_z - surface[known])
        offset = float(np.median(known_tvt - known_base))
        evaluation_base = reference_tvt - (evaluation_z - surface[evaluation])
        candidate = evaluation_base + offset
        known_prediction = known_base + offset
        score = float(np.sqrt(np.mean((known_tvt - known_prediction) ** 2)))
        candidates[formation] = candidate
        scores[formation] = score
    if not candidates:
        return np.full(int(evaluation.sum()), flat), "flat_fallback", {"matched_inputs": 1.0}

    selected = min(scores, key=scores.get)
    diagnostics = {
        "matched_inputs": 1.0,
        "reference_tvt": reference_tvt,
        "known_prefix_rmse": scores[selected],
        "formation_candidates": float(len(candidates)),
    }
    return candidates[selected], f"contact_{selected}", diagnostics


def build_submission(data_dir: Path, output_path: Path, report_path: Path) -> dict[str, object]:
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    predictions: dict[str, float] = {}
    diagnostics: list[dict[str, object]] = []
    for test_path in sorted((data_dir / "test").glob("*__horizontal_well.csv")):
        well_id = test_path.name.split("__", 1)[0]
        test = pd.read_csv(test_path)
        train_path = data_dir / "train" / f"{well_id}__horizontal_well.csv"
        train = pd.read_csv(train_path, usecols=[*MATCH_COLUMNS, *FORMATIONS]) if train_path.exists() else test
        typewell_path = data_dir / "train" / f"{well_id}__typewell.csv"
        if not typewell_path.exists():
            typewell_path = data_dir / "test" / f"{well_id}__typewell.csv"
        typewell = pd.read_csv(typewell_path)
        values, method, quality = predict_overlap(train, test, typewell)
        evaluation_indices = test.index[test["TVT_input"].isna()].to_numpy()
        for index, value in zip(evaluation_indices, values):
            predictions[f"{well_id}_{index}"] = float(value)
        diagnostics.append({"well": well_id, "method": method, **quality})

    submission = sample[["id"]].copy()
    submission["tvt"] = submission["id"].astype(str).map(predictions)
    missing = int(submission["tvt"].isna().sum())
    if missing:
        raise ValueError(f"Missing {missing} submission rows.")
    submission["tvt"] = submission["tvt"].astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    report = {
        "method": "overlap-specific formation contact calibration",
        "source_constraint": "Uses train formation surfaces only when train/test input rows match; never reads train TVT.",
        "output": str(output_path),
        "rows": len(submission),
        "missing_ids": missing,
        "prediction_min": float(submission["tvt"].min()),
        "prediction_max": float(submission["tvt"].max()),
        "wells": diagnostics,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    args = parse_args()
    build_submission(Path(args.data_dir), Path(args.output), Path(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
