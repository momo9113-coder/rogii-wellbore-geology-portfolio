from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import COMPETITION, well_paths  # noqa: E402


FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ROGII spatial formation-surface baseline.")
    parser.add_argument("--data-dir", default=f"data/raw/{COMPETITION}")
    parser.add_argument("--mode", choices=["validate", "submit", "both"], default="validate")
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument("--report", default="reports/rogii_spatial_validation.json")
    parser.add_argument("--per-well-report", default="reports/rogii_spatial_per_well.csv")
    parser.add_argument("--output", default="outputs/submissions/rogii_v003_spatial.csv")
    return parser.parse_args()


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))


class FormationPlaneKNN:
    def __init__(self, data_dir: Path, well_ids: list[str]) -> None:
        rows: list[dict[str, float | str]] = []
        for well_id in well_ids:
            path = data_dir / "train" / f"{well_id}__horizontal_well.csv"
            try:
                frame = pd.read_csv(path, usecols=["X", "Y", *FORMATIONS])
            except (FileNotFoundError, ValueError):
                continue
            if frame.empty:
                continue
            row: dict[str, float | str] = {
                "well": well_id,
                "x": float(frame["X"].median()),
                "y": float(frame["Y"].median()),
            }
            for formation in FORMATIONS:
                row[formation] = float(frame[formation].median())
            rows.append(row)
        self.frame = pd.DataFrame(rows)
        if len(self.frame) < 5:
            raise ValueError("Not enough training wells with formation surfaces.")
        xy = self.frame[["x", "y"]].to_numpy(dtype=np.float64)
        self.scale = np.where(xy.std(axis=0) < 1e-3, 1.0, xy.std(axis=0))
        self.tree = cKDTree(xy / self.scale)
        self.well_ids = self.frame["well"].to_numpy(dtype=str)
        self.xy = xy
        self.formations = self.frame[FORMATIONS].to_numpy(dtype=np.float64)

    def predict(
        self,
        xy_query: np.ndarray,
        exclude_well: str | None,
        k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        xy_query = np.atleast_2d(np.asarray(xy_query, dtype=np.float64))
        fetch = min(max(k + 5, k), len(self.formations))
        distances, indices = self.tree.query(
            xy_query / self.scale,
            k=fetch,
            workers=-1,
        )
        if fetch == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        if exclude_well is not None:
            distances = np.where(self.well_ids[indices] == exclude_well, np.inf, distances)
        order = np.argpartition(distances, min(k - 1, fetch - 1), axis=1)[:, :k]
        selected_distances = np.take_along_axis(distances, order, axis=1)
        selected_indices = np.take_along_axis(indices, order, axis=1)
        valid_distance = np.isfinite(selected_distances)
        weights = np.where(valid_distance, 1.0 / (selected_distances + 1e-3), 0.0)
        values = self.formations[selected_indices]
        valid_values = np.isfinite(values)
        values = np.where(valid_values, values, 0.0)
        weights = weights[:, :, None] * valid_values
        weight_sum = weights.sum(axis=1)
        prediction = (values * weights).sum(axis=1) / np.where(weight_sum > 0.0, weight_sum, 1.0)
        fallback = np.nanmedian(self.formations, axis=0)
        prediction = np.where(weight_sum > 0.0, prediction, fallback)
        nearest = np.where(valid_distance, selected_distances, np.inf).min(axis=1)
        return prediction.astype(np.float32), nearest.astype(np.float32)


def predict_well(
    horizontal: pd.DataFrame,
    well_id: str,
    imputer: FormationPlaneKNN,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    known = horizontal[horizontal["TVT_input"].notna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError("Well needs a known prefix and a hidden interval.")
    known_xy = known[["X", "Y"]].to_numpy(dtype=np.float64)
    evaluation_xy = evaluation[["X", "Y"]].to_numpy(dtype=np.float64)
    known_surfaces, known_distance = imputer.predict(known_xy, well_id)
    evaluation_surfaces, evaluation_distance = imputer.predict(evaluation_xy, well_id)
    known_tvt = pd.to_numeric(known["TVT_input"], errors="coerce").to_numpy(dtype=np.float64)
    known_z = pd.to_numeric(known["Z"], errors="coerce").to_numpy(dtype=np.float64)
    evaluation_z = pd.to_numeric(evaluation["Z"], errors="coerce").to_numpy(dtype=np.float64)

    candidates: dict[str, np.ndarray] = {}
    quality: dict[str, float] = {}
    known_scores: list[tuple[str, float]] = []
    for index, formation in enumerate(FORMATIONS):
        known_surface = known_surfaces[:, index].astype(np.float64)
        evaluation_surface = evaluation_surfaces[:, index].astype(np.float64)
        offset = float(np.nanmedian(known_tvt + known_z - known_surface))
        candidate = -evaluation_z + evaluation_surface + offset
        known_candidate = -known_z + known_surface + offset
        score = rmse(known_tvt, known_candidate)
        name = f"sp_{formation}"
        candidates[name] = candidate.astype(np.float64)
        quality[name] = score
        known_scores.append((name, score))

    matrix = np.vstack(list(candidates.values()))
    candidates["spatial_mean"] = np.nanmean(matrix, axis=0)
    weights = np.asarray([1.0 / max(score, 0.25) ** 2 for _, score in known_scores])
    weights = weights / weights.sum()
    candidates["spatial_weighted"] = np.sum(weights[:, None] * matrix, axis=0)
    best_name = min(known_scores, key=lambda item: item[1])[0]
    candidates["spatial_known_best"] = candidates[best_name].copy()
    candidates["flat"] = np.full(len(evaluation), float(known_tvt[-1]), dtype=np.float64)
    quality["nearest_distance"] = float(np.nanmedian(evaluation_distance))
    quality["known_nearest_distance"] = float(np.nanmedian(known_distance))
    quality["selected_formation"] = best_name
    return evaluation.index.to_numpy(dtype=np.int64), candidates, quality


def validate(
    data_dir: Path,
    imputer: FormationPlaneKNN,
    max_wells: int | None,
    report_path: Path,
    per_well_path: Path,
) -> dict[str, object]:
    paths = well_paths(data_dir, "train")
    if max_wells is not None:
        paths = paths[:max_wells]
    totals: dict[str, dict[str, float]] = {}
    rows: list[dict[str, object]] = []
    started = time.time()
    for position, path in enumerate(paths, start=1):
        well_id = path.name.split("__", 1)[0]
        horizontal = pd.read_csv(path)
        evaluation_indices, candidates, quality = predict_well(horizontal, well_id, imputer)
        target = pd.to_numeric(horizontal.loc[evaluation_indices, "TVT"], errors="coerce").to_numpy(dtype=np.float64)
        row: dict[str, object] = {
            "well": well_id,
            "rows": int(len(target)),
            "nearest_distance": quality["nearest_distance"],
            "selected_formation": quality["selected_formation"],
        }
        for method, prediction in candidates.items():
            score = rmse(target, prediction)
            row[method] = score
            state = totals.setdefault(method, {"sse": 0.0, "rows": 0.0})
            error = target - prediction
            state["sse"] += float(np.sum(error * error))
            state["rows"] += float(len(error))
        rows.append(row)
        if position == 1 or position % 100 == 0 or position == len(paths):
            print(f"Validated spatial {position}/{len(paths)} wells in {time.time() - started:.1f}s")

    per_well = pd.DataFrame(rows)
    summary: dict[str, dict[str, float]] = {}
    for method, state in totals.items():
        values = pd.to_numeric(per_well[method], errors="coerce")
        summary[method] = {
            "pooled_rmse": float(np.sqrt(state["sse"] / state["rows"])),
            "mean_well_rmse": float(values.mean()),
            "median_well_rmse": float(values.median()),
            "p90_well_rmse": float(values.quantile(0.9)),
        }
    report: dict[str, object] = {
        "method": "distance-weighted formation surface transfer with known-prefix offset",
        "wells_requested": len(paths),
        "wells_processed": len(rows),
        "rows_evaluated": int(sum(state["rows"] for state in totals.values()) / max(len(totals), 1)),
        "ranking": sorted(summary, key=lambda name: summary[name]["pooled_rmse"]),
        "methods": summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_well_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    per_well.to_csv(per_well_path, index=False)
    print(json.dumps(report, indent=2))
    return report


def create_submission(data_dir: Path, imputer: FormationPlaneKNN, method: str, output_path: Path) -> None:
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    prediction_by_id: dict[str, float] = {}
    for path in well_paths(data_dir, "test"):
        well_id = path.name.split("__", 1)[0]
        horizontal = pd.read_csv(path)
        evaluation_indices, candidates, _ = predict_well(horizontal, well_id, imputer)
        if method not in candidates:
            raise ValueError(f"Unknown spatial method {method!r}: {sorted(candidates)}")
        for index, value in zip(evaluation_indices, candidates[method]):
            prediction_by_id[f"{well_id}_{index}"] = float(value)
    submission = sample[["id"]].copy()
    submission["tvt"] = submission["id"].astype(str).map(prediction_by_id)
    if submission["tvt"].isna().any():
        raise ValueError("Spatial submission has missing IDs.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(json.dumps({"method": method, "output": str(output_path), "rows": len(submission)}))


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    train_paths = well_paths(data_dir, "train")
    train_wells = [path.name.split("__", 1)[0] for path in train_paths]
    imputer = FormationPlaneKNN(data_dir, train_wells)
    report = None
    if args.mode in {"validate", "both"}:
        report = validate(
            data_dir,
            imputer,
            args.max_wells,
            Path(args.report),
            Path(args.per_well_report),
        )
    method = str(report["ranking"][0]) if report else "spatial_weighted"
    if args.mode in {"submit", "both"}:
        create_submission(data_dir, imputer, method, Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
