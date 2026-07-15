from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import (  # noqa: E402
    COMPETITION,
    typewell_path,
    well_paths,
)
from kaggle_portfolio.rogii_multiseed import (  # noqa: E402
    predict_candidates as predict_v004_candidates,
)


FORMATIONS = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")
DENSE_K_VALUES = (10, 20, 40)
DENSE_SAMPLES_PER_WELL = 60
SPATIAL_BLEND_PENALTY = 0.3
SPATIAL_BLEND_METHODS = [
    "v004_robust_blend",
    "dense10_EGFDL_late",
    "dense20_EGFDL_late",
    "dense40_ASTNL_full",
    "dense40_EGFDL_late",
]
SPATIAL_BLEND_WEIGHTS = {
    "v004_robust_blend": 0.7892568554825253,
    "dense10_EGFDL_late": 0.08328138616385486,
    "dense20_EGFDL_late": 0.07310461802798637,
    "dense40_ASTNL_full": 0.017674234004392626,
    "dense40_EGFDL_late": 0.03668290632124088,
}
SPATIAL_REPORT_METHODS = [*SPATIAL_BLEND_METHODS, "v005_spatial_blend"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII cross-well dense formation-surface blend."
    )
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
        help="Extracted ROGII competition data directory.",
    )
    parser.add_argument("--mode", choices=["validate", "submit", "both"], default="both")
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument(
        "--output",
        default="outputs/submissions/rogii_v005_spatial_blend.csv",
    )
    parser.add_argument(
        "--report",
        default="reports/rogii_spatial_blend_validation.json",
    )
    parser.add_argument(
        "--per-well-report",
        default="reports/rogii_spatial_blend_per_well.csv",
    )
    return parser.parse_args()


class DenseSurfaceKNN:
    def __init__(
        self,
        train_paths: list[Path],
        samples_per_well: int = DENSE_SAMPLES_PER_WELL,
    ) -> None:
        xy_parts = []
        value_parts = []
        well_parts = []
        for path in train_paths:
            frame = pd.read_csv(path, usecols=["X", "Y", *FORMATIONS]).dropna()
            if frame.empty:
                continue
            indices = np.linspace(
                0,
                len(frame) - 1,
                min(samples_per_well, len(frame)),
                dtype=int,
            )
            sample = frame.iloc[indices]
            xy_parts.append(sample[["X", "Y"]].to_numpy(dtype=np.float64))
            value_parts.append(sample[list(FORMATIONS)].to_numpy(dtype=np.float64))
            well = path.name.split("__", 1)[0]
            well_parts.extend([well] * len(sample))
        if not xy_parts:
            raise ValueError("No training formation surfaces were found.")
        self.xy = np.concatenate(xy_parts)
        self.values = np.concatenate(value_parts)
        self.wells = np.asarray(well_parts, dtype=str)
        self.scale = np.where(
            self.xy.std(axis=0) < 1e-6,
            1.0,
            self.xy.std(axis=0),
        )
        self.tree = cKDTree(self.xy / self.scale)

    def predict_all_k(
        self,
        query: np.ndarray,
        exclude_well: str,
    ) -> dict[int, np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        result_parts = {k: [] for k in DENSE_K_VALUES}
        fetch = min(max(DENSE_K_VALUES) + DENSE_SAMPLES_PER_WELL + 20, len(self.xy))
        for start in range(0, len(query), 2048):
            chunk = query[start : start + 2048]
            distances, indices = self.tree.query(
                chunk / self.scale,
                k=fetch,
                workers=-1,
            )
            if fetch == 1:
                distances = distances[:, None]
                indices = indices[:, None]
            distances = np.where(self.wells[indices] == exclude_well, np.inf, distances)
            order = np.argsort(distances, axis=1)
            for k in DENSE_K_VALUES:
                selected = order[:, :k]
                selected_distances = np.take_along_axis(distances, selected, axis=1)
                selected_indices = np.take_along_axis(indices, selected, axis=1)
                valid = np.isfinite(selected_distances)
                weights = np.where(valid, 1.0 / (selected_distances + 1e-3), 0.0)
                weight_sum = weights.sum(axis=1, keepdims=True)
                prediction = (
                    self.values[selected_indices] * weights[:, :, None]
                ).sum(axis=1) / np.maximum(weight_sum, 1e-12)
                result_parts[k].append(prediction)
        return {k: np.concatenate(parts) for k, parts in result_parts.items()}


def prefix_offsets(residual: np.ndarray) -> dict[str, float]:
    return {
        "full": float(np.median(residual)),
        "late": float(np.median(residual[max(0, len(residual) - 50) :])),
    }


def predict_dense_candidates(
    horizontal: pd.DataFrame,
    well: str,
    imputer: DenseSurfaceKNN,
) -> dict[str, np.ndarray]:
    known = horizontal[horizontal["TVT_input"].notna()]
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError("Well needs a known prefix and hidden evaluation rows.")
    known_surfaces = imputer.predict_all_k(
        known[["X", "Y"]].to_numpy(dtype=np.float64),
        well,
    )
    evaluation_surfaces = imputer.predict_all_k(
        evaluation[["X", "Y"]].to_numpy(dtype=np.float64),
        well,
    )
    known_tvt = pd.to_numeric(known["TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    known_z = pd.to_numeric(known["Z"], errors="coerce").to_numpy(dtype=np.float64)
    evaluation_z = pd.to_numeric(evaluation["Z"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    candidates: dict[str, np.ndarray] = {}
    for k, formation, offset_name in (
        (10, "EGFDL", "late"),
        (20, "EGFDL", "late"),
        (40, "ASTNL", "full"),
        (40, "EGFDL", "late"),
    ):
        formation_index = FORMATIONS.index(formation)
        residual = known_tvt + known_z - known_surfaces[k][:, formation_index]
        offset = prefix_offsets(residual)[offset_name]
        name = f"dense{k}_{formation}_{offset_name}"
        candidates[name] = (
            -evaluation_z + evaluation_surfaces[k][:, formation_index] + offset
        )
    return candidates


def spatial_fixed_blend(candidates: dict[str, np.ndarray]) -> np.ndarray:
    prediction = np.zeros_like(candidates["v004_robust_blend"], dtype=np.float64)
    for name in SPATIAL_BLEND_METHODS:
        prediction += SPATIAL_BLEND_WEIGHTS[name] * candidates[name]
    return prediction


def predict_candidates(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
    well: str,
    imputer: DenseSurfaceKNN,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    evaluation_indices, v004 = predict_v004_candidates(horizontal, typewell)
    candidates = {
        "v004_robust_blend": np.asarray(
            v004["v004_robust_blend"],
            dtype=np.float64,
        )
    }
    candidates.update(predict_dense_candidates(horizontal, well, imputer))
    candidates["v005_spatial_blend"] = spatial_fixed_blend(candidates)
    fallback = candidates["v004_robust_blend"]
    for name, values in candidates.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values = values.copy()
            values[invalid] = fallback[invalid]
            candidates[name] = values
    return evaluation_indices, candidates


def baseline_weight_vector() -> np.ndarray:
    weights = np.zeros(len(SPATIAL_BLEND_METHODS), dtype=np.float64)
    weights[0] = 1.0
    return weights


def solve_regularized_weights(gram: np.ndarray) -> np.ndarray:
    baseline = baseline_weight_vector()
    scale = max(float(np.trace(gram)) / len(SPATIAL_BLEND_METHODS), 1.0)
    result = minimize(
        lambda weights: float(weights @ gram @ weights) / scale
        + SPATIAL_BLEND_PENALTY * float(np.sum((weights - baseline) ** 2)),
        baseline,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(SPATIAL_BLEND_METHODS),
        constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def gram_rmse(gram: np.ndarray, rows: float, weights: np.ndarray) -> float:
    return float(np.sqrt(weights @ gram @ weights / rows))


def weight_audit(grams: np.ndarray, rows: np.ndarray) -> dict[str, object]:
    indices = np.arange(len(grams))
    baseline = baseline_weight_vector()
    discovery = indices % 4 == 0
    holdout = ~discovery
    discovery_weights = solve_regularized_weights(grams[discovery].sum(axis=0))
    holdout_gram = grams[holdout].sum(axis=0)
    holdout_rows = float(rows[holdout].sum())

    fold_results = []
    oof_sse = 0.0
    oof_rows = 0.0
    fold_ids = indices % 5
    for fold in range(5):
        train = fold_ids != fold
        valid = fold_ids == fold
        weights = solve_regularized_weights(grams[train].sum(axis=0))
        valid_gram = grams[valid].sum(axis=0)
        valid_rows = float(rows[valid].sum())
        value = gram_rmse(valid_gram, valid_rows, weights)
        baseline_value = gram_rmse(valid_gram, valid_rows, baseline)
        oof_sse += value * value * valid_rows
        oof_rows += valid_rows
        fold_results.append(
            {
                "fold": fold,
                "v005_rmse": value,
                "v004_rmse": baseline_value,
            }
        )

    fitted_weights = solve_regularized_weights(grams.sum(axis=0))
    fixed_weights = np.asarray(
        [SPATIAL_BLEND_WEIGHTS[name] for name in SPATIAL_BLEND_METHODS]
    )
    return {
        "penalty": SPATIAL_BLEND_PENALTY,
        "discovery_rule": "sorted well index modulo 4 equals 0",
        "discovery_wells": int(discovery.sum()),
        "holdout_wells": int(holdout.sum()),
        "holdout_v004_rmse": gram_rmse(holdout_gram, holdout_rows, baseline),
        "holdout_v005_rmse": gram_rmse(
            holdout_gram,
            holdout_rows,
            discovery_weights,
        ),
        "discovery_weights": dict(
            zip(SPATIAL_BLEND_METHODS, discovery_weights.tolist())
        ),
        "outer_folds": fold_results,
        "oof_rmse": float(np.sqrt(oof_sse / oof_rows)),
        "fitted_weights": dict(zip(SPATIAL_BLEND_METHODS, fitted_weights.tolist())),
        "fixed_weights": SPATIAL_BLEND_WEIGHTS,
        "max_fixed_weight_difference": float(np.max(np.abs(fitted_weights - fixed_weights))),
    }


def validate(
    data_dir: Path,
    imputer: DenseSurfaceKNN,
    max_wells: int | None,
    report_path: Path,
    per_well_path: Path,
) -> dict[str, object]:
    paths = well_paths(data_dir, "train")
    if max_wells is not None:
        paths = paths[:max_wells]
    totals = {
        name: {"sse": 0.0, "rows": 0}
        for name in SPATIAL_REPORT_METHODS
    }
    per_well_rows = []
    gram_rows = []
    row_counts = []
    started = time.time()

    for position, horizontal_path in enumerate(paths, start=1):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates = predict_candidates(
            horizontal,
            typewell,
            well,
            imputer,
        )
        target = pd.to_numeric(
            horizontal.loc[evaluation_indices, "TVT"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        valid = np.isfinite(target)
        target = target[valid]
        row: dict[str, object] = {"well": well, "rows": int(valid.sum())}
        for name in SPATIAL_REPORT_METHODS:
            prediction = candidates[name][valid]
            error = target - prediction
            method_rmse = float(np.sqrt(np.mean(error * error)))
            row[name] = method_rmse
            totals[name]["sse"] += float(error @ error)
            totals[name]["rows"] += len(error)
        errors = np.column_stack(
            [target - candidates[name][valid] for name in SPATIAL_BLEND_METHODS]
        )
        gram_rows.append(errors.T @ errors)
        row_counts.append(len(target))
        per_well_rows.append(row)
        if position == 1 or position % 50 == 0 or position == len(paths):
            print(f"Validated {position}/{len(paths)} wells in {time.time() - started:.1f}s")

    summary = {
        name: float(np.sqrt(state["sse"] / state["rows"]))
        for name, state in totals.items()
    }
    if len(gram_rows) >= 10:
        audit: dict[str, object] = weight_audit(
            np.stack(gram_rows),
            np.asarray(row_counts, dtype=np.float64),
        )
    else:
        audit = {
            "skipped": True,
            "reason": "Weight audit requires at least 10 wells.",
            "fixed_weights": SPATIAL_BLEND_WEIGHTS,
        }
    report: dict[str, object] = {
        "method": "cross-well dense formation-surface interpolation blended with v004",
        "source_note": (
            "Dense formation-surface transfer follows a public ROGII spatial-method family; "
            "target-well samples are excluded during validation, and candidate selection is "
            "confirmed on a pre-registered 579-well holdout."
        ),
        "data_dir": str(data_dir),
        "wells": len(per_well_rows),
        "rows": int(sum(row_counts)),
        "elapsed_seconds": time.time() - started,
        "samples_per_training_well": DENSE_SAMPLES_PER_WELL,
        "method_rmse": summary,
        "relative_improvement_vs_v004": float(
            1.0 - summary["v005_spatial_blend"] / summary["v004_robust_blend"]
        ),
        "weight_audit": audit,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_well_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(per_well_rows).to_csv(per_well_path, index=False)
    print(json.dumps(report, indent=2))
    return report


def create_submission(
    data_dir: Path,
    imputer: DenseSurfaceKNN,
    output_path: Path,
) -> dict[str, object]:
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    sample_ids = set(sample["id"].astype(str))
    prediction_by_id: dict[str, float] = {}
    for horizontal_path in well_paths(data_dir, "test"):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates = predict_candidates(
            horizontal,
            typewell,
            well,
            imputer,
        )
        for row_index, prediction in zip(
            evaluation_indices,
            candidates["v005_spatial_blend"],
        ):
            row_id = f"{well}_{row_index}"
            if row_id in sample_ids:
                prediction_by_id[row_id] = float(prediction)
    missing = [row_id for row_id in sample["id"].astype(str) if row_id not in prediction_by_id]
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} submission rows.")
    submission = sample[["id"]].copy()
    submission["tvt"] = submission["id"].astype(str).map(prediction_by_id).astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    result = {
        "method": "v005_spatial_blend",
        "output": str(output_path),
        "rows": int(len(submission)),
        "missing_ids": len(missing),
        "prediction_min": float(submission["tvt"].min()),
        "prediction_max": float(submission["tvt"].max()),
        "prediction_mean": float(submission["tvt"].mean()),
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)
    imputer = DenseSurfaceKNN(well_paths(data_dir, "train"))
    if args.mode in {"validate", "both"}:
        validate(
            data_dir,
            imputer,
            args.max_wells,
            Path(args.report),
            Path(args.per_well_report),
        )
    if args.mode in {"submit", "both"}:
        create_submission(data_dir, imputer, Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
