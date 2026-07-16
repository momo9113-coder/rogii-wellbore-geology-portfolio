from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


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
from kaggle_portfolio.rogii_spatial_blend import (  # noqa: E402
    DENSE_K_VALUES,
    DENSE_SAMPLES_PER_WELL,
    FORMATIONS,
    SPATIAL_BLEND_METHODS,
    SPATIAL_BLEND_WEIGHTS,
    DenseSurfaceKNN,
    prefix_offsets,
    spatial_fixed_blend,
)


PSEUDO_TRAIN_FRACTION = 0.60
GATE_ALPHA_BOUNDS = (0.0, 1.5)
GATE_FEATURE_NAMES = (
    "pseudo_alpha",
    "pseudo_log_rmse_ratio",
    "prefix_log_scale",
    "evaluation_log_neighbor_distance",
    "evaluation_log_spatial_disagreement",
)
GATE_COEFFICIENTS = np.asarray(
    [
        1.79454807196045,
        0.05159036225167593,
        0.008189708837257047,
        -0.2091221585695501,
        -0.1477518863943174,
        -0.23064689014970585,
    ],
    dtype=np.float64,
)
GATE_MEDIANS = np.asarray(
    [
        1.7220827869730186,
        -0.148698319958891,
        2.0505924412976966,
        0.013666357456420461,
        1.4775241943820492,
    ],
    dtype=np.float64,
)
GATE_MEANS = np.asarray(
    [
        1.2086678751646582,
        -0.0874184861481298,
        2.087812837696181,
        0.01722417414983571,
        1.5594907514660903,
    ],
    dtype=np.float64,
)
GATE_SCALES = np.asarray(
    [
        0.8625696755614685,
        0.43230036495899243,
        0.5642735027741705,
        0.012994580559986604,
        0.5808021078742832,
    ],
    dtype=np.float64,
)
GATE_SPATIAL_CONFIGS = (
    (10, "EGFDL", "late"),
    (20, "EGFDL", "late"),
    (40, "ASTNL", "full"),
    (40, "EGFDL", "late"),
)
GATE_REPORT_METHODS = (
    "v004_robust_blend",
    "v005_spatial_blend",
    "v006_reliability_gate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII reliability-gated spatial particle blend."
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
        default="outputs/submissions/rogii_v006_reliability_gate.csv",
    )
    parser.add_argument(
        "--report",
        default="reports/rogii_spatial_gate_validation.json",
    )
    parser.add_argument(
        "--per-well-report",
        default="reports/rogii_spatial_gate_per_well.csv",
    )
    return parser.parse_args()


class ReliabilityDenseSurfaceKNN(DenseSurfaceKNN):
    def __init__(
        self,
        train_paths: list[Path],
        samples_per_well: int = DENSE_SAMPLES_PER_WELL,
    ) -> None:
        super().__init__(train_paths, samples_per_well)
        self.samples_per_well = samples_per_well

    def predict_with_distance(
        self,
        query: np.ndarray,
        exclude_well: str,
    ) -> tuple[dict[int, np.ndarray], np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        prediction_parts = {k: [] for k in DENSE_K_VALUES}
        k20_distance_parts = []
        fetch = min(max(DENSE_K_VALUES) + self.samples_per_well + 20, len(self.xy))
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
                if not np.isfinite(selected_distances).all():
                    raise RuntimeError(f"Insufficient non-target neighbors for k={k}.")
                if np.any(self.wells[selected_indices] == exclude_well):
                    raise RuntimeError("Target-well formation leakage detected.")
                weights = 1.0 / (selected_distances + 1e-3)
                weight_sum = weights.sum(axis=1, keepdims=True)
                prediction = (
                    self.values[selected_indices] * weights[:, :, None]
                ).sum(axis=1) / weight_sum
                prediction_parts[k].append(prediction)
                if k == 20:
                    k20_distance_parts.append(
                        np.sum(weights * selected_distances, axis=1)
                        / weight_sum[:, 0]
                    )
        return (
            {k: np.concatenate(parts) for k, parts in prediction_parts.items()},
            np.concatenate(k20_distance_parts),
        )


def robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(target) - np.asarray(prediction)
    return float(np.sqrt(np.mean(error * error)))


def dense_predictions(
    known_tvt: np.ndarray,
    known_z: np.ndarray,
    prediction_z: np.ndarray,
    known_surfaces: dict[int, np.ndarray],
    prediction_surfaces: dict[int, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    predictions = {}
    residuals = {}
    for k, formation, offset_name in GATE_SPATIAL_CONFIGS:
        formation_index = FORMATIONS.index(formation)
        residual = known_tvt + known_z - known_surfaces[k][:, formation_index]
        offset = prefix_offsets(residual)[offset_name]
        name = f"dense{k}_{formation}_{offset_name}"
        predictions[name] = (
            -prediction_z + prediction_surfaces[k][:, formation_index] + offset
        )
        residuals[name] = residual
    return predictions, residuals


def gate_alpha(feature_values: np.ndarray) -> float:
    values = np.asarray(feature_values, dtype=np.float64)
    values = np.where(np.isfinite(values), values, GATE_MEDIANS)
    standardized = (values - GATE_MEANS) / GATE_SCALES
    raw_alpha = GATE_COEFFICIENTS[0] + float(GATE_COEFFICIENTS[1:] @ standardized)
    return float(np.clip(raw_alpha, *GATE_ALPHA_BOUNDS))


def predict_candidates(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
    well: str,
    imputer: ReliabilityDenseSurfaceKNN,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    known_mask = horizontal["TVT_input"].notna().to_numpy()
    evaluation_mask = ~known_mask
    known_indices = horizontal.index.to_numpy()[known_mask]
    expected_evaluation_indices = horizontal.index.to_numpy()[evaluation_mask]
    known_count = int(known_mask.sum())
    if known_count < 20 or not evaluation_mask.any():
        raise ValueError("Well needs a known prefix and hidden evaluation rows.")

    surfaces, k20_distance = imputer.predict_with_distance(
        horizontal[["X", "Y"]].to_numpy(dtype=np.float64),
        well,
    )
    known_surfaces = {k: values[known_mask] for k, values in surfaces.items()}
    evaluation_surfaces = {k: values[evaluation_mask] for k, values in surfaces.items()}

    evaluation_indices, v004_candidates = predict_v004_candidates(horizontal, typewell)
    if not np.array_equal(evaluation_indices, expected_evaluation_indices):
        raise RuntimeError(f"Evaluation index mismatch for {well}.")
    v004 = np.asarray(v004_candidates["v004_robust_blend"], dtype=np.float64)
    known = horizontal.loc[known_indices]
    evaluation = horizontal.loc[evaluation_indices]
    known_tvt = known["TVT_input"].to_numpy(dtype=np.float64)
    known_z = known["Z"].to_numpy(dtype=np.float64)
    evaluation_z = evaluation["Z"].to_numpy(dtype=np.float64)
    spatial, residuals = dense_predictions(
        known_tvt,
        known_z,
        evaluation_z,
        known_surfaces,
        evaluation_surfaces,
    )
    candidates = {"v004_robust_blend": v004, **spatial}
    v005 = spatial_fixed_blend(candidates)

    cut = int(np.floor(PSEUDO_TRAIN_FRACTION * known_count))
    cut = min(max(cut, 10), known_count - 10)
    pseudo_indices = known_indices[cut:]
    pseudo_frame = horizontal.copy()
    pseudo_frame.loc[pseudo_indices, "TVT_input"] = np.nan
    pseudo_all_indices, pseudo_v004_candidates = predict_v004_candidates(
        pseudo_frame,
        typewell,
    )
    pseudo_positions = np.searchsorted(pseudo_all_indices, pseudo_indices)
    if not np.array_equal(pseudo_all_indices[pseudo_positions], pseudo_indices):
        raise RuntimeError(f"Pseudo-validation index mismatch for {well}.")
    pseudo_v004 = np.asarray(
        pseudo_v004_candidates["v004_robust_blend"],
        dtype=np.float64,
    )[pseudo_positions]
    pseudo_spatial, _ = dense_predictions(
        known_tvt[:cut],
        known_z[:cut],
        known_z[cut:],
        {k: values[:cut] for k, values in known_surfaces.items()},
        {k: values[cut:] for k, values in known_surfaces.items()},
    )
    pseudo_candidates = {"v004_robust_blend": pseudo_v004, **pseudo_spatial}
    pseudo_v005 = spatial_fixed_blend(pseudo_candidates)
    pseudo_target = known_tvt[cut:]
    pseudo_error_v004 = pseudo_target - pseudo_v004
    pseudo_delta = pseudo_v005 - pseudo_v004
    denominator = float(pseudo_delta @ pseudo_delta)
    pseudo_alpha = (
        float((pseudo_error_v004 @ pseudo_delta) / denominator)
        if denominator > 1e-12
        else 1.0
    )
    pseudo_alpha = float(np.clip(pseudo_alpha, 0.0, 2.0))
    pseudo_log_rmse_ratio = float(
        np.log(
            (rmse(pseudo_target, pseudo_v005) + 1e-6)
            / (rmse(pseudo_target, pseudo_v004) + 1e-6)
        )
    )

    spatial_weights = np.asarray(
        [SPATIAL_BLEND_WEIGHTS[name] for name in SPATIAL_BLEND_METHODS[1:]],
        dtype=np.float64,
    )
    spatial_weights /= spatial_weights.sum()
    weighted_prefix_scale = float(
        spatial_weights
        @ np.asarray(
            [robust_scale(residuals[name]) for name in SPATIAL_BLEND_METHODS[1:]],
            dtype=np.float64,
        )
    )
    prefix_log_scale = float(np.log1p(max(weighted_prefix_scale, 0.0)))
    evaluation_log_neighbor_distance = float(
        np.log1p(max(float(np.mean(k20_distance[evaluation_mask])), 0.0))
    )
    spatial_matrix = np.column_stack(
        [spatial[name] for name in SPATIAL_BLEND_METHODS[1:]]
    )
    evaluation_log_spatial_disagreement = float(
        np.log1p(max(float(np.mean(np.std(spatial_matrix, axis=1))), 0.0))
    )
    features = np.asarray(
        [
            pseudo_alpha,
            pseudo_log_rmse_ratio,
            prefix_log_scale,
            evaluation_log_neighbor_distance,
            evaluation_log_spatial_disagreement,
        ],
        dtype=np.float64,
    )
    alpha = gate_alpha(features)
    v006 = v004 + alpha * (v005 - v004)

    candidates["v005_spatial_blend"] = v005
    candidates["v006_reliability_gate"] = v006
    fallback = candidates["v004_robust_blend"]
    for name, values in candidates.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values = values.copy()
            values[invalid] = fallback[invalid]
            candidates[name] = values
    diagnostics = {
        **dict(zip(GATE_FEATURE_NAMES, features.tolist())),
        "gate_alpha": alpha,
        "pseudo_v004_rmse": rmse(pseudo_target, pseudo_v004),
        "pseudo_v005_rmse": rmse(pseudo_target, pseudo_v005),
    }
    return evaluation_indices, candidates, diagnostics


def validate(
    data_dir: Path,
    imputer: ReliabilityDenseSurfaceKNN,
    max_wells: int | None,
    report_path: Path,
    per_well_path: Path,
) -> dict[str, object]:
    paths = well_paths(data_dir, "train")
    if max_wells is not None:
        paths = paths[:max_wells]
    totals = {name: {"sse": 0.0, "rows": 0} for name in GATE_REPORT_METHODS}
    per_well_rows = []
    started = time.time()
    for position, horizontal_path in enumerate(paths, start=1):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates, diagnostics = predict_candidates(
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
        row: dict[str, object] = {
            "well": well,
            "rows": int(valid.sum()),
            **diagnostics,
        }
        for name in GATE_REPORT_METHODS:
            prediction = candidates[name][valid]
            error = target - prediction
            method_rmse = float(np.sqrt(np.mean(error * error)))
            row[name] = method_rmse
            totals[name]["sse"] += float(error @ error)
            totals[name]["rows"] += len(error)
        per_well_rows.append(row)
        if position == 1 or position % 25 == 0 or position == len(paths):
            print(
                f"Validated {position}/{len(paths)} wells in {time.time() - started:.1f}s",
                flush=True,
            )

    method_rmse = {
        name: float(np.sqrt(state["sse"] / state["rows"]))
        for name, state in totals.items()
    }
    alphas = np.asarray([row["gate_alpha"] for row in per_well_rows], dtype=np.float64)
    report: dict[str, object] = {
        "method": "reliability-gated cross-well spatial and particle blend",
        "data_dir": str(data_dir),
        "wells": len(per_well_rows),
        "rows": int(sum(row["rows"] for row in per_well_rows)),
        "elapsed_seconds": time.time() - started,
        "target_safety": {
            "gate_features_use_only_tvt_input": True,
            "target_well_excluded_from_spatial_knn": True,
            "pseudo_train_fraction": PSEUDO_TRAIN_FRACTION,
        },
        "gate": {
            "model_class": "ridge-regularized linear well gate",
            "feature_names": list(GATE_FEATURE_NAMES),
            "alpha_bounds": list(GATE_ALPHA_BOUNDS),
            "alpha_min": float(alphas.min()),
            "alpha_mean": float(alphas.mean()),
            "alpha_max": float(alphas.max()),
            "alpha_clipped_low_count": int(np.sum(alphas <= GATE_ALPHA_BOUNDS[0] + 1e-12)),
            "alpha_clipped_high_count": int(np.sum(alphas >= GATE_ALPHA_BOUNDS[1] - 1e-12)),
        },
        "method_rmse": method_rmse,
        "improvement_vs_v005": float(
            method_rmse["v005_spatial_blend"]
            - method_rmse["v006_reliability_gate"]
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_well_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(per_well_rows).to_csv(per_well_path, index=False)
    print(json.dumps(report, indent=2))
    return report


def create_submission(
    data_dir: Path,
    imputer: ReliabilityDenseSurfaceKNN,
    output_path: Path,
) -> dict[str, object]:
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    sample_ids = set(sample["id"].astype(str))
    prediction_by_id: dict[str, float] = {}
    gate_rows = []
    for horizontal_path in well_paths(data_dir, "test"):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates, diagnostics = predict_candidates(
            horizontal,
            typewell,
            well,
            imputer,
        )
        gate_rows.append({"well": well, **diagnostics})
        for row_index, prediction in zip(
            evaluation_indices,
            candidates["v006_reliability_gate"],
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
        "method": "v006_reliability_gate",
        "output": str(output_path),
        "rows": int(len(submission)),
        "missing_ids": len(missing),
        "prediction_min": float(submission["tvt"].min()),
        "prediction_max": float(submission["tvt"].max()),
        "prediction_mean": float(submission["tvt"].mean()),
        "gate_wells": gate_rows,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)
    imputer = ReliabilityDenseSurfaceKNN(well_paths(data_dir, "train"))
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
