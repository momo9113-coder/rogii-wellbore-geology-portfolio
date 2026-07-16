from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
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
    prefix_offsets,
)


PSEUDO_TRAIN_FRACTION = 0.60
SPATIAL_CONFIGS = (
    (10, "EGFDL", "late"),
    (20, "EGFDL", "late"),
    (40, "ASTNL", "full"),
    (40, "EGFDL", "late"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate target-safe, well-level reliability features for ROGII v006."
    )
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
        help="Extracted ROGII competition data directory.",
    )
    parser.add_argument(
        "--partition",
        choices=("discovery", "holdout", "all"),
        default="discovery",
        help="The frozen sorted-well partition to process.",
    )
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument(
        "--output",
        default="data/interim/rogii_v006_discovery_features.csv",
    )
    return parser.parse_args()


class DiagnosticDenseSurfaceKNN:
    """The v005 interpolator with target-safe reliability diagnostics."""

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
        self.scale = np.where(self.xy.std(axis=0) < 1e-6, 1.0, self.xy.std(axis=0))
        self.tree = cKDTree(self.xy / self.scale)
        self.samples_per_well = samples_per_well

    def query(
        self,
        query: np.ndarray,
        exclude_well: str,
    ) -> dict[int, dict[str, np.ndarray]]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        result_parts: dict[int, dict[str, list[np.ndarray]]] = {
            k: {
                "prediction": [],
                "variance": [],
                "distance_mean": [],
                "distance_max": [],
                "effective_neighbors": [],
                "nearest_source_fraction": [],
            }
            for k in DENSE_K_VALUES
        }
        fetch = min(
            max(DENSE_K_VALUES) + self.samples_per_well + 20,
            len(self.xy),
        )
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
                selected_wells = self.wells[selected_indices]
                if np.any(selected_wells == exclude_well):
                    raise RuntimeError("Target-well formation leakage detected.")
                weights = 1.0 / (selected_distances + 1e-3)
                weight_sum = weights.sum(axis=1, keepdims=True)
                selected_values = self.values[selected_indices]
                prediction = (
                    selected_values * weights[:, :, None]
                ).sum(axis=1) / weight_sum
                variance = (
                    (selected_values - prediction[:, None, :]) ** 2
                    * weights[:, :, None]
                ).sum(axis=1) / weight_sum
                normalized_weights = weights / weight_sum
                effective_neighbors = 1.0 / np.sum(normalized_weights**2, axis=1)
                nearest_source_fraction = np.mean(
                    selected_wells == selected_wells[:, :1],
                    axis=1,
                )
                parts = result_parts[k]
                parts["prediction"].append(prediction)
                parts["variance"].append(variance)
                parts["distance_mean"].append(
                    np.sum(normalized_weights * selected_distances, axis=1)
                )
                parts["distance_max"].append(selected_distances[:, -1])
                parts["effective_neighbors"].append(effective_neighbors)
                parts["nearest_source_fraction"].append(nearest_source_fraction)
        return {
            k: {name: np.concatenate(parts) for name, parts in metrics.items()}
            for k, metrics in result_parts.items()
        }


def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(target) - np.asarray(prediction)
    return float(np.sqrt(np.mean(error * error)))


def robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def summarize(features: dict[str, object], name: str, values: np.ndarray) -> None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        features[f"{name}_mean"] = np.nan
        features[f"{name}_p90"] = np.nan
        return
    features[f"{name}_mean"] = float(np.mean(values))
    features[f"{name}_p90"] = float(np.quantile(values, 0.90))


def span(values: pd.Series | np.ndarray) -> float:
    numeric = np.asarray(values, dtype=np.float64)
    finite = numeric[np.isfinite(numeric)]
    return float(finite.max() - finite.min()) if finite.size else 0.0


def blend_predictions(
    v004: np.ndarray,
    spatial: dict[str, np.ndarray],
) -> np.ndarray:
    result = SPATIAL_BLEND_WEIGHTS["v004_robust_blend"] * np.asarray(v004)
    for name in SPATIAL_BLEND_METHODS[1:]:
        result = result + SPATIAL_BLEND_WEIGHTS[name] * spatial[name]
    return np.asarray(result, dtype=np.float64)


def spatial_predictions(
    known_tvt: np.ndarray,
    known_z: np.ndarray,
    prediction_z: np.ndarray,
    known_details: dict[int, dict[str, np.ndarray]],
    prediction_details: dict[int, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    predictions: dict[str, np.ndarray] = {}
    residuals: dict[str, np.ndarray] = {}
    for k, formation, offset_name in SPATIAL_CONFIGS:
        formation_index = FORMATIONS.index(formation)
        residual = (
            known_tvt
            + known_z
            - known_details[k]["prediction"][:, formation_index]
        )
        offset = prefix_offsets(residual)[offset_name]
        name = f"dense{k}_{formation}_{offset_name}"
        predictions[name] = (
            -prediction_z
            + prediction_details[k]["prediction"][:, formation_index]
            + offset
        )
        residuals[name] = residual
    return predictions, residuals


def feature_row(
    horizontal_path: Path,
    well_index: int,
    imputer: DiagnosticDenseSurfaceKNN,
) -> dict[str, object]:
    well = horizontal_path.name.split("__", 1)[0]
    horizontal = pd.read_csv(horizontal_path)
    typewell = pd.read_csv(typewell_path(horizontal_path))

    # The full training target is intentionally destroyed before any feature code runs.
    if "TVT" in horizontal:
        horizontal["TVT"] = np.nan
    known_mask = horizontal["TVT_input"].notna().to_numpy()
    evaluation_mask = ~known_mask
    known_indices = horizontal.index.to_numpy()[known_mask]
    evaluation_indices_expected = horizontal.index.to_numpy()[evaluation_mask]
    known_count = int(known_mask.sum())
    if known_count < 20 or not evaluation_mask.any():
        raise ValueError(f"Well {well} lacks a usable prefix or evaluation interval.")

    details = imputer.query(horizontal[["X", "Y"]].to_numpy(dtype=np.float64), well)
    known_details = {
        k: {name: values[known_mask] for name, values in metrics.items()}
        for k, metrics in details.items()
    }
    evaluation_details = {
        k: {name: values[evaluation_mask] for name, values in metrics.items()}
        for k, metrics in details.items()
    }

    evaluation_indices, v004_candidates = predict_v004_candidates(horizontal, typewell)
    if not np.array_equal(evaluation_indices, evaluation_indices_expected):
        raise RuntimeError(f"Evaluation index mismatch for {well}.")
    v004 = np.asarray(v004_candidates["v004_robust_blend"], dtype=np.float64)

    known = horizontal.loc[known_indices]
    evaluation = horizontal.loc[evaluation_indices]
    known_tvt = known["TVT_input"].to_numpy(dtype=np.float64)
    known_z = known["Z"].to_numpy(dtype=np.float64)
    evaluation_z = evaluation["Z"].to_numpy(dtype=np.float64)
    spatial, residuals = spatial_predictions(
        known_tvt,
        known_z,
        evaluation_z,
        known_details,
        evaluation_details,
    )
    v005 = blend_predictions(v004, spatial)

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
    pseudo_known_details = {
        k: {name: values[:cut] for name, values in metrics.items()}
        for k, metrics in known_details.items()
    }
    pseudo_prediction_details = {
        k: {name: values[cut:] for name, values in metrics.items()}
        for k, metrics in known_details.items()
    }
    pseudo_spatial, _ = spatial_predictions(
        known_tvt[:cut],
        known_z[:cut],
        known_z[cut:],
        pseudo_known_details,
        pseudo_prediction_details,
    )
    pseudo_v005 = blend_predictions(pseudo_v004, pseudo_spatial)
    pseudo_target = known_tvt[cut:]

    features: dict[str, object] = {
        "well_index": well_index,
        "well": well,
        "known_rows": known_count,
        "evaluation_rows": int(evaluation_mask.sum()),
        "pseudo_rows": int(len(pseudo_target)),
        "known_md_span": span(known["MD"]),
        "evaluation_md_span": span(evaluation["MD"]),
        "known_z_span": span(known["Z"]),
        "evaluation_z_span": span(evaluation["Z"]),
        "known_xy_displacement": float(
            np.linalg.norm(
                known[["X", "Y"]].iloc[-1].to_numpy(dtype=np.float64)
                - known[["X", "Y"]].iloc[0].to_numpy(dtype=np.float64)
            )
        ),
        "evaluation_xy_displacement": float(
            np.linalg.norm(
                evaluation[["X", "Y"]].iloc[-1].to_numpy(dtype=np.float64)
                - evaluation[["X", "Y"]].iloc[0].to_numpy(dtype=np.float64)
            )
        ),
        "known_gr_missing_fraction": float(known["GR"].isna().mean()),
        "evaluation_gr_missing_fraction": float(evaluation["GR"].isna().mean()),
    }

    pseudo_error_v004 = pseudo_target - pseudo_v004
    pseudo_error_v005 = pseudo_target - pseudo_v005
    pseudo_delta = pseudo_v005 - pseudo_v004
    denominator = float(pseudo_delta @ pseudo_delta)
    pseudo_alpha = (
        float((pseudo_error_v004 @ pseudo_delta) / denominator)
        if denominator > 1e-12
        else 1.0
    )
    features.update(
        {
            "pseudo_v004_rmse": rmse(pseudo_target, pseudo_v004),
            "pseudo_v005_rmse": rmse(pseudo_target, pseudo_v005),
            "pseudo_rmse_gain": rmse(pseudo_target, pseudo_v004)
            - rmse(pseudo_target, pseudo_v005),
            "pseudo_v004_bias": float(np.mean(pseudo_error_v004)),
            "pseudo_v005_bias": float(np.mean(pseudo_error_v005)),
            "pseudo_delta_rmse": float(np.sqrt(np.mean(pseudo_delta**2))),
            "pseudo_delta_mean": float(np.mean(pseudo_delta)),
            "pseudo_delta_end": float(np.mean(pseudo_delta[-min(50, len(pseudo_delta)) :])),
            "pseudo_alpha_opt": pseudo_alpha,
            "pseudo_alpha_clip_0_2": float(np.clip(pseudo_alpha, 0.0, 2.0)),
        }
    )

    evaluation_delta = v005 - v004
    summarize(features, "evaluation_v005_delta", evaluation_delta)
    features["evaluation_v005_delta_rmse"] = float(
        np.sqrt(np.mean(evaluation_delta**2))
    )
    features["evaluation_v005_delta_end"] = float(
        np.mean(evaluation_delta[-min(100, len(evaluation_delta)) :])
    )

    v004_matrix = np.column_stack(
        [
            values
            for name, values in v004_candidates.items()
            if name != "v004_robust_blend"
        ]
    )
    summarize(features, "evaluation_v004_disagreement", np.std(v004_matrix, axis=1))
    spatial_matrix = np.column_stack([spatial[name] for name in SPATIAL_BLEND_METHODS[1:]])
    summarize(features, "evaluation_spatial_disagreement", np.std(spatial_matrix, axis=1))

    normalized_spatial_weights = np.asarray(
        [SPATIAL_BLEND_WEIGHTS[name] for name in SPATIAL_BLEND_METHODS[1:]],
        dtype=np.float64,
    )
    normalized_spatial_weights /= normalized_spatial_weights.sum()
    prefix_metrics = {
        "residual_robust_scale": [],
        "residual_rmse": [],
        "offset_shift": [],
        "residual_drift": [],
    }
    for name, weight in zip(SPATIAL_BLEND_METHODS[1:], normalized_spatial_weights):
        residual = residuals[name]
        _, _, offset_name = next(
            config
            for config in SPATIAL_CONFIGS
            if f"dense{config[0]}_{config[1]}_{config[2]}" == name
        )
        full_offset = prefix_offsets(residual)[offset_name]
        train_offset = prefix_offsets(residual[:cut])[offset_name]
        centered = residual - full_offset
        drift = float(
            np.median(residual[-min(50, len(residual)) :])
            - np.median(residual[: min(50, len(residual))])
        )
        prefix_metrics["residual_robust_scale"].append(robust_scale(residual))
        prefix_metrics["residual_rmse"].append(float(np.sqrt(np.mean(centered**2))))
        prefix_metrics["offset_shift"].append(float(full_offset - train_offset))
        prefix_metrics["residual_drift"].append(drift)
        features[f"{name}_residual_robust_scale"] = robust_scale(residual)
        features[f"{name}_offset_shift"] = float(full_offset - train_offset)
        features[f"{name}_residual_drift"] = drift
        features[f"{name}_weight"] = float(weight)
    for name, values in prefix_metrics.items():
        values_array = np.asarray(values, dtype=np.float64)
        features[f"spatial_weighted_{name}"] = float(
            normalized_spatial_weights @ values_array
        )

    for k, metrics in details.items():
        for segment_name, mask in (("known", known_mask), ("evaluation", evaluation_mask)):
            summarize(
                features,
                f"{segment_name}_k{k}_distance_mean",
                metrics["distance_mean"][mask],
            )
            summarize(
                features,
                f"{segment_name}_k{k}_distance_max",
                metrics["distance_max"][mask],
            )
            summarize(
                features,
                f"{segment_name}_k{k}_effective_neighbors",
                metrics["effective_neighbors"][mask],
            )
            summarize(
                features,
                f"{segment_name}_k{k}_nearest_source_fraction",
                metrics["nearest_source_fraction"][mask],
            )
            formation_std = np.sqrt(np.maximum(metrics["variance"][mask], 0.0))
            summarize(
                features,
                f"{segment_name}_k{k}_formation_std",
                formation_std.mean(axis=1),
            )
    return features


def selected_indices(count: int, partition: str) -> np.ndarray:
    indices = np.arange(count, dtype=int)
    if partition == "discovery":
        return indices[indices % 4 == 0]
    if partition == "holdout":
        return indices[indices % 4 != 0]
    return indices


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    paths = well_paths(data_dir, "train")
    indices = selected_indices(len(paths), args.partition)
    if args.max_wells is not None:
        indices = indices[: args.max_wells]
    imputer = DiagnosticDenseSurfaceKNN(paths)
    rows = []
    started = time.time()
    for position, index in enumerate(indices, start=1):
        rows.append(feature_row(paths[index], int(index), imputer))
        if position == 1 or position % 10 == 0 or position == len(indices):
            print(
                f"Generated {position}/{len(indices)} feature rows in "
                f"{time.time() - started:.1f}s",
                flush=True,
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values("well_index")
    frame.to_csv(output, index=False)
    metadata = {
        "partition": args.partition,
        "partition_rule": "sorted well index modulo 4 equals 0 is discovery",
        "pseudo_train_fraction": PSEUDO_TRAIN_FRACTION,
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "target_guard": "TVT is overwritten with NaN before feature generation",
        "target_well_excluded_from_knn": True,
        "elapsed_seconds": time.time() - started,
        "output": str(output),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
