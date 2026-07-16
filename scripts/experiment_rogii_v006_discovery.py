from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_spatial_blend import (  # noqa: E402
    SPATIAL_BLEND_METHODS,
    SPATIAL_BLEND_WEIGHTS,
)


ALPHA_BOUNDS = (0.0, 1.5)
RIDGE_PENALTIES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FEATURE_FAMILIES = {
    "constant": (),
    "pseudo_scalar": ("pseudo_alpha",),
    "pseudo_quality": (
        "pseudo_alpha",
        "pseudo_log_rmse_ratio",
    ),
    "spatial_reliability": (
        "prefix_log_scale",
        "prefix_log_abs_drift",
        "evaluation_log_neighbor_distance",
        "evaluation_log_formation_std",
        "evaluation_nearest_source_fraction",
        "evaluation_log_spatial_disagreement",
    ),
    "hybrid": (
        "pseudo_alpha",
        "pseudo_log_rmse_ratio",
        "prefix_log_scale",
        "evaluation_log_neighbor_distance",
        "evaluation_log_spatial_disagreement",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select and freeze the low-capacity ROGII v006 gate on discovery wells."
    )
    parser.add_argument(
        "--features",
        default="data/interim/rogii_v006_discovery_features.csv",
    )
    parser.add_argument(
        "--grams",
        default="data/interim/rogii_v005_all_grams.npz",
    )
    parser.add_argument(
        "--output",
        default="reports/rogii_spatial_gate_discovery.json",
    )
    return parser.parse_args()


def engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    epsilon = 1e-6
    result = pd.DataFrame(index=frame.index)
    result["pseudo_alpha"] = frame["pseudo_alpha_clip_0_2"].clip(0.0, 2.0)
    result["pseudo_log_rmse_ratio"] = np.log(
        (frame["pseudo_v005_rmse"] + epsilon)
        / (frame["pseudo_v004_rmse"] + epsilon)
    )
    result["prefix_log_scale"] = np.log1p(
        frame["spatial_weighted_residual_robust_scale"].clip(lower=0.0)
    )
    result["prefix_log_abs_drift"] = np.log1p(
        frame["spatial_weighted_residual_drift"].abs()
    )
    result["evaluation_log_neighbor_distance"] = np.log1p(
        frame["evaluation_k20_distance_mean_mean"].clip(lower=0.0)
    )
    result["evaluation_log_formation_std"] = np.log1p(
        frame["evaluation_k20_formation_std_mean"].clip(lower=0.0)
    )
    result["evaluation_nearest_source_fraction"] = frame[
        "evaluation_k20_nearest_source_fraction_mean"
    ]
    result["evaluation_log_spatial_disagreement"] = np.log1p(
        frame["evaluation_spatial_disagreement_mean"].clip(lower=0.0)
    )
    return result


def load_discovery(
    feature_path: Path,
    gram_path: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    features = pd.read_csv(feature_path).sort_values("well_index").reset_index(drop=True)
    feature_indices = features["well_index"].to_numpy(dtype=int)
    if len(features) != 194 or np.any(feature_indices % 4 != 0):
        raise RuntimeError(
            "Discovery audit accepts only the 194 sorted well indices divisible by four."
        )
    cache = np.load(gram_path)
    candidates = [str(value) for value in cache["candidates"]]
    if candidates != SPATIAL_BLEND_METHODS:
        raise RuntimeError(f"Gram candidate mismatch: {candidates}")
    cache_indices = cache["indices"].astype(int)
    positions = np.searchsorted(cache_indices, feature_indices)
    if not np.array_equal(cache_indices[positions], feature_indices):
        raise RuntimeError("Feature rows do not align with the v005 Gram cache.")
    grams = cache["grams"][positions].astype(np.float64)
    rows = cache["rows"][positions].astype(np.float64)
    return features, engineered_features(features), grams, rows


def weight_vectors() -> tuple[np.ndarray, np.ndarray]:
    v004 = np.zeros(len(SPATIAL_BLEND_METHODS), dtype=np.float64)
    v004[0] = 1.0
    v005 = np.asarray(
        [SPATIAL_BLEND_WEIGHTS[name] for name in SPATIAL_BLEND_METHODS],
        dtype=np.float64,
    )
    return v004, v005


def quadratic_terms(grams: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v004, v005 = weight_vectors()
    direction = v005 - v004
    a = np.einsum("j,ijk,k->i", direction, grams, direction)
    b = np.einsum("j,ijk,k->i", direction, grams, v004)
    c = np.einsum("j,ijk,k->i", v004, grams, v004)
    return a, b, c


def aggregate_rmse(
    alpha: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    rows: np.ndarray,
) -> float:
    sse = c + 2.0 * alpha * b + alpha * alpha * a
    return float(np.sqrt(np.maximum(sse.sum(), 0.0) / rows.sum()))


def standardize_fit(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    medians = np.nanmedian(values, axis=0)
    filled = np.where(np.isfinite(values), values, medians)
    means = np.mean(filled, axis=0)
    scales = np.std(filled, axis=0)
    scales = np.where(scales < 1e-8, 1.0, scales)
    return (filled - means) / scales, medians, means, scales


def standardize_apply(
    values: np.ndarray,
    medians: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    filled = np.where(np.isfinite(values), values, medians)
    return (filled - means) / scales


def fit_gate(
    feature_values: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    penalty: float,
) -> dict[str, np.ndarray | float]:
    standardized, medians, means, scales = standardize_fit(feature_values)
    design = np.column_stack([np.ones(len(standardized)), standardized])
    prior = np.zeros(design.shape[1], dtype=np.float64)
    prior[0] = 1.0
    ridge_scale = penalty * max(float(a.sum()), 1.0)
    system = design.T @ (a[:, None] * design) + ridge_scale * np.eye(design.shape[1])
    right = -(design.T @ b) + ridge_scale * prior
    coefficients = np.linalg.solve(system, right)
    return {
        "coefficients": coefficients,
        "medians": medians,
        "means": means,
        "scales": scales,
        "penalty": penalty,
    }


def predict_gate(feature_values: np.ndarray, model: dict[str, object]) -> np.ndarray:
    standardized = standardize_apply(
        feature_values,
        np.asarray(model["medians"]),
        np.asarray(model["means"]),
        np.asarray(model["scales"]),
    )
    design = np.column_stack([np.ones(len(standardized)), standardized])
    raw = design @ np.asarray(model["coefficients"])
    return np.clip(raw, *ALPHA_BOUNDS)


def cross_validate(
    values: np.ndarray,
    well_indices: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    rows: np.ndarray,
    penalty: float,
) -> dict[str, object]:
    fold_ids = well_indices % 5
    total_sse = 0.0
    total_rows = 0.0
    baseline_sse = 0.0
    fold_results = []
    all_alpha = np.empty(len(values), dtype=np.float64)
    for fold in range(5):
        train = fold_ids != fold
        valid = fold_ids == fold
        model = fit_gate(values[train], a[train], b[train], penalty)
        alpha = predict_gate(values[valid], model)
        all_alpha[valid] = alpha
        gate_rmse = aggregate_rmse(alpha, a[valid], b[valid], c[valid], rows[valid])
        baseline_alpha = np.ones(valid.sum(), dtype=np.float64)
        baseline_rmse = aggregate_rmse(
            baseline_alpha,
            a[valid],
            b[valid],
            c[valid],
            rows[valid],
        )
        gate_sse = gate_rmse * gate_rmse * rows[valid].sum()
        fixed_sse = baseline_rmse * baseline_rmse * rows[valid].sum()
        total_sse += gate_sse
        baseline_sse += fixed_sse
        total_rows += rows[valid].sum()
        fold_results.append(
            {
                "fold": fold,
                "v005_rmse": baseline_rmse,
                "v006_rmse": gate_rmse,
                "improvement": baseline_rmse - gate_rmse,
                "non_worse": gate_rmse <= baseline_rmse + 1e-12,
            }
        )
    return {
        "v005_oof_rmse": float(np.sqrt(baseline_sse / total_rows)),
        "v006_oof_rmse": float(np.sqrt(total_sse / total_rows)),
        "oof_improvement": float(
            np.sqrt(baseline_sse / total_rows) - np.sqrt(total_sse / total_rows)
        ),
        "every_fold_non_worse": all(item["non_worse"] for item in fold_results),
        "folds": fold_results,
        "alpha_min": float(all_alpha.min()),
        "alpha_mean": float(all_alpha.mean()),
        "alpha_max": float(all_alpha.max()),
        "alpha_clipped_low_count": int(np.sum(all_alpha <= ALPHA_BOUNDS[0] + 1e-12)),
        "alpha_clipped_high_count": int(np.sum(all_alpha >= ALPHA_BOUNDS[1] - 1e-12)),
    }


def serializable_model(
    model: dict[str, object],
    family: str,
    feature_names: tuple[str, ...],
) -> dict[str, object]:
    return {
        "family": family,
        "feature_names": list(feature_names),
        "penalty": float(model["penalty"]),
        "alpha_bounds": list(ALPHA_BOUNDS),
        "coefficients": np.asarray(model["coefficients"]).tolist(),
        "medians": np.asarray(model["medians"]).tolist(),
        "means": np.asarray(model["means"]).tolist(),
        "scales": np.asarray(model["scales"]).tolist(),
    }


def main() -> int:
    args = parse_args()
    raw, engineered, grams, rows = load_discovery(
        Path(args.features),
        Path(args.grams),
    )
    well_indices = raw["well_index"].to_numpy(dtype=int)
    a, b, c = quadratic_terms(grams)
    baseline = aggregate_rmse(np.ones(len(raw)), a, b, c, rows)
    global_alpha = float(np.clip(-b.sum() / max(a.sum(), 1e-12), *ALPHA_BOUNDS))
    global_score = aggregate_rmse(
        np.full(len(raw), global_alpha),
        a,
        b,
        c,
        rows,
    )
    oracle_alpha = np.clip(-b / np.maximum(a, 1e-12), *ALPHA_BOUNDS)
    oracle_score = aggregate_rmse(oracle_alpha, a, b, c, rows)

    candidates = []
    for family, feature_names in FEATURE_FAMILIES.items():
        values = engineered.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
        for penalty in RIDGE_PENALTIES:
            result = cross_validate(
                values,
                well_indices,
                a,
                b,
                c,
                rows,
                penalty,
            )
            candidates.append(
                {
                    "family": family,
                    "feature_names": list(feature_names),
                    "penalty": penalty,
                    **result,
                }
            )

    eligible = [item for item in candidates if item["every_fold_non_worse"]]
    selection_pool = eligible if eligible else candidates
    chosen = min(selection_pool, key=lambda item: item["v006_oof_rmse"])
    chosen_names = tuple(chosen["feature_names"])
    chosen_values = engineered.loc[:, list(chosen_names)].to_numpy(dtype=np.float64)
    frozen_model = fit_gate(chosen_values, a, b, float(chosen["penalty"]))
    frozen_alpha = predict_gate(chosen_values, frozen_model)

    ranked = sorted(candidates, key=lambda item: item["v006_oof_rmse"])
    report = {
        "protocol": {
            "discovery_rule": "sorted well index modulo 4 equals 0",
            "discovery_wells": int(len(raw)),
            "holdout_wells_seen": 0,
            "outer_folds": "well index modulo 5",
            "selection_rule": (
                "lowest discovery OOF RMSE among configurations non-worse than v005 "
                "on every fold; fall back to lowest OOF only if none qualify"
            ),
            "model_class": "ridge-regularized linear well gate",
        },
        "discovery_reference": {
            "v005_fixed_rmse": baseline,
            "best_constant_alpha": global_alpha,
            "best_constant_rmse": global_score,
            "clipped_per_well_oracle_rmse": oracle_score,
            "oracle_alpha_min": float(oracle_alpha.min()),
            "oracle_alpha_mean": float(oracle_alpha.mean()),
            "oracle_alpha_max": float(oracle_alpha.max()),
        },
        "chosen_cv": chosen,
        "frozen_model": serializable_model(
            frozen_model,
            str(chosen["family"]),
            chosen_names,
        ),
        "frozen_discovery_fit_rmse": aggregate_rmse(
            frozen_alpha,
            a,
            b,
            c,
            rows,
        ),
        "top_configurations": ranked[:10],
        "all_configurations": candidates,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("DISCOVERY UPPER BOUNDS")
    print(f"v005 fixed            {baseline:.6f}")
    print(f"constant alpha={global_alpha:.4f}  {global_score:.6f}")
    print(f"per-well oracle       {oracle_score:.6f}")
    print("\nTOP DISCOVERY OOF CONFIGURATIONS")
    for item in ranked[:10]:
        print(
            f"{item['family']:20s} lambda={item['penalty']:6.3f} "
            f"v006={item['v006_oof_rmse']:.6f} "
            f"gain={item['oof_improvement']:.6f} "
            f"all_folds={item['every_fold_non_worse']}"
        )
    print("\nFROZEN CONFIGURATION")
    print(json.dumps({"chosen_cv": chosen, "frozen_model": report["frozen_model"]}, indent=2))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
