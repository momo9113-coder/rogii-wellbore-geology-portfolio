from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import (  # noqa: E402
    BEAM_VARIANTS,
    COMPETITION,
    beam_search_indices,
    dense_typewell_grid,
    gr_noise_scale,
    initial_surface_rate,
    interpolate_uniform_grid,
    nearest_index,
    predict_particle_candidates,
    prepare_typewell,
    smooth_gr,
    systematic_resample,
    typewell_path,
    well_paths,
)


MULTISEED_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
MULTISEED_PARTICLES = 128
BLEND_PENALTY = 0.1
BLEND_BASIS = [
    "flat",
    "beam_vloose",
    "beam_stiff",
    "pf_surface_tight",
    "pf_surface_wide",
    "pf_tvt",
    "multi_mean",
    "multi_top1",
    "multi_top2",
    "multi_top4",
]
FIXED_BLEND_WEIGHTS = {
    "flat": 0.050182,
    "beam_vloose": 0.048785,
    "beam_stiff": 0.019187,
    "pf_surface_tight": 0.224776,
    "pf_surface_wide": 0.137826,
    "pf_tvt": 0.248502,
    "multi_mean": 0.0,
    "multi_top1": 0.101318,
    "multi_top2": 0.139374,
    "multi_top4": 0.030050,
}
AUDIT_PENALTIES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
REPORT_METHODS = [
    "flat",
    "beam_vloose",
    "beam_stiff",
    "pf_surface_tight",
    "pf_surface_wide",
    "pf_tvt",
    "pf_all_mean",
    "multi_mean",
    "multi_top1",
    "multi_top2",
    "multi_top4",
    "multi_lik3",
    "multi_lik5",
    "multi_lik8",
    "multi_lik12",
    "v004_robust_blend",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII likelihood-ranked multi-seed particle-filter blend."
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
        default="outputs/submissions/rogii_v004_multiseed.csv",
    )
    parser.add_argument(
        "--report",
        default="reports/rogii_multiseed_validation.json",
    )
    parser.add_argument(
        "--per-well-report",
        default="reports/rogii_multiseed_per_well.csv",
    )
    return parser.parse_args()


def rmse(actual: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(actual, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))


@njit(cache=True)
def particle_filter_surface_scored(
    md: np.ndarray,
    z: np.ndarray,
    gr: np.ndarray,
    reference_gr: np.ndarray,
    reference_minimum: float,
    reference_step: float,
    gr_sigma: float,
    start_md: float,
    start_surface: float,
    initial_rate: float,
    n_particles: int,
    seed: int,
    initial_spread: float,
) -> tuple[np.ndarray, float]:
    np.random.seed(seed)
    position = np.empty(n_particles, dtype=np.float64)
    rate = np.empty(n_particles, dtype=np.float64)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    for particle in range(n_particles):
        position[particle] = start_surface + initial_spread * np.random.randn()
        rate[particle] = initial_rate + 0.01 * np.random.randn()

    predictions = np.empty(len(md), dtype=np.float64)
    previous_md = start_md
    reference_maximum = reference_minimum + reference_step * (len(reference_gr) - 1)
    log_likelihood = 0.0

    for row in range(len(md)):
        md_step = max(md[row] - previous_md, 1.0)
        for particle in range(n_particles):
            rate[particle] = 0.998 * rate[particle] + 0.002 * np.random.randn()
            position[particle] += rate[particle] * md_step + 0.005 * np.random.randn()
            tvt = position[particle] - z[row]
            tvt = min(max(tvt, reference_minimum - 100.0), reference_maximum + 100.0)
            position[particle] = tvt + z[row]

        weight_sum = 0.0
        if np.isfinite(gr[row]):
            for particle in range(n_particles):
                expected_gr = interpolate_uniform_grid(
                    reference_gr,
                    position[particle] - z[row],
                    reference_minimum,
                    reference_step,
                )
                scaled_error = (gr[row] - expected_gr) / gr_sigma
                likelihood = max(np.exp(-0.5 * scaled_error * scaled_error), 1e-300)
                weight_sum += weights[particle] * likelihood
                weights[particle] *= likelihood
            log_likelihood += np.log(max(weight_sum, 1e-300))
            if weight_sum > 0.0:
                weights /= weight_sum
            else:
                weights[:] = 1.0 / n_particles

        inverse_effective_size = 0.0
        for particle in range(n_particles):
            inverse_effective_size += weights[particle] * weights[particle]
        if 1.0 / inverse_effective_size < 0.5 * n_particles:
            position, rate = systematic_resample(
                position,
                rate,
                weights,
                0.1,
                0.001,
            )
            weights[:] = 1.0 / n_particles

        mean_tvt = 0.0
        for particle in range(n_particles):
            mean_tvt += weights[particle] * (position[particle] - z[row])
        predictions[row] = mean_tvt
        previous_md = md[row]
    return predictions, log_likelihood


def predict_beam_candidates(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
) -> dict[str, np.ndarray]:
    known = horizontal[horizontal["TVT_input"].notna()]
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    start_index = nearest_index(typewell_tvt, float(known["TVT_input"].iloc[-1]))
    predictions: dict[str, np.ndarray] = {}
    for source_name, output_name in (
        ("vloose", "beam_vloose"),
        ("stiff", "beam_stiff"),
    ):
        beam_size, movement_cost, error_scale, radius = BEAM_VARIANTS[source_name]
        query_gr = smooth_gr(evaluation["GR"], float(np.mean(typewell_gr)), radius)
        path = beam_search_indices(
            query_gr,
            typewell_gr,
            start_index,
            beam_size,
            movement_cost,
            error_scale,
        )
        predictions[output_name] = typewell_tvt[path].astype(np.float64)
    return predictions


def predict_multiseed_surface(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
    n_particles: int = MULTISEED_PARTICLES,
) -> dict[str, np.ndarray]:
    known = horizontal[horizontal["TVT_input"].notna()]
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    reference_gr, reference_minimum, reference_step = dense_typewell_grid(
        typewell_tvt,
        typewell_gr,
    )
    sigma = gr_noise_scale(known, typewell_tvt, typewell_gr)
    gr = (
        pd.to_numeric(horizontal["GR"], errors="coerce")
        .interpolate(limit_direction="both")
        .fillna(float(np.mean(typewell_gr)))
        .loc[evaluation.index]
        .to_numpy(dtype=np.float64)
    )
    md = pd.to_numeric(evaluation["MD"], errors="coerce").to_numpy(dtype=np.float64)
    z = pd.to_numeric(evaluation["Z"], errors="coerce").to_numpy(dtype=np.float64)
    last_known = known.iloc[-1]
    initial_rate = initial_surface_rate(known)

    seed_predictions = []
    log_likelihoods = []
    for seed in MULTISEED_SEEDS:
        prediction, log_likelihood = particle_filter_surface_scored(
            md,
            z,
            gr,
            reference_gr,
            reference_minimum,
            reference_step,
            sigma,
            float(last_known["MD"]),
            float(last_known["TVT_input"] + last_known["Z"]),
            initial_rate,
            n_particles,
            seed,
            4.5,
        )
        seed_predictions.append(prediction)
        log_likelihoods.append(log_likelihood)

    matrix = np.stack(seed_predictions)
    likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
    order = np.argsort(likelihoods)[::-1]
    predictions = {
        "multi_mean": matrix.mean(axis=0),
        "multi_top1": matrix[order[:1]].mean(axis=0),
        "multi_top2": matrix[order[:2]].mean(axis=0),
        "multi_top4": matrix[order[:4]].mean(axis=0),
    }
    shifted = likelihoods - likelihoods.max()
    for scale in (3.0, 5.0, 8.0, 12.0):
        weights = np.exp(shifted / scale)
        weights /= weights.sum()
        predictions[f"multi_lik{int(scale)}"] = weights @ matrix
    return predictions


def fixed_blend(candidates: dict[str, np.ndarray]) -> np.ndarray:
    prediction = np.zeros_like(candidates["flat"], dtype=np.float64)
    for name in BLEND_BASIS:
        prediction += FIXED_BLEND_WEIGHTS[name] * candidates[name]
    return prediction


def predict_candidates(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    known = horizontal[horizontal["TVT_input"].notna()]
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError("Well needs a known prefix and hidden evaluation rows.")

    particle = predict_particle_candidates(horizontal, typewell)
    flat = np.full(len(evaluation), float(known["TVT_input"].iloc[-1]), dtype=np.float64)
    candidates: dict[str, np.ndarray] = {
        "flat": flat,
        "pf_surface_tight": np.asarray(particle["pf_surface_tight"], dtype=np.float64),
        "pf_surface_wide": np.asarray(particle["pf_surface_wide"], dtype=np.float64),
        "pf_tvt": np.asarray(particle["pf_tvt"], dtype=np.float64),
        "pf_all_mean": np.asarray(particle["pf_all_mean"], dtype=np.float64),
    }
    candidates.update(predict_beam_candidates(horizontal, typewell))
    candidates.update(predict_multiseed_surface(horizontal, typewell))
    candidates["v004_robust_blend"] = fixed_blend(candidates)

    for name, values in candidates.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values = values.copy()
            values[invalid] = flat[invalid]
            candidates[name] = values
    return evaluation.index.to_numpy(dtype=np.int64), candidates


def baseline_weight_vector() -> np.ndarray:
    weights = np.zeros(len(BLEND_BASIS), dtype=np.float64)
    for name in ("pf_surface_tight", "pf_surface_wide", "pf_tvt"):
        weights[BLEND_BASIS.index(name)] = 1.0 / 3.0
    return weights


def solve_regularized_weights(
    gram: np.ndarray,
    penalty: float,
) -> np.ndarray:
    baseline = baseline_weight_vector()
    scale = max(float(np.trace(gram)) / len(BLEND_BASIS), 1.0)
    result = minimize(
        lambda weights: float(weights @ gram @ weights) / scale
        + penalty * float(np.sum((weights - baseline) ** 2)),
        baseline,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(BLEND_BASIS),
        constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def gram_rmse(gram: np.ndarray, rows: float, weights: np.ndarray) -> float:
    return float(np.sqrt(weights @ gram @ weights / rows))


def nested_weight_audit(
    grams: np.ndarray,
    rows: np.ndarray,
) -> dict[str, object]:
    fold_ids = np.arange(len(grams)) % 5
    outer_rows = 0.0
    outer_sse = 0.0
    outer_results = []
    selected_penalties = []
    baseline = baseline_weight_vector()

    for outer_fold in range(5):
        inner_folds = [fold for fold in range(5) if fold != outer_fold]
        penalty_scores = []
        for penalty in AUDIT_PENALTIES:
            inner_rows = 0.0
            inner_sse = 0.0
            for inner_fold in inner_folds:
                train = (fold_ids != outer_fold) & (fold_ids != inner_fold)
                valid = fold_ids == inner_fold
                weights = solve_regularized_weights(grams[train].sum(axis=0), penalty)
                valid_rows = float(rows[valid].sum())
                valid_rmse = gram_rmse(grams[valid].sum(axis=0), valid_rows, weights)
                inner_sse += valid_rmse * valid_rmse * valid_rows
                inner_rows += valid_rows
            penalty_scores.append(float(np.sqrt(inner_sse / inner_rows)))

        selected_penalty = float(AUDIT_PENALTIES[int(np.argmin(penalty_scores))])
        selected_penalties.append(selected_penalty)
        train = fold_ids != outer_fold
        valid = fold_ids == outer_fold
        weights = solve_regularized_weights(grams[train].sum(axis=0), selected_penalty)
        valid_rows = float(rows[valid].sum())
        valid_gram = grams[valid].sum(axis=0)
        valid_rmse = gram_rmse(valid_gram, valid_rows, weights)
        baseline_rmse = gram_rmse(valid_gram, valid_rows, baseline)
        outer_sse += valid_rmse * valid_rmse * valid_rows
        outer_rows += valid_rows
        outer_results.append(
            {
                "fold": outer_fold,
                "penalty": selected_penalty,
                "rmse": valid_rmse,
                "v002_rmse": baseline_rmse,
            }
        )

    deployment_penalty = float(np.median(selected_penalties))
    fitted_weights = solve_regularized_weights(grams.sum(axis=0), deployment_penalty)
    fixed_weights = np.asarray([FIXED_BLEND_WEIGHTS[name] for name in BLEND_BASIS])
    return {
        "fold_assignment": "sorted well index modulo 5",
        "penalty_grid": list(AUDIT_PENALTIES),
        "outer_folds": outer_results,
        "nested_oof_rmse": float(np.sqrt(outer_sse / outer_rows)),
        "selected_penalties": selected_penalties,
        "deployment_penalty": deployment_penalty,
        "fitted_weights": dict(zip(BLEND_BASIS, fitted_weights.tolist())),
        "fixed_weights": FIXED_BLEND_WEIGHTS,
        "max_fixed_weight_difference": float(np.max(np.abs(fitted_weights - fixed_weights))),
    }


def validate(
    data_dir: Path,
    max_wells: int | None,
    report_path: Path,
    per_well_path: Path,
) -> dict[str, object]:
    paths = well_paths(data_dir, "train")
    if max_wells is not None:
        paths = paths[:max_wells]
    totals = {name: {"sse": 0.0, "rows": 0} for name in REPORT_METHODS}
    per_well_rows = []
    gram_rows = []
    row_counts = []
    started = time.time()

    for position, horizontal_path in enumerate(paths, start=1):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates = predict_candidates(horizontal, typewell)
        target = pd.to_numeric(
            horizontal.loc[evaluation_indices, "TVT"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        valid = np.isfinite(target)
        target = target[valid]
        row: dict[str, object] = {"well": well, "rows": int(valid.sum())}
        for name in REPORT_METHODS:
            prediction = candidates[name][valid]
            error = target - prediction
            method_rmse = float(np.sqrt(np.mean(error * error)))
            row[name] = method_rmse
            totals[name]["sse"] += float(error @ error)
            totals[name]["rows"] += len(error)
        error_matrix = np.column_stack(
            [target - candidates[name][valid] for name in BLEND_BASIS]
        )
        gram_rows.append(error_matrix.T @ error_matrix)
        row_counts.append(len(target))
        per_well_rows.append(row)

        if position == 1 or position % 50 == 0 or position == len(paths):
            print(f"Validated {position}/{len(paths)} wells in {time.time() - started:.1f}s")

    summary = {
        name: float(np.sqrt(state["sse"] / state["rows"]))
        for name, state in totals.items()
    }
    if len(gram_rows) >= 10:
        weight_audit: dict[str, object] = nested_weight_audit(
            np.stack(gram_rows),
            np.asarray(row_counts, dtype=np.float64),
        )
    else:
        weight_audit = {
            "skipped": True,
            "reason": "Nested five-fold audit requires at least 10 wells.",
            "fixed_weights": FIXED_BLEND_WEIGHTS,
        }

    report: dict[str, object] = {
        "method": "likelihood-ranked multi-seed particle filter with regularized convex blend",
        "source_note": (
            "Likelihood-ranked multi-seed filtering follows a public ROGII method family; "
            "the reduced-compute implementation, nested validation, shrinkage, and fixed blend "
            "selection are independently audited in this repository."
        ),
        "data_dir": str(data_dir),
        "wells": len(per_well_rows),
        "rows": int(sum(row_counts)),
        "elapsed_seconds": time.time() - started,
        "seeds": list(MULTISEED_SEEDS),
        "particles_per_seed": MULTISEED_PARTICLES,
        "method_rmse": summary,
        "relative_improvement_vs_v002": float(
            1.0 - summary["v004_robust_blend"] / summary["pf_all_mean"]
        ),
        "weight_audit": weight_audit,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_well_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(per_well_rows).to_csv(per_well_path, index=False)
    print(json.dumps(report, indent=2))
    return report


def create_submission(data_dir: Path, output_path: Path) -> dict[str, object]:
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    sample_ids = set(sample["id"].astype(str))
    prediction_by_id: dict[str, float] = {}

    for horizontal_path in well_paths(data_dir, "test"):
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates = predict_candidates(horizontal, typewell)
        for row_index, prediction in zip(
            evaluation_indices,
            candidates["v004_robust_blend"],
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
        "method": "v004_robust_blend",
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
    if args.mode in {"validate", "both"}:
        validate(
            data_dir,
            args.max_wells,
            Path(args.report),
            Path(args.per_well_report),
        )
    if args.mode in {"submit", "both"}:
        create_submission(data_dir, Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
