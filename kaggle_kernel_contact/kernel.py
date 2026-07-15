from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


OUTPUT_PATH = Path("/kaggle/working/submission.csv")
N_PARTICLES = 192
GR_SIGMA_MIN = 10.0
GR_SIGMA_MAX = 60.0
GR_SIGMA_DEFAULT = 30.0
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]
MATCH_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT_input"]


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/rogii-wellbore-geology-prediction"),
        Path("data/raw/rogii-wellbore-geology-prediction"),
    ]
    for candidate in candidates:
        if (candidate / "sample_submission.csv").exists():
            return candidate

    input_root = Path("/kaggle/input")
    sample_paths = (
        sorted(input_root.rglob("sample_submission.csv"))
        if input_root.exists()
        else []
    )
    if sample_paths:
        return sample_paths[0].parent
    raise FileNotFoundError("Could not find the ROGII competition data.")


def prepare_typewell(typewell: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    clean = typewell[["TVT", "GR"]].copy()
    clean["TVT"] = pd.to_numeric(clean["TVT"], errors="coerce")
    clean["GR"] = pd.to_numeric(clean["GR"], errors="coerce")
    clean = clean.dropna().sort_values("TVT").drop_duplicates("TVT")
    if len(clean) < 3:
        raise ValueError("Typewell needs at least three finite TVT/GR points.")
    return (
        clean["TVT"].to_numpy(dtype=np.float64),
        clean["GR"].to_numpy(dtype=np.float64),
    )


def contact_prediction(
    input_dir: Path,
    well_id: str,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray] | None:
    train_path = input_dir / "train" / f"{well_id}__horizontal_well.csv"
    typewell_path = input_dir / "train" / f"{well_id}__typewell.csv"
    if not train_path.exists() or not typewell_path.exists():
        return None
    train = pd.read_csv(train_path, usecols=[*MATCH_COLUMNS, *FORMATIONS])
    typewell = pd.read_csv(typewell_path)
    if len(train) != len(test) or "Geology" not in typewell.columns:
        return None
    for column in MATCH_COLUMNS:
        left = pd.to_numeric(train[column], errors="coerce").to_numpy(dtype=np.float64)
        right = pd.to_numeric(test[column], errors="coerce").to_numpy(dtype=np.float64)
        if not np.allclose(left, right, equal_nan=True):
            return None

    labeled = typewell.dropna(subset=["Geology"])
    preferred = labeled[labeled["Geology"].astype(str).str.strip() == "EGFDU"]
    reference_tvt = pd.to_numeric(preferred["TVT"], errors="coerce").min()
    if not np.isfinite(reference_tvt):
        reference_tvt = pd.to_numeric(labeled["TVT"], errors="coerce").min()
    if not np.isfinite(reference_tvt):
        return None

    evaluation = test["TVT_input"].isna().to_numpy()
    known = ~evaluation
    if known.sum() < 10 or not evaluation.any():
        return None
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
        known_base = float(reference_tvt) - (known_z - surface[known])
        offset = float(np.median(known_tvt - known_base))
        known_prediction = known_base + offset
        candidates[formation] = (
            float(reference_tvt) - (evaluation_z - surface[evaluation]) + offset
        )
        scores[formation] = float(
            np.sqrt(np.mean((known_tvt - known_prediction) ** 2))
        )
    if not candidates:
        return None
    selected = min(scores, key=scores.get)
    return test.index[evaluation].to_numpy(dtype=np.int64), candidates[selected]


def dense_typewell_grid(
    typewell_tvt: np.ndarray,
    typewell_gr: np.ndarray,
    step: float = 0.2,
) -> tuple[np.ndarray, float, float]:
    minimum = float(np.min(typewell_tvt))
    maximum = float(np.max(typewell_tvt))
    tvt_grid = np.arange(minimum, maximum + step, step, dtype=np.float64)
    gr_grid = np.interp(tvt_grid, typewell_tvt, typewell_gr)
    return gr_grid.astype(np.float64), minimum, float(step)


@njit(cache=False)
def interpolate_uniform_grid(
    grid: np.ndarray,
    value: float,
    minimum: float,
    step: float,
) -> float:
    position = (value - minimum) / step
    index = int(position)
    if index < 0:
        return grid[0]
    if index >= len(grid) - 1:
        return grid[-1]
    fraction = position - index
    return grid[index] * (1.0 - fraction) + grid[index + 1] * fraction


@njit(cache=False)
def systematic_resample(
    position: np.ndarray,
    rate: np.ndarray,
    weights: np.ndarray,
    position_roughness: float,
    rate_roughness: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_particles = len(position)
    cumulative = np.empty(n_particles, dtype=np.float64)
    running = 0.0
    for particle in range(n_particles):
        running += weights[particle]
        cumulative[particle] = running
    cumulative[-1] = 1.0

    new_position = np.empty(n_particles, dtype=np.float64)
    new_rate = np.empty(n_particles, dtype=np.float64)
    start = np.random.random() / n_particles
    source = 0
    for particle in range(n_particles):
        threshold = start + particle / n_particles
        while source < n_particles - 1 and cumulative[source] < threshold:
            source += 1
        new_position[particle] = (
            position[source] + position_roughness * np.random.randn()
        )
        new_rate[particle] = rate[source] + rate_roughness * np.random.randn()
    return new_position, new_rate


@njit(cache=False)
def particle_filter_surface(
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
) -> np.ndarray:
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

    for row in range(len(md)):
        md_step = max(md[row] - previous_md, 1.0)
        for particle in range(n_particles):
            rate[particle] = 0.998 * rate[particle] + 0.002 * np.random.randn()
            position[particle] += (
                rate[particle] * md_step + 0.005 * np.random.randn()
            )
            tvt = position[particle] - z[row]
            tvt = min(max(tvt, reference_minimum - 50.0), reference_maximum + 50.0)
            position[particle] = tvt + z[row]

        if np.isfinite(gr[row]):
            weight_sum = 0.0
            for particle in range(n_particles):
                expected_gr = interpolate_uniform_grid(
                    reference_gr,
                    position[particle] - z[row],
                    reference_minimum,
                    reference_step,
                )
                scaled_error = (gr[row] - expected_gr) / gr_sigma
                likelihood = max(np.exp(-0.5 * scaled_error * scaled_error), 1e-300)
                weights[particle] *= likelihood
                weight_sum += weights[particle]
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
    return predictions


@njit(cache=False)
def particle_filter_tvt(
    md: np.ndarray,
    z: np.ndarray,
    gr: np.ndarray,
    smoothed_gr: np.ndarray,
    reference_gr: np.ndarray,
    smoothed_reference_gr: np.ndarray,
    reference_minimum: float,
    reference_step: float,
    gr_sigma: float,
    start_md: float,
    start_z: float,
    start_tvt: float,
    initial_velocity: float,
    z_beta: float,
    z_intercept: float,
    velocity_sigma: float,
    n_particles: int,
    seed: int,
) -> np.ndarray:
    np.random.seed(seed)
    position = np.empty(n_particles, dtype=np.float64)
    velocity = np.empty(n_particles, dtype=np.float64)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    for particle in range(n_particles):
        position[particle] = start_tvt + 0.5 * np.random.randn()
        velocity[particle] = initial_velocity + 0.02 * np.random.randn()

    predictions = np.empty(len(md), dtype=np.float64)
    previous_md = start_md
    previous_z = start_z
    reference_maximum = reference_minimum + reference_step * (len(reference_gr) - 1)

    for row in range(len(md)):
        md_step = max(md[row] - previous_md, 1.0)
        expected_velocity = z_beta * ((z[row] - previous_z) / md_step) + z_intercept
        for particle in range(n_particles):
            velocity[particle] = 0.993 * velocity[particle] + 0.005 * np.random.randn()
            position[particle] += velocity[particle] * md_step + 0.01 * np.random.randn()
            position[particle] = min(
                max(position[particle], reference_minimum - 50.0),
                reference_maximum + 50.0,
            )

        weight_sum = 0.0
        for particle in range(n_particles):
            raw_expected = interpolate_uniform_grid(
                reference_gr,
                position[particle],
                reference_minimum,
                reference_step,
            )
            raw_error = (gr[row] - raw_expected) / gr_sigma
            raw_likelihood = max(np.exp(-0.5 * raw_error * raw_error), 1e-300)

            smooth_expected = interpolate_uniform_grid(
                smoothed_reference_gr,
                position[particle],
                reference_minimum,
                reference_step,
            )
            smooth_error = (smoothed_gr[row] - smooth_expected) / (1.5 * gr_sigma)
            smooth_likelihood = max(
                np.exp(-0.5 * smooth_error * smooth_error),
                1e-300,
            )
            observation_likelihood = 0.7 * raw_likelihood + 0.3 * smooth_likelihood

            velocity_error = (
                velocity[particle] - expected_velocity
            ) / max(2.0 * velocity_sigma, 0.005)
            velocity_likelihood = max(
                np.exp(-0.5 * velocity_error * velocity_error),
                1e-300,
            )
            weights[particle] *= observation_likelihood * velocity_likelihood
            weight_sum += weights[particle]

        if weight_sum > 0.0:
            weights /= weight_sum
        else:
            weights[:] = 1.0 / n_particles

        inverse_effective_size = 0.0
        for particle in range(n_particles):
            inverse_effective_size += weights[particle] * weights[particle]
        if 1.0 / inverse_effective_size < 0.5 * n_particles:
            position, velocity = systematic_resample(
                position,
                velocity,
                weights,
                0.2,
                0.003,
            )
            weights[:] = 1.0 / n_particles

        mean_tvt = 0.0
        for particle in range(n_particles):
            mean_tvt += weights[particle] * position[particle]
        predictions[row] = mean_tvt
        previous_md = md[row]
        previous_z = z[row]
    return predictions


def gr_noise_scale(
    known: pd.DataFrame,
    typewell_tvt: np.ndarray,
    typewell_gr: np.ndarray,
) -> float:
    known_tvt = pd.to_numeric(known["TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    known_gr = pd.to_numeric(known["GR"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    valid = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if valid.sum() < 20:
        return GR_SIGMA_DEFAULT
    reference = np.interp(known_tvt[valid], typewell_tvt, typewell_gr)
    sigma = float(np.std(known_gr[valid] - reference))
    return float(np.clip(sigma, GR_SIGMA_MIN, GR_SIGMA_MAX))


def initial_surface_rate(known: pd.DataFrame) -> float:
    tail = known.tail(min(30, len(known)))
    tvt = pd.to_numeric(tail["TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    z = pd.to_numeric(tail["Z"], errors="coerce").to_numpy(dtype=np.float64)
    md = pd.to_numeric(tail["MD"], errors="coerce").to_numpy(dtype=np.float64)
    delta_md = np.diff(md)
    rates = (np.diff(tvt) + np.diff(z)) / delta_md
    valid = np.isfinite(rates) & np.isfinite(delta_md) & (delta_md > 0)
    return float(np.median(rates[valid])) if valid.sum() >= 3 else 0.0


def tvt_velocity_model(known: pd.DataFrame) -> tuple[float, float, float, float]:
    tvt = pd.to_numeric(known["TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    z = pd.to_numeric(known["Z"], errors="coerce").to_numpy(dtype=np.float64)
    md = pd.to_numeric(known["MD"], errors="coerce").to_numpy(dtype=np.float64)
    delta_md = np.diff(md)
    valid = np.isfinite(delta_md) & (delta_md > 0)
    if valid.sum() >= 10:
        z_velocity = np.diff(z)[valid] / delta_md[valid]
        tvt_velocity = np.diff(tvt)[valid] / delta_md[valid]
        design = np.column_stack([z_velocity, np.ones_like(z_velocity)])
        coefficients, _, _, _ = np.linalg.lstsq(design, tvt_velocity, rcond=None)
        beta = float(coefficients[0])
        intercept = float(coefficients[1])
        residual = tvt_velocity - (beta * z_velocity + intercept)
        sigma = max(float(np.std(residual)), 0.001)
    else:
        beta, intercept, sigma = -1.0, 0.0, 0.1

    tail = known.tail(min(20, len(known)))
    tail_tvt = pd.to_numeric(tail["TVT_input"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    tail_md = pd.to_numeric(tail["MD"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    tail_delta_md = np.diff(tail_md)
    tail_velocity = np.diff(tail_tvt) / tail_delta_md
    tail_valid = (
        np.isfinite(tail_velocity)
        & np.isfinite(tail_delta_md)
        & (tail_delta_md > 0)
    )
    initial_velocity = (
        float(np.median(tail_velocity[tail_valid]))
        if tail_valid.sum() >= 3
        else 0.0
    )
    return beta, intercept, sigma, initial_velocity


def predict_well(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    known = horizontal[horizontal["TVT_input"].notna()]
    evaluation = horizontal[horizontal["TVT_input"].isna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError("Well needs a known prefix and an evaluation interval.")

    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    reference_gr, reference_minimum, reference_step = dense_typewell_grid(
        typewell_tvt,
        typewell_gr,
    )
    smoothed_reference_gr = (
        pd.Series(reference_gr)
        .rolling(5, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    sigma = gr_noise_scale(known, typewell_tvt, typewell_gr)
    gr_full = (
        pd.to_numeric(horizontal["GR"], errors="coerce")
        .interpolate(limit_direction="both")
        .fillna(float(np.mean(typewell_gr)))
    )
    gr = gr_full.loc[evaluation.index].to_numpy(dtype=np.float64)
    smoothed_gr = (
        gr_full.rolling(5, center=True, min_periods=1)
        .mean()
        .loc[evaluation.index]
        .to_numpy(dtype=np.float64)
    )
    md = pd.to_numeric(evaluation["MD"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    z = pd.to_numeric(evaluation["Z"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    last_known = known.iloc[-1]
    start_md = float(last_known["MD"])
    start_z = float(last_known["Z"])
    start_tvt = float(last_known["TVT_input"])
    surface_rate = initial_surface_rate(known)

    surface_tight = particle_filter_surface(
        md,
        z,
        gr,
        reference_gr,
        reference_minimum,
        reference_step,
        sigma,
        start_md,
        start_tvt + start_z,
        surface_rate,
        N_PARTICLES,
        17,
        0.3,
    )
    surface_wide = particle_filter_surface(
        md,
        z,
        gr,
        reference_gr,
        reference_minimum,
        reference_step,
        sigma,
        start_md,
        start_tvt + start_z,
        surface_rate,
        N_PARTICLES,
        73,
        4.5,
    )
    beta, intercept, velocity_sigma, initial_velocity = tvt_velocity_model(known)
    tvt_track = particle_filter_tvt(
        md,
        z,
        gr,
        smoothed_gr,
        reference_gr,
        smoothed_reference_gr,
        reference_minimum,
        reference_step,
        sigma,
        start_md,
        start_z,
        start_tvt,
        initial_velocity,
        beta,
        intercept,
        velocity_sigma,
        N_PARTICLES,
        29,
    )
    prediction = (surface_tight + surface_wide + tvt_track) / 3.0
    return evaluation.index.to_numpy(dtype=np.int64), prediction


def main() -> None:
    input_dir = find_input_dir()
    sample = pd.read_csv(input_dir / "sample_submission.csv")
    sample_ids = set(sample["id"].astype(str))
    prediction_by_id: dict[str, float] = {}
    contact_wells = 0
    particle_wells = 0

    for horizontal_path in sorted((input_dir / "test").glob("*__horizontal_well.csv")):
        well_id = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        contact = contact_prediction(input_dir, well_id, horizontal)
        if contact is not None:
            row_indices, predictions = contact
            contact_wells += 1
        else:
            typewell = pd.read_csv(input_dir / "test" / f"{well_id}__typewell.csv")
            row_indices, predictions = predict_well(horizontal, typewell)
            particle_wells += 1
        for row_index, prediction in zip(row_indices, predictions):
            row_id = f"{well_id}_{row_index}"
            if row_id in sample_ids:
                prediction_by_id[row_id] = float(prediction)

    missing = [
        row_id
        for row_id in sample["id"].astype(str)
        if row_id not in prediction_by_id
    ]
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} submission rows.")

    submission = sample[["id"]].copy()
    submission["tvt"] = (
        submission["id"].astype(str).map(prediction_by_id).astype(float)
    )
    output_path = OUTPUT_PATH
    if not output_path.parent.exists():
        output_path = Path("outputs/submissions/rogii_v003_contact_particle_kernel.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    print(
        {
            "method": "matched formation contact with pf_all_mean fallback",
            "output": str(output_path),
            "rows": len(submission),
            "missing_ids": len(missing),
            "contact_wells": contact_wells,
            "particle_wells": particle_wells,
            "prediction_min": float(submission["tvt"].min()),
            "prediction_max": float(submission["tvt"].max()),
            "prediction_mean": float(submission["tvt"].mean()),
        }
    )


if __name__ == "__main__":
    main()
