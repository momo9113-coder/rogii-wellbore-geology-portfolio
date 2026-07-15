from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
import xgboost as xgb
COMPETITION = 'rogii-wellbore-geology-prediction'
BEAM_VARIANTS = {'cons': (10, 20.0, 144.0, 2), 'loose': (10, 8.0, 64.0, 2), 'vcons': (8, 35.0, 220.0, 1), 'sm5': (10, 14.0, 90.0, 5), 'vloose': (20, 4.0, 36.0, 3), 'mid': (12, 12.0, 100.0, 3), 'stiff': (15, 25.0, 180.0, 2)}
PF_PARTICLES = 192
PF_GR_SIGMA_MIN = 10.0
PF_GR_SIGMA_MAX = 60.0
PF_GR_SIGMA_DEFAULT = 30.0

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error ** 2)))

def robust_slope(x: pd.Series, y: pd.Series, default: float=0.0) -> float:
    xv = pd.to_numeric(x, errors='coerce').to_numpy(dtype=np.float64)
    yv = pd.to_numeric(y, errors='coerce').to_numpy(dtype=np.float64)
    valid = np.isfinite(xv) & np.isfinite(yv)
    if valid.sum() < 2 or np.std(xv[valid]) < 1e-06:
        return default
    return float(np.polyfit(xv[valid], yv[valid], 1)[0])

def nearest_index(values: np.ndarray, target: float) -> int:
    idx = int(np.searchsorted(values, target, side='left'))
    if idx >= len(values):
        return len(values) - 1
    if idx > 0 and abs(values[idx - 1] - target) <= abs(values[idx] - target):
        return idx - 1
    return idx

@njit(cache=True)
def beam_search_indices(query_gr: np.ndarray, reference_gr: np.ndarray, start_index: int, beam_size: int, movement_cost: float, error_scale: float) -> np.ndarray:
    n_steps = len(query_gr)
    n_reference = len(reference_gr)
    max_candidates = beam_size * 6
    beam_indices = np.zeros(beam_size, dtype=np.int64)
    beam_indices[0] = start_index
    beam_costs = np.full(beam_size, 1e+30)
    beam_costs[0] = 0.0
    beam_count = 1
    history_indices = np.zeros((n_steps, beam_size), dtype=np.int64)
    history_parents = np.zeros((n_steps, beam_size), dtype=np.int64)
    candidate_indices = np.zeros(max_candidates, dtype=np.int64)
    candidate_costs = np.full(max_candidates, 1e+30)
    candidate_parents = np.zeros(max_candidates, dtype=np.int64)
    for step in range(n_steps):
        observed_gr = query_gr[step]
        candidate_count = 0
        for beam_pos in range(beam_count):
            current_index = beam_indices[beam_pos]
            current_cost = beam_costs[beam_pos]
            for delta in range(-2, 3):
                next_index = current_index + delta
                if next_index < 0 or next_index >= n_reference:
                    continue
                difference = observed_gr - reference_gr[next_index]
                total_cost = current_cost + difference * difference / error_scale + movement_cost * abs(delta)
                existing = -1
                for candidate_pos in range(candidate_count):
                    if candidate_indices[candidate_pos] == next_index:
                        existing = candidate_pos
                        break
                if existing >= 0:
                    if total_cost < candidate_costs[existing]:
                        candidate_costs[existing] = total_cost
                        candidate_parents[existing] = beam_pos
                elif candidate_count < max_candidates:
                    candidate_indices[candidate_count] = next_index
                    candidate_costs[candidate_count] = total_cost
                    candidate_parents[candidate_count] = beam_pos
                    candidate_count += 1
        kept = min(beam_size, candidate_count)
        for left in range(kept):
            best = left
            for right in range(left + 1, candidate_count):
                if candidate_costs[right] < candidate_costs[best]:
                    best = right
            if best != left:
                candidate_indices[left], candidate_indices[best] = (candidate_indices[best], candidate_indices[left])
                candidate_costs[left], candidate_costs[best] = (candidate_costs[best], candidate_costs[left])
                candidate_parents[left], candidate_parents[best] = (candidate_parents[best], candidate_parents[left])
        history_indices[step, :kept] = candidate_indices[:kept]
        history_parents[step, :kept] = candidate_parents[:kept]
        beam_indices[:kept] = candidate_indices[:kept]
        beam_costs[:kept] = candidate_costs[:kept]
        beam_count = kept
    best_beam = 0
    for beam_pos in range(1, beam_count):
        if beam_costs[beam_pos] < beam_costs[best_beam]:
            best_beam = beam_pos
    path = np.zeros(n_steps, dtype=np.int64)
    parent = best_beam
    for step in range(n_steps - 1, -1, -1):
        path[step] = history_indices[step, parent]
        parent = history_parents[step, parent]
    return path

@njit(cache=True)
def interpolate_uniform_grid(grid: np.ndarray, value: float, minimum: float, step: float) -> float:
    position = (value - minimum) / step
    index = int(position)
    if index < 0:
        return grid[0]
    if index >= len(grid) - 1:
        return grid[-1]
    fraction = position - index
    return grid[index] * (1.0 - fraction) + grid[index + 1] * fraction

@njit(cache=True)
def systematic_resample(position: np.ndarray, rate: np.ndarray, weights: np.ndarray, position_roughness: float, rate_roughness: float) -> tuple[np.ndarray, np.ndarray]:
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
        new_position[particle] = position[source] + position_roughness * np.random.randn()
        new_rate[particle] = rate[source] + rate_roughness * np.random.randn()
    return (new_position, new_rate)

@njit(cache=True)
def particle_filter_surface(md: np.ndarray, z: np.ndarray, gr: np.ndarray, reference_gr: np.ndarray, reference_minimum: float, reference_step: float, gr_sigma: float, start_md: float, start_surface: float, initial_rate: float, n_particles: int, seed: int, initial_spread: float) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    position = np.empty(n_particles, dtype=np.float64)
    rate = np.empty(n_particles, dtype=np.float64)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    for particle in range(n_particles):
        position[particle] = start_surface + initial_spread * np.random.randn()
        rate[particle] = initial_rate + 0.01 * np.random.randn()
    predictions = np.empty(len(md), dtype=np.float64)
    uncertainty = np.empty(len(md), dtype=np.float64)
    previous_md = start_md
    reference_maximum = reference_minimum + reference_step * (len(reference_gr) - 1)
    for row in range(len(md)):
        md_step = max(md[row] - previous_md, 1.0)
        for particle in range(n_particles):
            rate[particle] = 0.998 * rate[particle] + 0.002 * np.random.randn()
            position[particle] += rate[particle] * md_step + 0.005 * np.random.randn()
            tvt = position[particle] - z[row]
            tvt = min(max(tvt, reference_minimum - 50.0), reference_maximum + 50.0)
            position[particle] = tvt + z[row]
        if np.isfinite(gr[row]):
            weight_sum = 0.0
            for particle in range(n_particles):
                expected_gr = interpolate_uniform_grid(reference_gr, position[particle] - z[row], reference_minimum, reference_step)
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
            position, rate = systematic_resample(position, rate, weights, 0.1, 0.001)
            weights[:] = 1.0 / n_particles
        mean_tvt = 0.0
        for particle in range(n_particles):
            mean_tvt += weights[particle] * (position[particle] - z[row])
        variance = 0.0
        for particle in range(n_particles):
            difference = position[particle] - z[row] - mean_tvt
            variance += weights[particle] * difference * difference
        predictions[row] = mean_tvt
        uncertainty[row] = np.sqrt(max(variance, 0.0))
        previous_md = md[row]
    return (predictions, uncertainty)

@njit(cache=True)
def particle_filter_tvt(md: np.ndarray, z: np.ndarray, gr: np.ndarray, smoothed_gr: np.ndarray, reference_gr: np.ndarray, smoothed_reference_gr: np.ndarray, reference_minimum: float, reference_step: float, gr_sigma: float, start_md: float, start_z: float, start_tvt: float, initial_velocity: float, z_beta: float, z_intercept: float, velocity_sigma: float, n_particles: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    position = np.empty(n_particles, dtype=np.float64)
    velocity = np.empty(n_particles, dtype=np.float64)
    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    for particle in range(n_particles):
        position[particle] = start_tvt + 0.5 * np.random.randn()
        velocity[particle] = initial_velocity + 0.02 * np.random.randn()
    predictions = np.empty(len(md), dtype=np.float64)
    uncertainty = np.empty(len(md), dtype=np.float64)
    previous_md = start_md
    previous_z = start_z
    reference_maximum = reference_minimum + reference_step * (len(reference_gr) - 1)
    for row in range(len(md)):
        md_step = max(md[row] - previous_md, 1.0)
        expected_velocity = z_beta * ((z[row] - previous_z) / md_step) + z_intercept
        for particle in range(n_particles):
            velocity[particle] = 0.993 * velocity[particle] + 0.005 * np.random.randn()
            position[particle] += velocity[particle] * md_step + 0.01 * np.random.randn()
            position[particle] = min(max(position[particle], reference_minimum - 50.0), reference_maximum + 50.0)
        weight_sum = 0.0
        for particle in range(n_particles):
            raw_expected = interpolate_uniform_grid(reference_gr, position[particle], reference_minimum, reference_step)
            raw_error = (gr[row] - raw_expected) / gr_sigma
            raw_likelihood = max(np.exp(-0.5 * raw_error * raw_error), 1e-300)
            smooth_expected = interpolate_uniform_grid(smoothed_reference_gr, position[particle], reference_minimum, reference_step)
            smooth_error = (smoothed_gr[row] - smooth_expected) / (1.5 * gr_sigma)
            smooth_likelihood = max(np.exp(-0.5 * smooth_error * smooth_error), 1e-300)
            observation_likelihood = 0.7 * raw_likelihood + 0.3 * smooth_likelihood
            velocity_error = (velocity[particle] - expected_velocity) / max(2.0 * velocity_sigma, 0.005)
            velocity_likelihood = max(np.exp(-0.5 * velocity_error * velocity_error), 1e-300)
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
            position, velocity = systematic_resample(position, velocity, weights, 0.2, 0.003)
            weights[:] = 1.0 / n_particles
        mean_tvt = 0.0
        for particle in range(n_particles):
            mean_tvt += weights[particle] * position[particle]
        variance = 0.0
        for particle in range(n_particles):
            difference = position[particle] - mean_tvt
            variance += weights[particle] * difference * difference
        predictions[row] = mean_tvt
        uncertainty[row] = np.sqrt(max(variance, 0.0))
        previous_md = md[row]
        previous_z = z[row]
    return (predictions, uncertainty)

def prepare_typewell(typewell: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    clean = typewell[['TVT', 'GR']].copy()
    clean['TVT'] = pd.to_numeric(clean['TVT'], errors='coerce')
    clean['GR'] = pd.to_numeric(clean['GR'], errors='coerce')
    clean = clean.dropna().sort_values('TVT').drop_duplicates('TVT')
    if len(clean) < 3:
        raise ValueError('Typewell needs at least three finite TVT/GR points.')
    return (clean['TVT'].to_numpy(dtype=np.float64), clean['GR'].to_numpy(dtype=np.float64))

def smooth_gr(values: pd.Series, fallback: float, radius: int) -> np.ndarray:
    series = pd.to_numeric(values, errors='coerce').interpolate(limit_direction='both')
    series = series.fillna(fallback)
    if radius > 0:
        series = series.rolling(radius * 2 + 1, center=True, min_periods=1).mean()
    return series.to_numpy(dtype=np.float64)

def dense_typewell_grid(typewell_tvt: np.ndarray, typewell_gr: np.ndarray, step: float=0.2) -> tuple[np.ndarray, float, float]:
    minimum = float(np.min(typewell_tvt))
    maximum = float(np.max(typewell_tvt))
    tvt_grid = np.arange(minimum, maximum + step, step, dtype=np.float64)
    gr_grid = np.interp(tvt_grid, typewell_tvt, typewell_gr)
    return (gr_grid.astype(np.float64), minimum, float(step))

def gr_noise_scale(known: pd.DataFrame, typewell_tvt: np.ndarray, typewell_gr: np.ndarray) -> float:
    known_tvt = pd.to_numeric(known['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    known_gr = pd.to_numeric(known['GR'], errors='coerce').to_numpy(dtype=np.float64)
    valid = np.isfinite(known_tvt) & np.isfinite(known_gr)
    if valid.sum() < 20:
        return PF_GR_SIGMA_DEFAULT
    reference = np.interp(known_tvt[valid], typewell_tvt, typewell_gr)
    sigma = float(np.std(known_gr[valid] - reference))
    return float(np.clip(sigma, PF_GR_SIGMA_MIN, PF_GR_SIGMA_MAX))

def initial_surface_rate(known: pd.DataFrame) -> float:
    tail = known.tail(min(30, len(known)))
    tvt = pd.to_numeric(tail['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    z = pd.to_numeric(tail['Z'], errors='coerce').to_numpy(dtype=np.float64)
    md = pd.to_numeric(tail['MD'], errors='coerce').to_numpy(dtype=np.float64)
    delta_md = np.diff(md)
    rates = (np.diff(tvt) + np.diff(z)) / delta_md
    valid = np.isfinite(rates) & np.isfinite(delta_md) & (delta_md > 0)
    return float(np.median(rates[valid])) if valid.sum() >= 3 else 0.0

def tvt_velocity_model(known: pd.DataFrame) -> tuple[float, float, float, float]:
    tvt = pd.to_numeric(known['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    z = pd.to_numeric(known['Z'], errors='coerce').to_numpy(dtype=np.float64)
    md = pd.to_numeric(known['MD'], errors='coerce').to_numpy(dtype=np.float64)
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
        beta, intercept, sigma = (-1.0, 0.0, 0.1)
    tail = known.tail(min(20, len(known)))
    tail_tvt = pd.to_numeric(tail['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    tail_md = pd.to_numeric(tail['MD'], errors='coerce').to_numpy(dtype=np.float64)
    tail_delta_md = np.diff(tail_md)
    tail_velocity = np.diff(tail_tvt) / tail_delta_md
    tail_valid = np.isfinite(tail_velocity) & np.isfinite(tail_delta_md) & (tail_delta_md > 0)
    initial_velocity = float(np.median(tail_velocity[tail_valid])) if tail_valid.sum() >= 3 else 0.0
    return (beta, intercept, sigma, initial_velocity)

def predict_particle_candidates(horizontal: pd.DataFrame, typewell: pd.DataFrame, n_particles: int=PF_PARTICLES) -> dict[str, np.ndarray]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    if len(known) < 10 or evaluation.empty:
        return {}
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    reference_gr, reference_minimum, reference_step = dense_typewell_grid(typewell_tvt, typewell_gr)
    smoothed_reference_gr = pd.Series(reference_gr).rolling(5, center=True, min_periods=1).mean().to_numpy(dtype=np.float64)
    sigma = gr_noise_scale(known, typewell_tvt, typewell_gr)
    gr_full = pd.to_numeric(horizontal['GR'], errors='coerce').interpolate(limit_direction='both').fillna(float(np.mean(typewell_gr)))
    gr = gr_full.loc[evaluation.index].to_numpy(dtype=np.float64)
    smoothed_gr = gr_full.rolling(5, center=True, min_periods=1).mean().loc[evaluation.index].to_numpy(dtype=np.float64)
    md = pd.to_numeric(evaluation['MD'], errors='coerce').to_numpy(dtype=np.float64)
    z = pd.to_numeric(evaluation['Z'], errors='coerce').to_numpy(dtype=np.float64)
    last_known = known.iloc[-1]
    start_md = float(last_known['MD'])
    start_z = float(last_known['Z'])
    start_tvt = float(last_known['TVT_input'])
    surface_rate = initial_surface_rate(known)
    surface_tight, surface_tight_std = particle_filter_surface(md, z, gr, reference_gr, reference_minimum, reference_step, sigma, start_md, start_tvt + start_z, surface_rate, n_particles, 17, 0.3)
    surface_wide, surface_wide_std = particle_filter_surface(md, z, gr, reference_gr, reference_minimum, reference_step, sigma, start_md, start_tvt + start_z, surface_rate, n_particles, 73, 4.5)
    beta, intercept, velocity_sigma, initial_velocity = tvt_velocity_model(known)
    tvt_track, tvt_track_std = particle_filter_tvt(md, z, gr, smoothed_gr, reference_gr, smoothed_reference_gr, reference_minimum, reference_step, sigma, start_md, start_z, start_tvt, initial_velocity, beta, intercept, velocity_sigma, n_particles, 29)
    return {'pf_surface_tight': surface_tight, 'pf_surface_wide': surface_wide, 'pf_surface_mean': 0.5 * (surface_tight + surface_wide), 'pf_tvt': tvt_track, 'pf_all_mean': (surface_tight + surface_wide + tvt_track) / 3.0, 'pf_surface_tight_std': surface_tight_std, 'pf_surface_wide_std': surface_wide_std, 'pf_tvt_std': tvt_track_std}

def predict_candidates(horizontal: pd.DataFrame, typewell: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    if len(known) < 2 or evaluation.empty:
        raise ValueError('Well must contain a known prefix and an evaluation interval.')
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    last_known = known.iloc[-1]
    last_known_tvt = float(last_known['TVT_input'])
    start_index = nearest_index(typewell_tvt, last_known_tvt)
    predictions: dict[str, np.ndarray] = {}
    beam_stack = []
    for name, (beam_size, movement_cost, error_scale, radius) in BEAM_VARIANTS.items():
        query_gr = smooth_gr(evaluation['GR'], float(np.mean(typewell_gr)), radius)
        path = beam_search_indices(query_gr, typewell_gr, start_index, beam_size, movement_cost, error_scale)
        candidate = typewell_tvt[path].astype(np.float64)
        predictions[name] = candidate
        beam_stack.append(candidate)
    stacked = np.vstack(beam_stack)
    predictions['beam_mean'] = np.mean(stacked, axis=0)
    predictions['beam_median'] = np.median(stacked, axis=0)
    predictions['cons_sm5'] = 0.5 * (predictions['cons'] + predictions['sm5'])
    predictions['core_mean'] = np.mean(np.vstack([predictions['cons'], predictions['sm5'], predictions['mid']]), axis=0)
    flat = np.full(len(evaluation), last_known_tvt, dtype=np.float64)
    predictions['flat'] = flat
    md_delta = pd.to_numeric(evaluation['MD'], errors='coerce').to_numpy(dtype=np.float64) - float(last_known['MD'])
    all_slope = robust_slope(known['MD'], known['TVT_input'])
    recent = known.tail(min(200, len(known)))
    recent_slope = robust_slope(recent['MD'], recent['TVT_input'], default=all_slope)
    predictions['slope_all'] = last_known_tvt + all_slope * md_delta
    predictions['slope_recent'] = last_known_tvt + recent_slope * md_delta
    particle_predictions = predict_particle_candidates(horizontal, typewell)
    uncertainty_names = [name for name in particle_predictions if name.endswith('_std')]
    for name in uncertainty_names:
        particle_predictions.pop(name)
    predictions.update(particle_predictions)
    if particle_predictions:
        predictions['pf_wide_hold15'] = 0.85 * predictions['pf_surface_wide'] + 0.15 * flat
        predictions['pf_mean_hold15'] = 0.85 * predictions['pf_surface_mean'] + 0.15 * flat
        predictions['pf_wide_beam10_hold15'] = 0.85 * (0.9 * predictions['pf_surface_wide'] + 0.1 * predictions['beam_mean']) + 0.15 * flat
    for name, values in predictions.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values[invalid] = flat[invalid]
            predictions[name] = values
    return (evaluation.index.to_numpy(dtype=np.int64), predictions)

def well_paths(data_dir: Path, split: str) -> list[Path]:
    return sorted((data_dir / split).glob('*__horizontal_well.csv'))

def typewell_path(horizontal_path: Path) -> Path:
    well_id = horizontal_path.name.split('__', 1)[0]
    return horizontal_path.parent / f'{well_id}__typewell.csv'

def validate(data_dir: Path, max_wells: int | None, report_path: Path, per_well_path: Path) -> dict[str, object]:
    paths = well_paths(data_dir, 'train')
    if max_wells is not None:
        paths = paths[:max_wells]
    totals: dict[str, dict[str, float]] = {}
    per_well_rows: list[dict[str, object]] = []
    started = time.time()
    processed = 0
    for position, horizontal_path in enumerate(paths, start=1):
        well_id = horizontal_path.name.split('__', 1)[0]
        try:
            horizontal = pd.read_csv(horizontal_path)
            typewell = pd.read_csv(typewell_path(horizontal_path))
            evaluation_indices, candidates = predict_candidates(horizontal, typewell)
            target = pd.to_numeric(horizontal.loc[evaluation_indices, 'TVT'], errors='coerce').to_numpy(dtype=np.float64)
            valid = np.isfinite(target)
            if not valid.any():
                continue
            row: dict[str, object] = {'well': well_id, 'rows': int(valid.sum())}
            for method, prediction in candidates.items():
                pred = prediction[valid]
                true = target[valid]
                error = true - pred
                method_rmse = float(np.sqrt(np.mean(error ** 2)))
                row[method] = method_rmse
                state = totals.setdefault(method, {'sse': 0.0, 'rows': 0.0})
                state['sse'] += float(np.sum(error ** 2))
                state['rows'] += float(len(error))
            per_well_rows.append(row)
            processed += 1
        except Exception as exc:
            per_well_rows.append({'well': well_id, 'rows': 0, 'error': str(exc)})
        if position == 1 or position % 100 == 0 or position == len(paths):
            print(f'Validated {position}/{len(paths)} wells in {time.time() - started:.1f}s')
    valid_rows = pd.DataFrame([row for row in per_well_rows if int(row.get('rows', 0)) > 0])
    summary: dict[str, dict[str, float]] = {}
    for method, state in totals.items():
        well_values = pd.to_numeric(valid_rows[method], errors='coerce')
        summary[method] = {'pooled_rmse': float(np.sqrt(state['sse'] / state['rows'])), 'mean_well_rmse': float(well_values.mean()), 'median_well_rmse': float(well_values.median()), 'p90_well_rmse': float(well_values.quantile(0.9))}
    ranking = sorted(summary, key=lambda name: summary[name]['pooled_rmse'])
    report: dict[str, object] = {'source_note': 'Beam-search and particle-filter families reimplemented from publicly shared ROGII methods; see docs/08_public_method_sources.md.', 'data_dir': str(data_dir), 'wells_requested': len(paths), 'wells_processed': processed, 'rows_evaluated': int(sum((state['rows'] for state in totals.values())) / max(len(totals), 1)), 'elapsed_seconds': time.time() - started, 'ranking': ranking, 'methods': summary}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    per_well_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    pd.DataFrame(per_well_rows).to_csv(per_well_path, index=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report

def create_submission(data_dir: Path, method: str, output_path: Path) -> dict[str, object]:
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    sample_ids = set(sample['id'].astype(str))
    prediction_by_id: dict[str, float] = {}
    flat_by_id: dict[str, float] = {}
    for horizontal_path in well_paths(data_dir, 'test'):
        well_id = horizontal_path.name.split('__', 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates = predict_candidates(horizontal, typewell)
        if method not in candidates:
            raise ValueError(f'Unknown method {method!r}. Available: {sorted(candidates)}')
        for row_index, prediction, flat in zip(evaluation_indices, candidates[method], candidates['flat']):
            row_id = f'{well_id}_{row_index}'
            if row_id in sample_ids:
                prediction_by_id[row_id] = float(prediction)
                flat_by_id[row_id] = float(flat)
    missing = [row_id for row_id in sample['id'].astype(str) if row_id not in prediction_by_id]
    fallback = float(np.median(list(flat_by_id.values()))) if flat_by_id else 0.0
    for row_id in missing:
        prediction_by_id[row_id] = fallback
    submission = sample[['id']].copy()
    submission['tvt'] = submission['id'].astype(str).map(prediction_by_id).astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    result = {'method': method, 'output': str(output_path), 'rows': int(len(submission)), 'missing_ids_filled': len(missing), 'prediction_min': float(submission['tvt'].min()), 'prediction_max': float(submission['tvt'].max()), 'prediction_mean': float(submission['tvt'].mean())}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
DEFAULT_PARAMS = {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist', 'device': 'cuda', 'max_depth': 8, 'min_child_weight': 20.0, 'eta': 0.035, 'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_lambda': 20.0, 'reg_alpha': 0.25, 'max_bin': 256, 'seed': 20260715}
CANDIDATE_NAMES = ['pf_surface_tight', 'pf_surface_wide', 'pf_surface_mean', 'pf_tvt', 'pf_all_mean', 'beam_mean', 'flat', 'pf_wide_hold15', 'pf_mean_hold15']

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))

def finite_value(value: float, fallback: float=0.0) -> float:
    return float(value) if np.isfinite(value) else fallback

def rolling_values(series: pd.Series, window: int, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rolling = series.rolling(window, center=True, min_periods=1)
    mean = rolling.mean().iloc[index].to_numpy(dtype=np.float32)
    std = rolling.std().fillna(0.0).iloc[index].to_numpy(dtype=np.float32)
    return (mean, std)

def build_well_features(horizontal_path: Path, split: str) -> tuple[pd.DataFrame, np.ndarray | None, str]:
    horizontal = pd.read_csv(horizontal_path)
    typewell = pd.read_csv(typewell_path(horizontal_path))
    well_id = horizontal_path.name.split('__', 1)[0]
    evaluation_indices, candidates = predict_candidates(horizontal, typewell)
    evaluation = horizontal.loc[evaluation_indices].copy()
    known = horizontal[horizontal['TVT_input'].notna()].copy()
    if evaluation.empty or len(known) < 10:
        raise ValueError('Well needs a known prefix and hidden evaluation rows.')
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    last_known = known.iloc[-1]
    last_tvt = float(last_known['TVT_input'])
    last_md = float(last_known['MD'])
    last_x = float(last_known['X'])
    last_y = float(last_known['Y'])
    last_z = float(last_known['Z'])
    gr_full = pd.to_numeric(horizontal['GR'], errors='coerce').interpolate(limit_direction='both').fillna(float(np.mean(typewell_gr)))
    gr_eval = gr_full.iloc[evaluation_indices].to_numpy(dtype=np.float32)
    md_eval = pd.to_numeric(evaluation['MD'], errors='coerce').to_numpy(dtype=np.float32)
    z_eval = pd.to_numeric(evaluation['Z'], errors='coerce').to_numpy(dtype=np.float32)
    x_eval = pd.to_numeric(evaluation['X'], errors='coerce').to_numpy(dtype=np.float32)
    y_eval = pd.to_numeric(evaluation['Y'], errors='coerce').to_numpy(dtype=np.float32)
    flat = np.asarray(candidates['flat'], dtype=np.float32)
    baseline = np.asarray(candidates['pf_all_mean'], dtype=np.float32)
    frame: dict[str, np.ndarray] = {}

    def add(name: str, values: np.ndarray | float) -> None:
        if np.isscalar(values):
            frame[name] = np.full(len(evaluation), float(values), dtype=np.float32)
        else:
            frame[name] = np.asarray(values, dtype=np.float32)
    add('baseline', baseline)
    for name in CANDIDATE_NAMES:
        candidate = np.asarray(candidates[name], dtype=np.float32)
        add(f'delta_{name}', candidate - flat)
    stacked = np.vstack([np.asarray(candidates[name]) for name in CANDIDATE_NAMES])
    add('candidate_mean_delta', np.mean(stacked, axis=0) - flat)
    add('candidate_std', np.std(stacked, axis=0))
    add('surface_vs_tvt', candidates['pf_surface_mean'] - candidates['pf_tvt'])
    add('surface_vs_beam', candidates['pf_surface_mean'] - candidates['beam_mean'])
    add('tvt_vs_flat', candidates['pf_tvt'] - flat)
    md_since = md_eval - last_md
    add('md_since', md_since)
    add('md_since_norm', md_since / max(float(md_eval[-1] - last_md), 1.0))
    add('row_frac', np.arange(len(evaluation), dtype=np.float32) / max(len(evaluation) - 1, 1))
    add('z', z_eval)
    add('dx', x_eval - last_x)
    add('dy', y_eval - last_y)
    add('dz', z_eval - last_z)
    add('dxy', np.sqrt((x_eval - last_x) ** 2 + (y_eval - last_y) ** 2))
    add('tvt_input_last', last_tvt)
    add('known_len', len(known))
    add('eval_len', len(evaluation))
    horizontal_gr = gr_full.astype(float)
    for window in (5, 21, 51, 101):
        mean, std = rolling_values(horizontal_gr, window, evaluation_indices)
        add(f'gr_mean_{window}', mean)
        add(f'gr_std_{window}', std)
    add('gr', gr_eval)
    add('gr_diff_1', horizontal_gr.diff().fillna(0.0).iloc[evaluation_indices].to_numpy())
    add('gr_diff_5', horizontal_gr.diff(5).fillna(0.0).iloc[evaluation_indices].to_numpy())
    add('gr_diff_15', horizontal_gr.diff(15).fillna(0.0).iloc[evaluation_indices].to_numpy())
    add('gr_lag_5', horizontal_gr.shift(5).bfill().iloc[evaluation_indices].to_numpy())
    add('gr_lead_5', horizontal_gr.shift(-5).ffill().iloc[evaluation_indices].to_numpy())
    add('gr_minus_last', gr_eval - float(gr_full.iloc[known.index[-1]]))
    candidate_names_for_log = ['flat', 'pf_surface_mean', 'pf_tvt', 'pf_all_mean', 'beam_mean']
    for name in candidate_names_for_log:
        reference_gr = np.interp(candidates[name], typewell_tvt, typewell_gr)
        add(f'gr_minus_tw_{name}', gr_eval - reference_gr)
        gradient = np.gradient(typewell_gr, typewell_tvt)
        add(f'tw_gradient_{name}', np.interp(candidates[name], typewell_tvt, gradient))
    known_tvt = pd.to_numeric(known['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    known_gr = gr_full.iloc[known.index].to_numpy(dtype=np.float64)
    known_reference = np.interp(known_tvt, typewell_tvt, typewell_gr)
    known_residual = known_gr - known_reference
    known_valid = np.isfinite(known_residual)
    known_rmse = float(np.sqrt(np.mean(known_residual[known_valid] ** 2))) if known_valid.any() else 0.0
    known_bias = float(np.mean(known_residual[known_valid])) if known_valid.any() else 0.0
    add('known_gr_sigma', gr_noise_scale(known, typewell_tvt, typewell_gr))
    add('known_gr_rmse', known_rmse)
    add('known_gr_bias', known_bias)
    add('known_gr_last', float(known_gr[-1]))
    add('typewell_min', float(typewell_tvt.min()))
    add('typewell_max', float(typewell_tvt.max()))
    add('typewell_range', float(typewell_tvt.max() - typewell_tvt.min()))
    add('typewell_gr_mean', float(typewell_gr.mean()))
    add('tvt_slope_recent', np.clip(robust_slope(known.tail(200)['MD'], known.tail(200)['TVT_input']), -1.0, 1.0))
    result = pd.DataFrame(frame).replace([np.inf, -np.inf], np.nan)
    for column in result.columns:
        median = result[column].median()
        result[column] = result[column].fillna(0.0 if not np.isfinite(median) else median)
    result = result.astype(np.float32)
    target = None
    if split == 'train':
        target = pd.to_numeric(evaluation['TVT'], errors='coerce').to_numpy(dtype=np.float32)
    return (result, target, well_id)

def build_dataset(data_dir: Path, split: str, max_wells: int | None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[str], list[str]]:
    paths = well_paths(data_dir, split)
    if max_wells is not None:
        paths = paths[:max_wells]
    frames: list[pd.DataFrame] = []
    targets: list[np.ndarray] = []
    wells: list[str] = []
    row_wells: list[str] = []
    started = time.time()
    for position, path in enumerate(paths, start=1):
        frame, target, well_id = build_well_features(path, split)
        frames.append(frame)
        row_wells.extend([well_id] * len(frame))
        if target is not None:
            targets.append(target)
        wells.append(well_id)
        if position == 1 or position % 100 == 0 or position == len(paths):
            print(f'Built {split} features {position}/{len(paths)} in {time.time() - started:.1f}s')
    if not frames:
        raise ValueError(f'No usable {split} wells found in {data_dir}.')
    matrix = pd.concat(frames, ignore_index=True).to_numpy(dtype=np.float32)
    target_array = np.concatenate(targets).astype(np.float32) if targets else None
    return (matrix, target_array, np.asarray(row_wells), wells, list(frames[0].columns))

def group_folds(row_wells: np.ndarray, n_folds: int) -> np.ndarray:
    unique_wells = sorted(np.unique(row_wells).tolist())
    if len(unique_wells) < n_folds:
        raise ValueError('Number of wells must be at least the number of folds.')
    fold_by_well = {well: index % n_folds for index, well in enumerate(unique_wells)}
    return np.asarray([fold_by_well[well] for well in row_wells], dtype=np.int8)

def train_model(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray, rounds: int, early_stopping: int) -> tuple[xgb.Booster, int]:
    train_matrix = xgb.DMatrix(x_train, label=y_train, missing=np.nan)
    valid_matrix = xgb.DMatrix(x_valid, label=y_valid, missing=np.nan)
    model = xgb.train(DEFAULT_PARAMS, train_matrix, num_boost_round=rounds, evals=[(valid_matrix, 'valid')], verbose_eval=False, early_stopping_rounds=early_stopping)
    best_iteration = int(model.best_iteration) if model.best_iteration is not None else rounds - 1
    return (model, best_iteration)

def validate_model(x: np.ndarray, target: np.ndarray, row_wells: np.ndarray, folds: int, stride: int, rounds: int, early_stopping: int) -> tuple[dict[str, object], np.ndarray, list[xgb.Booster], int, float]:
    fold_ids = group_folds(row_wells, folds)
    residual_target = target - x[:, 0]
    sampled = np.zeros(len(row_wells), dtype=bool)
    sampled[::max(stride, 1)] = True
    oof_residual = np.full(len(target), np.nan, dtype=np.float32)
    models: list[xgb.Booster] = []
    best_iterations: list[int] = []
    for fold in range(folds):
        train_mask = (fold_ids != fold) & sampled
        valid_mask = fold_ids == fold
        print(f'Training fold {fold + 1}/{folds}: train={int(train_mask.sum()):,}, valid={int(valid_mask.sum()):,}')
        model, best_iteration = train_model(x[train_mask], residual_target[train_mask], x[valid_mask], residual_target[valid_mask], rounds, early_stopping)
        oof_residual[valid_mask] = model.predict(xgb.DMatrix(x[valid_mask], missing=np.nan), iteration_range=(0, best_iteration + 1)).astype(np.float32)
        models.append(model)
        best_iterations.append(best_iteration + 1)
    baseline = x[:, 0].astype(np.float64)
    prediction = baseline + oof_residual
    valid = np.isfinite(oof_residual)
    baseline_rmse = rmse(target[valid], baseline[valid])
    model_rmse = rmse(target[valid], prediction[valid])
    true_residual = target[valid].astype(np.float64) - baseline[valid]
    model_residual = oof_residual[valid].astype(np.float64)
    denominator = float(np.sum(model_residual * model_residual))
    blend_alpha = float(np.sum(true_residual * model_residual) / denominator) if denominator > 1e-09 else 0.0
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    blend_prediction = baseline[valid] + blend_alpha * model_residual
    blend_rmse = rmse(target[valid], blend_prediction)
    clipped_residual = np.clip(oof_residual, -120.0, 120.0)
    clipped_rmse = rmse(target[valid], baseline[valid] + clipped_residual[valid])
    alpha_grid = {}
    for alpha in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        alpha_grid[str(alpha)] = rmse(target[valid], baseline[valid] + alpha * model_residual)
    summary = {'rows': int(valid.sum()), 'wells': int(len(np.unique(row_wells))), 'folds': folds, 'training_stride': stride, 'baseline_rmse': baseline_rmse, 'xgb_rmse': model_rmse, 'blend_alpha': blend_alpha, 'blend_rmse': blend_rmse, 'blend_grid_rmse': alpha_grid, 'xgb_clipped_rmse': clipped_rmse, 'relative_improvement': (baseline_rmse - model_rmse) / baseline_rmse, 'best_iterations': best_iterations, 'mean_best_iteration': float(np.mean(best_iterations))}
    return (summary, oof_residual, models, int(round(np.mean(best_iterations))), blend_alpha)

def per_well_report(target: np.ndarray, baseline: np.ndarray, prediction: np.ndarray, row_wells: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for well in sorted(np.unique(row_wells)):
        mask = row_wells == well
        rows.append({'well': well, 'rows': int(mask.sum()), 'baseline_rmse': rmse(target[mask], baseline[mask]), 'xgb_rmse': rmse(target[mask], prediction[mask]), 'improvement': rmse(target[mask], baseline[mask]) - rmse(target[mask], prediction[mask])})
    return pd.DataFrame(rows)

def create_submission(data_dir: Path, models: list[xgb.Booster], x_test: np.ndarray, test_wells: np.ndarray, output_path: Path, iterations: int, blend_alpha: float) -> dict[str, object]:
    residual = np.zeros(len(x_test), dtype=np.float32)
    test_matrix = xgb.DMatrix(x_test, missing=np.nan)
    for model in models:
        model_rounds = min(iterations, model.num_boosted_rounds())
        residual += model.predict(test_matrix, iteration_range=(0, model_rounds)).astype(np.float32) / len(models)
    prediction = x_test[:, 0] + blend_alpha * np.clip(residual, -120.0, 120.0)
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    prediction_by_id: dict[str, float] = {}
    offset = 0
    for horizontal_path in well_paths(data_dir, 'test'):
        horizontal = pd.read_csv(horizontal_path)
        evaluation_indices = horizontal.index[horizontal['TVT_input'].isna()].to_numpy()
        well_id = horizontal_path.name.split('__', 1)[0]
        count = len(evaluation_indices)
        for row_index, value in zip(evaluation_indices, prediction[offset:offset + count]):
            prediction_by_id[f'{well_id}_{row_index}'] = float(value)
        offset += count
    submission = sample[['id']].copy()
    submission['tvt'] = submission['id'].astype(str).map(prediction_by_id)
    missing = int(submission['tvt'].isna().sum())
    if missing:
        raise ValueError(f'Missing {missing} submission predictions.')
    submission['tvt'] = submission['tvt'].astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return {'output': str(output_path), 'rows': int(len(submission)), 'missing_ids': missing, 'prediction_min': float(submission['tvt'].min()), 'prediction_max': float(submission['tvt'].max()), 'prediction_mean': float(submission['tvt'].mean())}


def find_input_dir() -> Path:
    candidates = [
        Path('/kaggle/input/rogii-wellbore-geology-prediction'),
        Path('/kaggle/input/competitions/rogii-wellbore-geology-prediction'),
        Path('data/raw/rogii-wellbore-geology-prediction'),
    ]
    for candidate in candidates:
        if (candidate / 'sample_submission.csv').exists():
            return candidate
    root = Path('/kaggle/input')
    matches = sorted(root.rglob('sample_submission.csv')) if root.exists() else []
    if matches:
        return matches[0].parent
    raise FileNotFoundError('ROGII competition data was not found.')


def kernel_main() -> None:
    data_dir = find_input_dir()
    x_train, target, row_wells, _, _ = build_dataset(data_dir, 'train', None)
    if target is None:
        raise ValueError('Training target is unavailable.')
    validation, _, models, iterations, blend_alpha = validate_model(
        x_train,
        target,
        row_wells,
        folds=3,
        stride=5,
        rounds=300,
        early_stopping=50,
    )
    print(json.dumps(validation, indent=2))
    x_test, _, test_row_wells, _, _ = build_dataset(data_dir, 'test', None)
    output_path = (
        Path('/kaggle/working/submission.csv')
        if Path('/kaggle/working').exists()
        else Path('outputs/submissions/rogii_v003_kernel.csv')
    )
    result = create_submission(
        data_dir,
        models,
        x_test,
        test_row_wells,
        output_path,
        iterations,
        blend_alpha,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    kernel_main()
