from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree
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
MULTISEED_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
MULTISEED_PARTICLES = 128
BLEND_PENALTY = 0.1
BLEND_BASIS = ['flat', 'beam_vloose', 'beam_stiff', 'pf_surface_tight', 'pf_surface_wide', 'pf_tvt', 'multi_mean', 'multi_top1', 'multi_top2', 'multi_top4']
FIXED_BLEND_WEIGHTS = {'flat': 0.050182, 'beam_vloose': 0.048785, 'beam_stiff': 0.019187, 'pf_surface_tight': 0.224776, 'pf_surface_wide': 0.137826, 'pf_tvt': 0.248502, 'multi_mean': 0.0, 'multi_top1': 0.101318, 'multi_top2': 0.139374, 'multi_top4': 0.03005}
AUDIT_PENALTIES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
REPORT_METHODS = ['flat', 'beam_vloose', 'beam_stiff', 'pf_surface_tight', 'pf_surface_wide', 'pf_tvt', 'pf_all_mean', 'multi_mean', 'multi_top1', 'multi_top2', 'multi_top4', 'multi_lik3', 'multi_lik5', 'multi_lik8', 'multi_lik12', 'v004_robust_blend']

def rmse(actual: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(actual, dtype=np.float64) - np.asarray(prediction, dtype=np.float64)
    return float(np.sqrt(np.mean(error * error)))

@njit(cache=True)
def particle_filter_surface_scored(md: np.ndarray, z: np.ndarray, gr: np.ndarray, reference_gr: np.ndarray, reference_minimum: float, reference_step: float, gr_sigma: float, start_md: float, start_surface: float, initial_rate: float, n_particles: int, seed: int, initial_spread: float) -> tuple[np.ndarray, float]:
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
                expected_gr = interpolate_uniform_grid(reference_gr, position[particle] - z[row], reference_minimum, reference_step)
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
            position, rate = systematic_resample(position, rate, weights, 0.1, 0.001)
            weights[:] = 1.0 / n_particles
        mean_tvt = 0.0
        for particle in range(n_particles):
            mean_tvt += weights[particle] * (position[particle] - z[row])
        predictions[row] = mean_tvt
        previous_md = md[row]
    return (predictions, log_likelihood)

def predict_beam_candidates(horizontal: pd.DataFrame, typewell: pd.DataFrame) -> dict[str, np.ndarray]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    start_index = nearest_index(typewell_tvt, float(known['TVT_input'].iloc[-1]))
    predictions: dict[str, np.ndarray] = {}
    for source_name, output_name in (('vloose', 'beam_vloose'), ('stiff', 'beam_stiff')):
        beam_size, movement_cost, error_scale, radius = BEAM_VARIANTS[source_name]
        query_gr = smooth_gr(evaluation['GR'], float(np.mean(typewell_gr)), radius)
        path = beam_search_indices(query_gr, typewell_gr, start_index, beam_size, movement_cost, error_scale)
        predictions[output_name] = typewell_tvt[path].astype(np.float64)
    return predictions

def predict_multiseed_surface(horizontal: pd.DataFrame, typewell: pd.DataFrame, n_particles: int=MULTISEED_PARTICLES) -> dict[str, np.ndarray]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    typewell_tvt, typewell_gr = prepare_typewell(typewell)
    reference_gr, reference_minimum, reference_step = dense_typewell_grid(typewell_tvt, typewell_gr)
    sigma = gr_noise_scale(known, typewell_tvt, typewell_gr)
    gr = pd.to_numeric(horizontal['GR'], errors='coerce').interpolate(limit_direction='both').fillna(float(np.mean(typewell_gr))).loc[evaluation.index].to_numpy(dtype=np.float64)
    md = pd.to_numeric(evaluation['MD'], errors='coerce').to_numpy(dtype=np.float64)
    z = pd.to_numeric(evaluation['Z'], errors='coerce').to_numpy(dtype=np.float64)
    last_known = known.iloc[-1]
    initial_rate = initial_surface_rate(known)
    seed_predictions = []
    log_likelihoods = []
    for seed in MULTISEED_SEEDS:
        prediction, log_likelihood = particle_filter_surface_scored(md, z, gr, reference_gr, reference_minimum, reference_step, sigma, float(last_known['MD']), float(last_known['TVT_input'] + last_known['Z']), initial_rate, n_particles, seed, 4.5)
        seed_predictions.append(prediction)
        log_likelihoods.append(log_likelihood)
    matrix = np.stack(seed_predictions)
    likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
    order = np.argsort(likelihoods)[::-1]
    predictions = {'multi_mean': matrix.mean(axis=0), 'multi_top1': matrix[order[:1]].mean(axis=0), 'multi_top2': matrix[order[:2]].mean(axis=0), 'multi_top4': matrix[order[:4]].mean(axis=0)}
    shifted = likelihoods - likelihoods.max()
    for scale in (3.0, 5.0, 8.0, 12.0):
        weights = np.exp(shifted / scale)
        weights /= weights.sum()
        predictions[f'multi_lik{int(scale)}'] = weights @ matrix
    return predictions

def fixed_blend(candidates: dict[str, np.ndarray]) -> np.ndarray:
    prediction = np.zeros_like(candidates['flat'], dtype=np.float64)
    for name in BLEND_BASIS:
        prediction += FIXED_BLEND_WEIGHTS[name] * candidates[name]
    return prediction

def predict_candidates(horizontal: pd.DataFrame, typewell: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError('Well needs a known prefix and hidden evaluation rows.')
    particle = predict_particle_candidates(horizontal, typewell)
    flat = np.full(len(evaluation), float(known['TVT_input'].iloc[-1]), dtype=np.float64)
    candidates: dict[str, np.ndarray] = {'flat': flat, 'pf_surface_tight': np.asarray(particle['pf_surface_tight'], dtype=np.float64), 'pf_surface_wide': np.asarray(particle['pf_surface_wide'], dtype=np.float64), 'pf_tvt': np.asarray(particle['pf_tvt'], dtype=np.float64), 'pf_all_mean': np.asarray(particle['pf_all_mean'], dtype=np.float64)}
    candidates.update(predict_beam_candidates(horizontal, typewell))
    candidates.update(predict_multiseed_surface(horizontal, typewell))
    candidates['v004_robust_blend'] = fixed_blend(candidates)
    for name, values in candidates.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values = values.copy()
            values[invalid] = flat[invalid]
            candidates[name] = values
    return (evaluation.index.to_numpy(dtype=np.int64), candidates)
predict_v004_candidates = predict_candidates
FORMATIONS = ('ANCC', 'ASTNU', 'ASTNL', 'EGFDU', 'EGFDL', 'BUDA')
DENSE_K_VALUES = (10, 20, 40)
DENSE_SAMPLES_PER_WELL = 60
SPATIAL_BLEND_PENALTY = 0.3
SPATIAL_BLEND_METHODS = ['v004_robust_blend', 'dense10_EGFDL_late', 'dense20_EGFDL_late', 'dense40_ASTNL_full', 'dense40_EGFDL_late']
SPATIAL_BLEND_WEIGHTS = {'v004_robust_blend': 0.7892568554825253, 'dense10_EGFDL_late': 0.08328138616385486, 'dense20_EGFDL_late': 0.07310461802798637, 'dense40_ASTNL_full': 0.017674234004392626, 'dense40_EGFDL_late': 0.03668290632124088}
SPATIAL_REPORT_METHODS = [*SPATIAL_BLEND_METHODS, 'v005_spatial_blend']

class DenseSurfaceKNN:

    def __init__(self, train_paths: list[Path], samples_per_well: int=DENSE_SAMPLES_PER_WELL) -> None:
        xy_parts = []
        value_parts = []
        well_parts = []
        for path in train_paths:
            frame = pd.read_csv(path, usecols=['X', 'Y', *FORMATIONS]).dropna()
            if frame.empty:
                continue
            indices = np.linspace(0, len(frame) - 1, min(samples_per_well, len(frame)), dtype=int)
            sample = frame.iloc[indices]
            xy_parts.append(sample[['X', 'Y']].to_numpy(dtype=np.float64))
            value_parts.append(sample[list(FORMATIONS)].to_numpy(dtype=np.float64))
            well = path.name.split('__', 1)[0]
            well_parts.extend([well] * len(sample))
        if not xy_parts:
            raise ValueError('No training formation surfaces were found.')
        self.xy = np.concatenate(xy_parts)
        self.values = np.concatenate(value_parts)
        self.wells = np.asarray(well_parts, dtype=str)
        self.scale = np.where(self.xy.std(axis=0) < 1e-06, 1.0, self.xy.std(axis=0))
        self.tree = cKDTree(self.xy / self.scale)

    def predict_all_k(self, query: np.ndarray, exclude_well: str) -> dict[int, np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        result_parts = {k: [] for k in DENSE_K_VALUES}
        fetch = min(max(DENSE_K_VALUES) + DENSE_SAMPLES_PER_WELL + 20, len(self.xy))
        for start in range(0, len(query), 2048):
            chunk = query[start:start + 2048]
            distances, indices = self.tree.query(chunk / self.scale, k=fetch, workers=-1)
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
                weights = np.where(valid, 1.0 / (selected_distances + 0.001), 0.0)
                weight_sum = weights.sum(axis=1, keepdims=True)
                prediction = (self.values[selected_indices] * weights[:, :, None]).sum(axis=1) / np.maximum(weight_sum, 1e-12)
                result_parts[k].append(prediction)
        return {k: np.concatenate(parts) for k, parts in result_parts.items()}

def prefix_offsets(residual: np.ndarray) -> dict[str, float]:
    return {'full': float(np.median(residual)), 'late': float(np.median(residual[max(0, len(residual) - 50):]))}

def predict_dense_candidates(horizontal: pd.DataFrame, well: str, imputer: DenseSurfaceKNN) -> dict[str, np.ndarray]:
    known = horizontal[horizontal['TVT_input'].notna()]
    evaluation = horizontal[horizontal['TVT_input'].isna()]
    if len(known) < 10 or evaluation.empty:
        raise ValueError('Well needs a known prefix and hidden evaluation rows.')
    known_surfaces = imputer.predict_all_k(known[['X', 'Y']].to_numpy(dtype=np.float64), well)
    evaluation_surfaces = imputer.predict_all_k(evaluation[['X', 'Y']].to_numpy(dtype=np.float64), well)
    known_tvt = pd.to_numeric(known['TVT_input'], errors='coerce').to_numpy(dtype=np.float64)
    known_z = pd.to_numeric(known['Z'], errors='coerce').to_numpy(dtype=np.float64)
    evaluation_z = pd.to_numeric(evaluation['Z'], errors='coerce').to_numpy(dtype=np.float64)
    candidates: dict[str, np.ndarray] = {}
    for k, formation, offset_name in ((10, 'EGFDL', 'late'), (20, 'EGFDL', 'late'), (40, 'ASTNL', 'full'), (40, 'EGFDL', 'late')):
        formation_index = FORMATIONS.index(formation)
        residual = known_tvt + known_z - known_surfaces[k][:, formation_index]
        offset = prefix_offsets(residual)[offset_name]
        name = f'dense{k}_{formation}_{offset_name}'
        candidates[name] = -evaluation_z + evaluation_surfaces[k][:, formation_index] + offset
    return candidates

def spatial_fixed_blend(candidates: dict[str, np.ndarray]) -> np.ndarray:
    prediction = np.zeros_like(candidates['v004_robust_blend'], dtype=np.float64)
    for name in SPATIAL_BLEND_METHODS:
        prediction += SPATIAL_BLEND_WEIGHTS[name] * candidates[name]
    return prediction
PSEUDO_TRAIN_FRACTION = 0.6
GATE_ALPHA_BOUNDS = (0.0, 1.5)
GATE_FEATURE_NAMES = ('pseudo_alpha', 'pseudo_log_rmse_ratio', 'prefix_log_scale', 'evaluation_log_neighbor_distance', 'evaluation_log_spatial_disagreement')
GATE_COEFFICIENTS = np.asarray([1.79454807196045, 0.05159036225167593, 0.008189708837257047, -0.2091221585695501, -0.1477518863943174, -0.23064689014970585], dtype=np.float64)
GATE_MEDIANS = np.asarray([1.7220827869730186, -0.148698319958891, 2.0505924412976966, 0.013666357456420461, 1.4775241943820492], dtype=np.float64)
GATE_MEANS = np.asarray([1.2086678751646582, -0.0874184861481298, 2.087812837696181, 0.01722417414983571, 1.5594907514660903], dtype=np.float64)
GATE_SCALES = np.asarray([0.8625696755614685, 0.43230036495899243, 0.5642735027741705, 0.012994580559986604, 0.5808021078742832], dtype=np.float64)
GATE_SPATIAL_CONFIGS = ((10, 'EGFDL', 'late'), (20, 'EGFDL', 'late'), (40, 'ASTNL', 'full'), (40, 'EGFDL', 'late'))
GATE_REPORT_METHODS = ('v004_robust_blend', 'v005_spatial_blend', 'v006_reliability_gate')

class ReliabilityDenseSurfaceKNN(DenseSurfaceKNN):

    def __init__(self, train_paths: list[Path], samples_per_well: int=DENSE_SAMPLES_PER_WELL) -> None:
        super().__init__(train_paths, samples_per_well)
        self.samples_per_well = samples_per_well

    def predict_with_distance(self, query: np.ndarray, exclude_well: str) -> tuple[dict[int, np.ndarray], np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        prediction_parts = {k: [] for k in DENSE_K_VALUES}
        k20_distance_parts = []
        fetch = min(max(DENSE_K_VALUES) + self.samples_per_well + 20, len(self.xy))
        for start in range(0, len(query), 2048):
            chunk = query[start:start + 2048]
            distances, indices = self.tree.query(chunk / self.scale, k=fetch, workers=-1)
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
                    raise RuntimeError(f'Insufficient non-target neighbors for k={k}.')
                if np.any(self.wells[selected_indices] == exclude_well):
                    raise RuntimeError('Target-well formation leakage detected.')
                weights = 1.0 / (selected_distances + 0.001)
                weight_sum = weights.sum(axis=1, keepdims=True)
                prediction = (self.values[selected_indices] * weights[:, :, None]).sum(axis=1) / weight_sum
                prediction_parts[k].append(prediction)
                if k == 20:
                    k20_distance_parts.append(np.sum(weights * selected_distances, axis=1) / weight_sum[:, 0])
        return ({k: np.concatenate(parts) for k, parts in prediction_parts.items()}, np.concatenate(k20_distance_parts))

def robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))

def rmse(target: np.ndarray, prediction: np.ndarray) -> float:
    error = np.asarray(target) - np.asarray(prediction)
    return float(np.sqrt(np.mean(error * error)))

def dense_predictions(known_tvt: np.ndarray, known_z: np.ndarray, prediction_z: np.ndarray, known_surfaces: dict[int, np.ndarray], prediction_surfaces: dict[int, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    predictions = {}
    residuals = {}
    for k, formation, offset_name in GATE_SPATIAL_CONFIGS:
        formation_index = FORMATIONS.index(formation)
        residual = known_tvt + known_z - known_surfaces[k][:, formation_index]
        offset = prefix_offsets(residual)[offset_name]
        name = f'dense{k}_{formation}_{offset_name}'
        predictions[name] = -prediction_z + prediction_surfaces[k][:, formation_index] + offset
        residuals[name] = residual
    return (predictions, residuals)

def gate_alpha(feature_values: np.ndarray) -> float:
    values = np.asarray(feature_values, dtype=np.float64)
    values = np.where(np.isfinite(values), values, GATE_MEDIANS)
    standardized = (values - GATE_MEANS) / GATE_SCALES
    raw_alpha = GATE_COEFFICIENTS[0] + float(GATE_COEFFICIENTS[1:] @ standardized)
    return float(np.clip(raw_alpha, *GATE_ALPHA_BOUNDS))

def predict_candidates(horizontal: pd.DataFrame, typewell: pd.DataFrame, well: str, imputer: ReliabilityDenseSurfaceKNN) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    known_mask = horizontal['TVT_input'].notna().to_numpy()
    evaluation_mask = ~known_mask
    known_indices = horizontal.index.to_numpy()[known_mask]
    expected_evaluation_indices = horizontal.index.to_numpy()[evaluation_mask]
    known_count = int(known_mask.sum())
    if known_count < 20 or not evaluation_mask.any():
        raise ValueError('Well needs a known prefix and hidden evaluation rows.')
    surfaces, k20_distance = imputer.predict_with_distance(horizontal[['X', 'Y']].to_numpy(dtype=np.float64), well)
    known_surfaces = {k: values[known_mask] for k, values in surfaces.items()}
    evaluation_surfaces = {k: values[evaluation_mask] for k, values in surfaces.items()}
    evaluation_indices, v004_candidates = predict_v004_candidates(horizontal, typewell)
    if not np.array_equal(evaluation_indices, expected_evaluation_indices):
        raise RuntimeError(f'Evaluation index mismatch for {well}.')
    v004 = np.asarray(v004_candidates['v004_robust_blend'], dtype=np.float64)
    known = horizontal.loc[known_indices]
    evaluation = horizontal.loc[evaluation_indices]
    known_tvt = known['TVT_input'].to_numpy(dtype=np.float64)
    known_z = known['Z'].to_numpy(dtype=np.float64)
    evaluation_z = evaluation['Z'].to_numpy(dtype=np.float64)
    spatial, residuals = dense_predictions(known_tvt, known_z, evaluation_z, known_surfaces, evaluation_surfaces)
    candidates = {'v004_robust_blend': v004, **spatial}
    v005 = spatial_fixed_blend(candidates)
    cut = int(np.floor(PSEUDO_TRAIN_FRACTION * known_count))
    cut = min(max(cut, 10), known_count - 10)
    pseudo_indices = known_indices[cut:]
    pseudo_frame = horizontal.copy()
    pseudo_frame.loc[pseudo_indices, 'TVT_input'] = np.nan
    pseudo_all_indices, pseudo_v004_candidates = predict_v004_candidates(pseudo_frame, typewell)
    pseudo_positions = np.searchsorted(pseudo_all_indices, pseudo_indices)
    if not np.array_equal(pseudo_all_indices[pseudo_positions], pseudo_indices):
        raise RuntimeError(f'Pseudo-validation index mismatch for {well}.')
    pseudo_v004 = np.asarray(pseudo_v004_candidates['v004_robust_blend'], dtype=np.float64)[pseudo_positions]
    pseudo_spatial, _ = dense_predictions(known_tvt[:cut], known_z[:cut], known_z[cut:], {k: values[:cut] for k, values in known_surfaces.items()}, {k: values[cut:] for k, values in known_surfaces.items()})
    pseudo_candidates = {'v004_robust_blend': pseudo_v004, **pseudo_spatial}
    pseudo_v005 = spatial_fixed_blend(pseudo_candidates)
    pseudo_target = known_tvt[cut:]
    pseudo_error_v004 = pseudo_target - pseudo_v004
    pseudo_delta = pseudo_v005 - pseudo_v004
    denominator = float(pseudo_delta @ pseudo_delta)
    pseudo_alpha = float(pseudo_error_v004 @ pseudo_delta / denominator) if denominator > 1e-12 else 1.0
    pseudo_alpha = float(np.clip(pseudo_alpha, 0.0, 2.0))
    pseudo_log_rmse_ratio = float(np.log((rmse(pseudo_target, pseudo_v005) + 1e-06) / (rmse(pseudo_target, pseudo_v004) + 1e-06)))
    spatial_weights = np.asarray([SPATIAL_BLEND_WEIGHTS[name] for name in SPATIAL_BLEND_METHODS[1:]], dtype=np.float64)
    spatial_weights /= spatial_weights.sum()
    weighted_prefix_scale = float(spatial_weights @ np.asarray([robust_scale(residuals[name]) for name in SPATIAL_BLEND_METHODS[1:]], dtype=np.float64))
    prefix_log_scale = float(np.log1p(max(weighted_prefix_scale, 0.0)))
    evaluation_log_neighbor_distance = float(np.log1p(max(float(np.mean(k20_distance[evaluation_mask])), 0.0)))
    spatial_matrix = np.column_stack([spatial[name] for name in SPATIAL_BLEND_METHODS[1:]])
    evaluation_log_spatial_disagreement = float(np.log1p(max(float(np.mean(np.std(spatial_matrix, axis=1))), 0.0)))
    features = np.asarray([pseudo_alpha, pseudo_log_rmse_ratio, prefix_log_scale, evaluation_log_neighbor_distance, evaluation_log_spatial_disagreement], dtype=np.float64)
    alpha = gate_alpha(features)
    v006 = v004 + alpha * (v005 - v004)
    candidates['v005_spatial_blend'] = v005
    candidates['v006_reliability_gate'] = v006
    fallback = candidates['v004_robust_blend']
    for name, values in candidates.items():
        invalid = ~np.isfinite(values)
        if invalid.any():
            values = values.copy()
            values[invalid] = fallback[invalid]
            candidates[name] = values
    diagnostics = {**dict(zip(GATE_FEATURE_NAMES, features.tolist())), 'gate_alpha': alpha, 'pseudo_v004_rmse': rmse(pseudo_target, pseudo_v004), 'pseudo_v005_rmse': rmse(pseudo_target, pseudo_v005)}
    return (evaluation_indices, candidates, diagnostics)

def create_submission(data_dir: Path, imputer: ReliabilityDenseSurfaceKNN, output_path: Path) -> dict[str, object]:
    sample = pd.read_csv(data_dir / 'sample_submission.csv')
    sample_ids = set(sample['id'].astype(str))
    prediction_by_id: dict[str, float] = {}
    gate_rows = []
    for horizontal_path in well_paths(data_dir, 'test'):
        well = horizontal_path.name.split('__', 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, candidates, diagnostics = predict_candidates(horizontal, typewell, well, imputer)
        gate_rows.append({'well': well, **diagnostics})
        for row_index, prediction in zip(evaluation_indices, candidates['v006_reliability_gate']):
            row_id = f'{well}_{row_index}'
            if row_id in sample_ids:
                prediction_by_id[row_id] = float(prediction)
    missing = [row_id for row_id in sample['id'].astype(str) if row_id not in prediction_by_id]
    if missing:
        raise RuntimeError(f'Missing predictions for {len(missing)} submission rows.')
    submission = sample[['id']].copy()
    submission['tvt'] = submission['id'].astype(str).map(prediction_by_id).astype(float)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    result = {'method': 'v006_reliability_gate', 'output': str(output_path), 'rows': int(len(submission)), 'missing_ids': len(missing), 'prediction_min': float(submission['tvt'].min()), 'prediction_max': float(submission['tvt'].max()), 'prediction_mean': float(submission['tvt'].mean()), 'gate_wells': gate_rows}
    print(json.dumps(result, indent=2))
    return result


def find_input_dir() -> Path:
    override = os.environ.get('ROGII_DATA_DIR')
    candidates = [
        Path(override) if override else None,
        Path('/kaggle/input/rogii-wellbore-geology-prediction'),
        Path('/kaggle/input/competitions/rogii-wellbore-geology-prediction'),
        Path('data/raw/rogii-wellbore-geology-prediction'),
    ]
    for candidate in candidates:
        if candidate is not None and (candidate / 'sample_submission.csv').exists():
            return candidate
    root = Path('/kaggle/input')
    matches = sorted(root.rglob('sample_submission.csv')) if root.exists() else []
    if matches:
        return matches[0].parent
    raise FileNotFoundError('ROGII competition data was not found.')


def kernel_main() -> None:
    data_dir = find_input_dir()
    imputer = ReliabilityDenseSurfaceKNN(well_paths(data_dir, 'train'))
    default_output = Path('/kaggle/working/submission.csv')
    output_path = Path(os.environ.get('ROGII_OUTPUT', str(default_output)))
    if output_path == default_output and not default_output.parent.exists():
        output_path = Path('outputs/submissions/rogii_v006_gate_kernel.csv')
    result = create_submission(data_dir, imputer, output_path)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    kernel_main()
