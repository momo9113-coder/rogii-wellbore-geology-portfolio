from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import (  # noqa: E402
    COMPETITION,
    typewell_path,
    well_paths,
)
from kaggle_portfolio.rogii_spatial_blend import (  # noqa: E402
    FORMATIONS,
    prefix_offsets,
)
from kaggle_portfolio.rogii_spatial_gate import (  # noqa: E402
    ReliabilityDenseSurfaceKNN,
    predict_candidates as predict_v006_candidates,
)


PROTOCOL_PATH = ROOT / "reports" / "rogii_v007_protocol.json"
BALANCED_K_VALUES = (8, 16, 32)
BALANCED_FETCH_SAMPLES = 640
BALANCED_CONFIGS = (
    (8, "EGFDL", "late"),
    (16, "EGFDL", "late"),
    (32, "ASTNL", "full"),
    (32, "EGFDL", "late"),
)
BALANCED_METHODS = [
    "v006_reliability_gate",
    "balanced8_EGFDL_late",
    "balanced16_EGFDL_late",
    "balanced32_ASTNL_full",
    "balanced32_EGFDL_late",
]
REGULARIZATION_PENALTIES = (0.1, 0.3, 1.0, 3.0, 10.0)
MINIMUM_CONFIRMATION_IMPROVEMENT = 0.35
MINIMUM_FULL_OOF_IMPROVEMENT = 0.35


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROGII v007 well-balanced spatial candidate experiment."
    )
    parser.add_argument(
        "--mode",
        choices=("cache", "select", "audit"),
        required=True,
    )
    parser.add_argument(
        "--partition",
        choices=("development", "confirmation", "all"),
        default="development",
    )
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
    )
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--development-cache",
        default="data/interim/rogii_v007_development_grams.npz",
    )
    parser.add_argument(
        "--confirmation-cache",
        default="data/interim/rogii_v007_confirmation_grams.npz",
    )
    parser.add_argument(
        "--frozen",
        default="reports/rogii_v007_frozen.json",
    )
    parser.add_argument(
        "--audit-report",
        default="reports/rogii_v007_audit.json",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    if path.suffix.lower() == ".json":
        # Keep frozen protocol hashes stable across Git LF/CRLF checkouts.
        content = path.read_bytes().replace(b"\r\n", b"\n")
        return hashlib.sha256(content).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_value(prefix: str, well: str) -> int:
    digest = hashlib.sha256(f"{prefix}{well}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def is_confirmation(well: str) -> bool:
    return hash_value("v007-confirm:", well) % 5 == 0


def fold_id(well: str) -> int:
    return hash_value("v007-fold:", well) % 5


@njit(cache=True)
def balanced_surface_predictions(
    distances: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
    well_codes: np.ndarray,
    exclude_code: int,
    k_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    row_count = distances.shape[0]
    formation_count = values.shape[1]
    max_k = int(k_values[-1])
    predictions = np.empty(
        (len(k_values), row_count, formation_count),
        dtype=np.float64,
    )
    predictions[:] = np.nan
    unique_counts = np.zeros(row_count, dtype=np.int32)
    selected_indices = np.empty((row_count, max_k), dtype=np.int64)
    selected_distances = np.empty((row_count, max_k), dtype=np.float64)
    selected_codes = np.empty((row_count, max_k), dtype=np.int32)

    for row in range(row_count):
        selected_count = 0
        for neighbor in range(indices.shape[1]):
            sample_index = indices[row, neighbor]
            source_code = well_codes[sample_index]
            if source_code == exclude_code:
                continue
            already_selected = False
            for previous in range(selected_count):
                if selected_codes[row, previous] == source_code:
                    already_selected = True
                    break
            if already_selected:
                continue
            selected_indices[row, selected_count] = sample_index
            selected_distances[row, selected_count] = distances[row, neighbor]
            selected_codes[row, selected_count] = source_code
            selected_count += 1
            if selected_count == max_k:
                break
        unique_counts[row] = selected_count

        for k_position in range(len(k_values)):
            used = min(int(k_values[k_position]), selected_count)
            if used == 0:
                continue
            weight_sum = 0.0
            for formation in range(formation_count):
                predictions[k_position, row, formation] = 0.0
            for selected in range(used):
                weight = 1.0 / (selected_distances[row, selected] + 1e-3)
                weight_sum += weight
                sample_index = selected_indices[row, selected]
                for formation in range(formation_count):
                    predictions[k_position, row, formation] += (
                        weight * values[sample_index, formation]
                    )
            for formation in range(formation_count):
                predictions[k_position, row, formation] /= weight_sum
    return predictions, unique_counts


class WellBalancedSurfaceKNN(ReliabilityDenseSurfaceKNN):
    def __init__(self, train_paths: list[Path]) -> None:
        super().__init__(train_paths)
        unique_wells, codes = np.unique(self.wells, return_inverse=True)
        self.unique_wells = unique_wells
        self.well_codes = codes.astype(np.int32)
        self.code_by_well = {
            well: int(code) for code, well in enumerate(unique_wells.tolist())
        }

    def predict_balanced_all_k(
        self,
        query: np.ndarray,
        exclude_well: str,
    ) -> tuple[dict[int, np.ndarray], np.ndarray]:
        query = np.atleast_2d(np.asarray(query, dtype=np.float64))
        result_parts = {k: [] for k in BALANCED_K_VALUES}
        count_parts = []
        fetch = min(BALANCED_FETCH_SAMPLES, len(self.xy))
        exclude_code = self.code_by_well.get(exclude_well, -1)
        k_values = np.asarray(BALANCED_K_VALUES, dtype=np.int32)
        for start in range(0, len(query), 512):
            chunk = query[start : start + 512]
            distances, indices = self.tree.query(
                chunk / self.scale,
                k=fetch,
                workers=-1,
            )
            if fetch == 1:
                distances = distances[:, None]
                indices = indices[:, None]
            predictions, counts = balanced_surface_predictions(
                np.asarray(distances, dtype=np.float64),
                np.asarray(indices, dtype=np.int64),
                self.values,
                self.well_codes,
                exclude_code,
                k_values,
            )
            for position, k in enumerate(BALANCED_K_VALUES):
                result_parts[k].append(predictions[position])
            count_parts.append(counts)
        result = {k: np.concatenate(parts) for k, parts in result_parts.items()}
        counts = np.concatenate(count_parts)
        if int(counts.min()) < min(BALANCED_K_VALUES):
            raise RuntimeError(
                f"Only {int(counts.min())} unique source wells were available."
            )
        return result, counts


def balanced_candidates(
    horizontal: pd.DataFrame,
    well: str,
    imputer: WellBalancedSurfaceKNN,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    known_mask = horizontal["TVT_input"].notna().to_numpy()
    evaluation_mask = ~known_mask
    surfaces, unique_counts = imputer.predict_balanced_all_k(
        horizontal[["X", "Y"]].to_numpy(dtype=np.float64),
        well,
    )
    known_tvt = horizontal.loc[known_mask, "TVT_input"].to_numpy(dtype=np.float64)
    known_z = horizontal.loc[known_mask, "Z"].to_numpy(dtype=np.float64)
    evaluation_z = horizontal.loc[evaluation_mask, "Z"].to_numpy(dtype=np.float64)
    predictions: dict[str, np.ndarray] = {}
    for k, formation, offset_name in BALANCED_CONFIGS:
        formation_index = FORMATIONS.index(formation)
        residual = (
            known_tvt
            + known_z
            - surfaces[k][known_mask, formation_index]
        )
        offset = prefix_offsets(residual)[offset_name]
        name = f"balanced{k}_{formation}_{offset_name}"
        predictions[name] = (
            -evaluation_z
            + surfaces[k][evaluation_mask, formation_index]
            + offset
        )
    diagnostics = {
        "minimum_unique_sources": float(unique_counts.min()),
        "mean_unique_sources": float(unique_counts.mean()),
        "p10_unique_sources": float(np.quantile(unique_counts, 0.10)),
    }
    return predictions, diagnostics


def selected_path_indices(paths: list[Path], partition: str) -> np.ndarray:
    mask = []
    for path in paths:
        well = path.name.split("__", 1)[0]
        confirmation = is_confirmation(well)
        mask.append(
            partition == "all"
            or (partition == "confirmation" and confirmation)
            or (partition == "development" and not confirmation)
        )
    return np.flatnonzero(np.asarray(mask, dtype=bool))


def cache_partition(
    data_dir: Path,
    partition: str,
    output: Path,
    max_wells: int | None,
) -> dict[str, object]:
    all_paths = well_paths(data_dir, "train")
    indices = selected_path_indices(all_paths, partition)
    if max_wells is not None:
        indices = indices[:max_wells]
    imputer = WellBalancedSurfaceKNN(all_paths)
    partial_path = output.with_suffix(".partial.npz")
    partial_csv_path = output.with_suffix(".partial.csv")
    grams: list[np.ndarray] = []
    row_counts: list[int] = []
    well_names: list[str] = []
    report_rows: list[dict[str, object]] = []
    completed = 0
    if partial_path.exists():
        partial = np.load(partial_path)
        partial_candidates = [str(value) for value in partial["candidates"]]
        partial_partition = str(partial["partition"])
        partial_protocol = str(partial["protocol_sha256"])
        partial_indices = partial["indices"].astype(int)
        if partial_candidates != BALANCED_METHODS:
            raise RuntimeError("Checkpoint candidate methods do not match the protocol.")
        if partial_partition != partition:
            raise RuntimeError("Checkpoint partition does not match the requested partition.")
        if partial_protocol != sha256_file(PROTOCOL_PATH):
            raise RuntimeError("Checkpoint protocol hash does not match the frozen protocol.")
        if not np.array_equal(partial_indices, indices[: len(partial_indices)]):
            raise RuntimeError("Checkpoint well indices are not the expected partition prefix.")
        if not partial_csv_path.exists():
            raise RuntimeError("Checkpoint per-well CSV is missing.")
        grams = list(partial["grams"].astype(np.float64))
        row_counts = partial["rows"].astype(int).tolist()
        well_names = partial["wells"].astype(str).tolist()
        report_rows = pd.read_csv(partial_csv_path).to_dict("records")
        completed = len(partial_indices)
        if not (
            len(grams)
            == len(row_counts)
            == len(well_names)
            == len(report_rows)
            == completed
        ):
            raise RuntimeError("Checkpoint arrays have inconsistent lengths.")
        print(f"Resuming {partition} cache from {completed}/{len(indices)} wells", flush=True)
    started = time.time()
    for position, index in enumerate(indices[completed:], start=completed + 1):
        horizontal_path = all_paths[index]
        well = horizontal_path.name.split("__", 1)[0]
        horizontal = pd.read_csv(horizontal_path)
        typewell = pd.read_csv(typewell_path(horizontal_path))
        evaluation_indices, v006_candidates, v006_diagnostics = (
            predict_v006_candidates(horizontal, typewell, well, imputer)
        )
        new_candidates, balanced_diagnostics = balanced_candidates(
            horizontal,
            well,
            imputer,
        )
        predictions = {
            "v006_reliability_gate": v006_candidates["v006_reliability_gate"],
            **new_candidates,
        }
        target = pd.to_numeric(
            horizontal.loc[evaluation_indices, "TVT"],
            errors="coerce",
        ).to_numpy(dtype=np.float64)
        valid = np.isfinite(target)
        target = target[valid]
        errors = np.column_stack(
            [target - predictions[name][valid] for name in BALANCED_METHODS]
        )
        grams.append(errors.T @ errors)
        row_counts.append(len(target))
        well_names.append(well)
        row: dict[str, object] = {
            "well_index": int(index),
            "well": well,
            "rows": int(len(target)),
            "fold": fold_id(well),
            "v006_gate_alpha": v006_diagnostics["gate_alpha"],
            **balanced_diagnostics,
        }
        for method_position, name in enumerate(BALANCED_METHODS):
            row[name] = float(np.sqrt(grams[-1][method_position, method_position] / len(target)))
        report_rows.append(row)
        if position == 1 or position % 10 == 0 or position == len(indices):
            print(
                f"Cached {position}/{len(indices)} {partition} wells in "
                f"{time.time() - started:.1f}s",
                flush=True,
            )
        if position % 10 == 0 or position == len(indices):
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                partial_path,
                grams=np.stack(grams),
                rows=np.asarray(row_counts, dtype=np.float64),
                indices=indices[:position].astype(int),
                wells=np.asarray(well_names),
                candidates=np.asarray(BALANCED_METHODS),
                partition=np.asarray(partition),
                protocol_sha256=np.asarray(sha256_file(PROTOCOL_PATH)),
            )
            pd.DataFrame(report_rows).to_csv(partial_csv_path, index=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        grams=np.stack(grams),
        rows=np.asarray(row_counts, dtype=np.float64),
        indices=indices.astype(int),
        wells=np.asarray(well_names),
        candidates=np.asarray(BALANCED_METHODS),
        partition=np.asarray(partition),
        protocol_sha256=np.asarray(sha256_file(PROTOCOL_PATH)),
    )
    per_well_path = output.with_suffix(".csv")
    pd.DataFrame(report_rows).to_csv(per_well_path, index=False)
    metadata = {
        "partition": partition,
        "wells": int(len(indices)),
        "rows": int(np.sum(row_counts)),
        "candidates": BALANCED_METHODS,
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "elapsed_seconds": time.time() - started,
        "cache": str(output),
        "cache_sha256": sha256_file(output),
        "per_well_report": str(per_well_path),
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))
    return metadata


def baseline_weights() -> np.ndarray:
    weights = np.zeros(len(BALANCED_METHODS), dtype=np.float64)
    weights[0] = 1.0
    return weights


def solve_weights(gram: np.ndarray, penalty: float) -> np.ndarray:
    baseline = baseline_weights()
    scale = max(float(np.trace(gram)) / len(BALANCED_METHODS), 1.0)
    result = minimize(
        lambda weights: float(weights @ gram @ weights) / scale
        + penalty * float(np.sum((weights - baseline) ** 2)),
        baseline,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(BALANCED_METHODS),
        constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.maximum(result.x, 0.0)
    return weights / weights.sum()


def gram_rmse(gram: np.ndarray, rows: float, weights: np.ndarray) -> float:
    return float(np.sqrt(weights @ gram @ weights / rows))


def load_cache(
    path: Path,
    expected_partition: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = np.load(path)
    candidates = [str(value) for value in cache["candidates"]]
    if candidates != BALANCED_METHODS:
        raise RuntimeError(f"Candidate mismatch in {path}: {candidates}")
    partition = str(cache["partition"])
    if partition != expected_partition:
        raise RuntimeError(f"Expected {expected_partition}, found {partition} in {path}.")
    if str(cache["protocol_sha256"]) != sha256_file(PROTOCOL_PATH):
        raise RuntimeError("Protocol hash changed after cache generation.")
    wells = cache["wells"].astype(str)
    confirmation_flags = np.asarray([is_confirmation(well) for well in wells])
    if expected_partition == "development" and confirmation_flags.any():
        raise RuntimeError("Confirmation wells were found in the development cache.")
    if expected_partition == "confirmation" and not confirmation_flags.all():
        raise RuntimeError("Development wells were found in the confirmation cache.")
    return (
        cache["grams"].astype(np.float64),
        cache["rows"].astype(np.float64),
        cache["indices"].astype(int),
        wells,
    )


def cross_validate(
    grams: np.ndarray,
    rows: np.ndarray,
    wells: np.ndarray,
    penalty: float,
) -> dict[str, object]:
    folds = np.asarray([fold_id(well) for well in wells], dtype=int)
    baseline = baseline_weights()
    oof_sse = 0.0
    baseline_sse = 0.0
    total_rows = 0.0
    fold_results = []
    for fold in range(5):
        train = folds != fold
        valid = folds == fold
        weights = solve_weights(grams[train].sum(axis=0), penalty)
        valid_gram = grams[valid].sum(axis=0)
        valid_rows = float(rows[valid].sum())
        value = gram_rmse(valid_gram, valid_rows, weights)
        baseline_value = gram_rmse(valid_gram, valid_rows, baseline)
        oof_sse += value * value * valid_rows
        baseline_sse += baseline_value * baseline_value * valid_rows
        total_rows += valid_rows
        fold_results.append(
            {
                "fold": fold,
                "v006_rmse": baseline_value,
                "v007_rmse": value,
                "improvement": baseline_value - value,
                "non_worse": value <= baseline_value + 1e-12,
                "weights": dict(zip(BALANCED_METHODS, weights.tolist())),
            }
        )
    baseline_oof = float(np.sqrt(baseline_sse / total_rows))
    value_oof = float(np.sqrt(oof_sse / total_rows))
    return {
        "v006_oof_rmse": baseline_oof,
        "v007_oof_rmse": value_oof,
        "oof_improvement": baseline_oof - value_oof,
        "every_fold_non_worse": all(item["non_worse"] for item in fold_results),
        "folds": fold_results,
    }


def select_development(cache_path: Path, output: Path) -> dict[str, object]:
    grams, rows, indices, wells = load_cache(cache_path, "development")
    if len(wells) != 596:
        raise RuntimeError(f"Expected 596 development wells, found {len(wells)}.")
    candidates = []
    for penalty in REGULARIZATION_PENALTIES:
        candidates.append(
            {
                "penalty": penalty,
                **cross_validate(grams, rows, wells, penalty),
            }
        )
    eligible = [item for item in candidates if item["every_fold_non_worse"]]
    selection_pool = eligible if eligible else candidates
    chosen = min(selection_pool, key=lambda item: item["v007_oof_rmse"])
    frozen_weights = solve_weights(grams.sum(axis=0), float(chosen["penalty"]))
    baseline = baseline_weights()
    full_gram = grams.sum(axis=0)
    total_rows = float(rows.sum())
    report = {
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "development_cache": str(cache_path),
        "development_cache_sha256": sha256_file(cache_path),
        "development_wells": int(len(wells)),
        "confirmation_wells_seen": 0,
        "candidate_methods": BALANCED_METHODS,
        "selection_rule": (
            "Lowest development five-fold OOF RMSE among penalties non-worse "
            "than v006 on every fold."
        ),
        "chosen_cv": chosen,
        "frozen_weights": dict(zip(BALANCED_METHODS, frozen_weights.tolist())),
        "development_fit_v006_rmse": gram_rmse(full_gram, total_rows, baseline),
        "development_fit_v007_rmse": gram_rmse(full_gram, total_rows, frozen_weights),
        "all_penalties": candidates,
        "development_pass": bool(chosen["every_fold_non_worse"]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def audit_confirmation(
    development_path: Path,
    confirmation_path: Path,
    frozen_path: Path,
    output: Path,
) -> dict[str, object]:
    frozen_bytes = frozen_path.read_bytes()
    frozen = json.loads(frozen_bytes)
    if frozen["confirmation_wells_seen"] != 0:
        raise RuntimeError("Frozen development report has already seen confirmation wells.")
    if frozen["protocol_sha256"] != sha256_file(PROTOCOL_PATH):
        raise RuntimeError("Protocol changed after development selection.")

    development = load_cache(development_path, "development")
    confirmation = load_cache(confirmation_path, "confirmation")
    development_grams, development_rows, development_indices, development_wells = development
    confirmation_grams, confirmation_rows, confirmation_indices, confirmation_wells = confirmation
    if len(confirmation_wells) != 177:
        raise RuntimeError(f"Expected 177 confirmation wells, found {len(confirmation_wells)}.")

    frozen_weights = np.asarray(
        [frozen["frozen_weights"][name] for name in BALANCED_METHODS],
        dtype=np.float64,
    )
    baseline = baseline_weights()
    confirmation_gram = confirmation_grams.sum(axis=0)
    confirmation_count = float(confirmation_rows.sum())
    confirmation_v006 = gram_rmse(confirmation_gram, confirmation_count, baseline)
    confirmation_v007 = gram_rmse(
        confirmation_gram,
        confirmation_count,
        frozen_weights,
    )
    confirmation_improvement = confirmation_v006 - confirmation_v007

    grams = np.concatenate([development_grams, confirmation_grams])
    rows = np.concatenate([development_rows, confirmation_rows])
    indices = np.concatenate([development_indices, confirmation_indices])
    wells = np.concatenate([development_wells, confirmation_wells])
    order = np.argsort(indices)
    grams = grams[order]
    rows = rows[order]
    wells = wells[order]
    if len(wells) != 773:
        raise RuntimeError(f"Expected 773 full wells, found {len(wells)}.")
    full_cv = cross_validate(
        grams,
        rows,
        wells,
        float(frozen["chosen_cv"]["penalty"]),
    )
    promotion_checks = {
        "confirmation_improvement_at_least_0_35": (
            confirmation_improvement >= MINIMUM_CONFIRMATION_IMPROVEMENT
        ),
        "full_oof_improvement_at_least_0_35": (
            full_cv["oof_improvement"] >= MINIMUM_FULL_OOF_IMPROVEMENT
        ),
        "every_full_oof_fold_non_worse_than_v006": full_cv[
            "every_fold_non_worse"
        ],
    }
    promoted = all(promotion_checks.values())
    full_weights = None
    full_fit = None
    if promoted:
        fitted = solve_weights(
            grams.sum(axis=0),
            float(frozen["chosen_cv"]["penalty"]),
        )
        full_weights = dict(zip(BALANCED_METHODS, fitted.tolist()))
        full_fit = {
            "v006_rmse": gram_rmse(
                grams.sum(axis=0),
                float(rows.sum()),
                baseline,
            ),
            "v007_rmse": gram_rmse(
                grams.sum(axis=0),
                float(rows.sum()),
                fitted,
            ),
        }

    report = {
        "hash_policy": {
            "json": "SHA-256 after CRLF-to-LF normalization",
            "binary_cache": "SHA-256 over raw bytes",
        },
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "frozen_development_sha256": sha256_file(frozen_path),
        "development_cache_sha256": sha256_file(development_path),
        "confirmation_cache_sha256": sha256_file(confirmation_path),
        "hyperparameters_changed_after_confirmation": False,
        "confirmation": {
            "wells": int(len(confirmation_wells)),
            "v006_rmse": confirmation_v006,
            "v007_rmse": confirmation_v007,
            "improvement": confirmation_improvement,
            "frozen_weights": frozen["frozen_weights"],
        },
        "locked_full_five_fold_oof": full_cv,
        "promotion_checks": promotion_checks,
        "promoted": promoted,
        "post_audit_full_weights": full_weights,
        "post_audit_full_fit": full_fit,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    args = parse_args()
    if args.mode == "cache":
        if args.output is not None:
            output = Path(args.output)
        elif args.partition == "development":
            output = Path(args.development_cache)
        elif args.partition == "confirmation":
            output = Path(args.confirmation_cache)
        else:
            output = Path("data/interim/rogii_v007_all_grams.npz")
        cache_partition(
            Path(args.data_dir),
            args.partition,
            output,
            args.max_wells,
        )
    elif args.mode == "select":
        select_development(Path(args.development_cache), Path(args.frozen))
    else:
        audit_confirmation(
            Path(args.development_cache),
            Path(args.confirmation_cache),
            Path(args.frozen),
            Path(args.audit_report),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
