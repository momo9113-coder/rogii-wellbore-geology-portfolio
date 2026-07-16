from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from experiment_rogii_v006_discovery import (  # noqa: E402
    aggregate_rmse,
    cross_validate,
    engineered_features,
    fit_gate,
    predict_gate,
    quadratic_terms,
    serializable_model,
)


MINIMUM_HOLDOUT_IMPROVEMENT = 0.4
MAXIMUM_FULL_OOF_RMSE = 11.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-shot external holdout audit for the frozen ROGII v006 gate."
    )
    parser.add_argument(
        "--discovery-features",
        default="data/interim/rogii_v006_discovery_features.csv",
    )
    parser.add_argument(
        "--holdout-features",
        default="data/interim/rogii_v006_holdout_features.csv",
    )
    parser.add_argument(
        "--grams",
        default="data/interim/rogii_v005_all_grams.npz",
    )
    parser.add_argument(
        "--frozen-gate",
        default="reports/rogii_spatial_gate_discovery.json",
    )
    parser.add_argument(
        "--output",
        default="reports/rogii_spatial_gate_holdout_audit.json",
    )
    return parser.parse_args()


def load_feature_partition(path: Path, partition: str) -> pd.DataFrame:
    frame = pd.read_csv(path).sort_values("well_index").reset_index(drop=True)
    indices = frame["well_index"].to_numpy(dtype=int)
    if partition == "discovery":
        valid = len(frame) == 194 and np.all(indices % 4 == 0)
    elif partition == "holdout":
        valid = len(frame) == 579 and np.all(indices % 4 != 0)
    else:
        raise ValueError(partition)
    if not valid:
        raise RuntimeError(f"Invalid frozen {partition} feature partition at {path}.")
    return frame


def aligned_grams(
    cache: np.lib.npyio.NpzFile,
    well_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    cache_indices = cache["indices"].astype(int)
    positions = np.searchsorted(cache_indices, well_indices)
    if not np.array_equal(cache_indices[positions], well_indices):
        raise RuntimeError("Feature rows do not align with the v005 Gram cache.")
    return (
        cache["grams"][positions].astype(np.float64),
        cache["rows"][positions].astype(np.float64),
    )


def alpha_summary(alpha: np.ndarray) -> dict[str, object]:
    return {
        "min": float(alpha.min()),
        "mean": float(alpha.mean()),
        "max": float(alpha.max()),
        "clipped_low_count": int(np.sum(alpha <= 1e-12)),
        "clipped_high_count": int(np.sum(alpha >= 1.5 - 1e-12)),
    }


def main() -> int:
    args = parse_args()
    gate_path = Path(args.frozen_gate)
    gate_bytes = gate_path.read_bytes()
    gate_report = json.loads(gate_bytes)
    if gate_report["protocol"]["holdout_wells_seen"] != 0:
        raise RuntimeError("The gate was not frozen under the discovery-only protocol.")
    if not gate_report["chosen_cv"]["every_fold_non_worse"]:
        raise RuntimeError("The frozen discovery gate failed its fold stability requirement.")
    frozen = gate_report["frozen_model"]
    feature_names = tuple(frozen["feature_names"])

    discovery = load_feature_partition(Path(args.discovery_features), "discovery")
    holdout = load_feature_partition(Path(args.holdout_features), "holdout")
    cache = np.load(args.grams)

    holdout_indices = holdout["well_index"].to_numpy(dtype=int)
    holdout_grams, holdout_rows = aligned_grams(cache, holdout_indices)
    holdout_a, holdout_b, holdout_c = quadratic_terms(holdout_grams)
    holdout_values = engineered_features(holdout).loc[:, list(feature_names)].to_numpy(
        dtype=np.float64
    )
    frozen_alpha = predict_gate(holdout_values, frozen)
    holdout_v004 = aggregate_rmse(
        np.zeros(len(holdout)),
        holdout_a,
        holdout_b,
        holdout_c,
        holdout_rows,
    )
    holdout_v005 = aggregate_rmse(
        np.ones(len(holdout)),
        holdout_a,
        holdout_b,
        holdout_c,
        holdout_rows,
    )
    holdout_v006 = aggregate_rmse(
        frozen_alpha,
        holdout_a,
        holdout_b,
        holdout_c,
        holdout_rows,
    )

    full = (
        pd.concat([discovery, holdout], ignore_index=True)
        .sort_values("well_index")
        .reset_index(drop=True)
    )
    full_indices = full["well_index"].to_numpy(dtype=int)
    if not np.array_equal(full_indices, np.arange(773)):
        raise RuntimeError("Discovery and holdout features do not cover all 773 wells.")
    full_grams, full_rows = aligned_grams(cache, full_indices)
    full_a, full_b, full_c = quadratic_terms(full_grams)
    full_values = engineered_features(full).loc[:, list(feature_names)].to_numpy(
        dtype=np.float64
    )
    full_cv = cross_validate(
        full_values,
        full_indices,
        full_a,
        full_b,
        full_c,
        full_rows,
        float(frozen["penalty"]),
    )

    holdout_improvement = holdout_v005 - holdout_v006
    promotion_checks = {
        "holdout_improvement_at_least_0_4": (
            holdout_improvement >= MINIMUM_HOLDOUT_IMPROVEMENT
        ),
        "full_five_fold_oof_at_most_11_2": (
            full_cv["v006_oof_rmse"] <= MAXIMUM_FULL_OOF_RMSE
        ),
        "every_full_oof_fold_non_worse_than_v005": full_cv[
            "every_fold_non_worse"
        ],
    }
    promoted = all(promotion_checks.values())

    full_model = None
    full_fit_rmse = None
    if promoted:
        fitted = fit_gate(
            full_values,
            full_a,
            full_b,
            float(frozen["penalty"]),
        )
        full_model = serializable_model(
            fitted,
            str(frozen["family"]),
            feature_names,
        )
        full_alpha = predict_gate(full_values, fitted)
        full_fit_rmse = aggregate_rmse(
            full_alpha,
            full_a,
            full_b,
            full_c,
            full_rows,
        )

    report = {
        "protocol": {
            "frozen_gate_sha256": hashlib.sha256(gate_bytes).hexdigest(),
            "discovery_wells": int(len(discovery)),
            "external_holdout_wells": int(len(holdout)),
            "holdout_rule": "sorted well index modulo 4 does not equal 0",
            "hyperparameters_changed_after_holdout": False,
        },
        "external_holdout": {
            "v004_rmse": holdout_v004,
            "v005_fixed_rmse": holdout_v005,
            "v006_frozen_rmse": holdout_v006,
            "improvement_vs_v005": holdout_improvement,
            "alpha": alpha_summary(frozen_alpha),
        },
        "locked_full_five_fold_oof": full_cv,
        "promotion_thresholds": {
            "minimum_holdout_improvement": MINIMUM_HOLDOUT_IMPROVEMENT,
            "maximum_full_oof_rmse": MAXIMUM_FULL_OOF_RMSE,
        },
        "promotion_checks": promotion_checks,
        "promoted": promoted,
        "post_audit_full_fit_model": full_model,
        "post_audit_full_fit_rmse": full_fit_rmse,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {output}")
    return 0 if promoted else 2


if __name__ == "__main__":
    raise SystemExit(main())
