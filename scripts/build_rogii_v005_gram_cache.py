from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from kaggle_portfolio.rogii_alignment import (  # noqa: E402
    COMPETITION,
    typewell_path,
    well_paths,
)
from kaggle_portfolio.rogii_spatial_blend import (  # noqa: E402
    SPATIAL_BLEND_METHODS,
    DenseSurfaceKNN,
    predict_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the per-well v005 error Gram cache used by v006 audits."
    )
    parser.add_argument(
        "--data-dir",
        default=f"data/raw/{COMPETITION}",
        help="Extracted ROGII competition data directory.",
    )
    parser.add_argument(
        "--output",
        default="data/interim/rogii_v005_all_grams.npz",
    )
    parser.add_argument("--max-wells", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    paths = well_paths(data_dir, "train")
    if args.max_wells is not None:
        paths = paths[: args.max_wells]
    imputer = DenseSurfaceKNN(well_paths(data_dir, "train"))
    grams = []
    row_counts = []
    well_indices = []
    started = time.time()
    for index, horizontal_path in enumerate(paths):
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
        errors = np.column_stack(
            [target - candidates[name][valid] for name in SPATIAL_BLEND_METHODS]
        )
        grams.append(errors.T @ errors)
        row_counts.append(len(target))
        well_indices.append(index)
        position = index + 1
        if position == 1 or position % 25 == 0 or position == len(paths):
            print(
                f"Cached {position}/{len(paths)} wells in {time.time() - started:.1f}s",
                flush=True,
            )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        grams=np.stack(grams),
        rows=np.asarray(row_counts, dtype=np.float64),
        candidates=np.asarray(SPATIAL_BLEND_METHODS),
        indices=np.asarray(well_indices, dtype=int),
    )
    print(f"Wrote {output} with {len(grams)} wells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
