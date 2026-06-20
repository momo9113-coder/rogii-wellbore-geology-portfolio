from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect downloaded ROGII wellbore data.")
    parser.add_argument("--data-dir", required=True)
    return parser.parse_args()


def summarize_csv(path: Path) -> dict[str, object]:
    frame = pd.read_csv(path)
    return {
        "path": str(path),
        "rows": int(frame.shape[0]),
        "columns": list(frame.columns),
        "missing": {column: int(frame[column].isna().sum()) for column in frame.columns},
    }


def well_ids(folder: Path) -> list[str]:
    ids = set()
    for path in folder.glob("*__horizontal_well.csv"):
        ids.add(path.name.split("__", 1)[0])
    return sorted(ids)


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    sample_path = data_dir / "sample_submission.csv"

    report: dict[str, object] = {
        "data_dir": str(data_dir),
        "exists": data_dir.exists(),
        "train_wells": well_ids(train_dir) if train_dir.exists() else [],
        "test_wells": well_ids(test_dir) if test_dir.exists() else [],
        "sample_submission_exists": sample_path.exists(),
    }

    examples = []
    for folder in [train_dir, test_dir]:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*__horizontal_well.csv"))[:3]:
            examples.append(summarize_csv(path))
        for path in sorted(folder.glob("*__typewell.csv"))[:3]:
            examples.append(summarize_csv(path))
    if sample_path.exists():
        examples.append(summarize_csv(sample_path))

    report["examples"] = examples

    output = Path("reports/rogii_data_inspection.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

