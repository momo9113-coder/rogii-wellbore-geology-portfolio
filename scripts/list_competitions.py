from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List Kaggle competitions after Kaggle CLI is configured.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", default="reports/kaggle_competitions.csv")
    return parser.parse_args()


def run_kaggle_list() -> str:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "kaggle",
            "competitions",
            "list",
            "--csv",
            "--sort-by",
            "latestDeadline",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            "Kaggle CLI is not ready. Install it with `python -m pip install kaggle` "
            "and place kaggle.json under C:\\Users\\w\\.kaggle\\. "
            f"Original message: {message}"
        )
    return completed.stdout


def normalize_rows(raw_csv: str, limit: int) -> list[dict[str, str]]:
    reader = csv.DictReader(raw_csv.splitlines())
    rows = []
    for row in reader:
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def main() -> int:
    args = parse_args()
    raw = run_kaggle_list()
    rows = normalize_rows(raw, args.limit)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    snapshot = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(rows),
        "output": str(output_path),
        "competitions": rows,
    }
    Path("reports/kaggle_competitions.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
