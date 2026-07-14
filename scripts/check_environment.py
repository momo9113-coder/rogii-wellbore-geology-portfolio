from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


TOOLS = ["python", "py", "pip", "git", "gh", "kaggle", "conda", "uv", "nvidia-smi", "code"]
PACKAGES = [
    "numpy",
    "pandas",
    "sklearn",
    "scipy",
    "matplotlib",
    "seaborn",
    "jupyterlab",
    "torch",
    "lightning",
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
    "polars",
    "duckdb",
    "pyarrow",
    "kaggle",
    "shap",
    "plotly",
]

DISTRIBUTIONS = {
    "sklearn": "scikit-learn",
}


def run_command(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except Exception:
        return None

    output = (completed.stdout or completed.stderr).strip()
    return output or None


def package_version(package: str) -> str | None:
    if importlib.util.find_spec(package) is None:
        return None

    distribution = DISTRIBUTIONS.get(package, package)
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "installed"


def main() -> int:
    user_home = Path.home()
    kaggle_config_dir = user_home / ".kaggle"
    kaggle_auth_files = [
        kaggle_config_dir / "kaggle.json",
        kaggle_config_dir / "access_token",
    ]

    report = {
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "tools": {tool: shutil.which(tool) for tool in TOOLS},
        "packages": {package: package_version(package) for package in PACKAGES},
        "kaggle_auth_configured": any(path.exists() for path in kaggle_auth_files),
    }

    gpu_info = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]
    )
    if gpu_info:
        report["gpu"] = gpu_info

    print(json.dumps(report, indent=2, ensure_ascii=False))

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "environment_snapshot.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
