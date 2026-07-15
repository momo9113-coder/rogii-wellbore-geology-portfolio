from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALIGNMENT = ROOT / "src" / "kaggle_portfolio" / "rogii_alignment.py"
RESIDUAL = ROOT / "src" / "kaggle_portfolio" / "rogii_residual.py"
OUTPUT = ROOT / "kaggle_kernel_residual" / "kernel.py"


def is_assignment_to(node: ast.AST, name: str) -> bool:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return False
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return any(isinstance(target, ast.Name) and target.id == name for target in targets)


def extract_nodes(path: Path, skip_functions: set[str]) -> list[ast.AST]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr)):
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in skip_functions:
            continue
        if isinstance(node, ast.If):
            continue
        if is_assignment_to(node, "ROOT"):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "kaggle_portfolio.rogii_alignment":
            continue
        nodes.append(node)
    return nodes


def main() -> None:
    nodes = extract_nodes(ALIGNMENT, {"parse_args", "main"})
    nodes.extend(extract_nodes(RESIDUAL, {"parse_args", "main"}))
    body = [
        ast.parse(
            """\
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

\n"""
        ).body[0],
        *ast.parse(
            """\
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
\n"""
        ).body,
        *nodes,
    ]
    module = ast.Module(body=body, type_ignores=[])
    source = ast.unparse(module)
    source += """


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
    result = create_submission(
        data_dir,
        models,
        x_test,
        test_row_wells,
        Path('/kaggle/working/submission.csv'),
        iterations,
        blend_alpha,
    )
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    kernel_main()
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(source, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(source.splitlines())} lines)")


if __name__ == "__main__":
    main()
