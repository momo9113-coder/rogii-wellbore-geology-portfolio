from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALIGNMENT = ROOT / "src" / "kaggle_portfolio" / "rogii_alignment.py"
MULTISEED = ROOT / "src" / "kaggle_portfolio" / "rogii_multiseed.py"
SPATIAL = ROOT / "src" / "kaggle_portfolio" / "rogii_spatial_blend.py"
GATE = ROOT / "src" / "kaggle_portfolio" / "rogii_spatial_gate.py"
OUTPUT = ROOT / "kaggle_kernel_spatial_gate" / "kernel.py"


def is_assignment_to(node: ast.AST, name: str) -> bool:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return False
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return any(isinstance(target, ast.Name) and target.id == name for target in targets)


def extract_nodes(path: Path, skip_functions: set[str]) -> list[ast.AST]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes: list[ast.AST] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Expr, ast.If)):
            continue
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in skip_functions
        ):
            continue
        if is_assignment_to(node, "ROOT"):
            continue
        nodes.append(node)
    return nodes


def main() -> None:
    alignment_nodes = extract_nodes(
        ALIGNMENT,
        {"parse_args", "validate", "create_submission", "main"},
    )
    multiseed_nodes = extract_nodes(
        MULTISEED,
        {
            "parse_args",
            "baseline_weight_vector",
            "solve_regularized_weights",
            "gram_rmse",
            "nested_weight_audit",
            "validate",
            "create_submission",
            "main",
        },
    )
    spatial_nodes = extract_nodes(
        SPATIAL,
        {
            "parse_args",
            "predict_candidates",
            "baseline_weight_vector",
            "solve_regularized_weights",
            "gram_rmse",
            "weight_audit",
            "validate",
            "create_submission",
            "main",
        },
    )
    gate_nodes = extract_nodes(
        GATE,
        {"parse_args", "validate", "main"},
    )
    header = ast.parse(
        """\
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree
"""
    ).body
    alias = ast.parse("predict_v004_candidates = predict_candidates\n").body
    module = ast.Module(
        body=[
            *header,
            *alignment_nodes,
            *multiseed_nodes,
            *alias,
            *spatial_nodes,
            *gate_nodes,
        ],
        type_ignores=[],
    )
    source = ast.unparse(module)
    source += """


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
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(source, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(source.splitlines())} lines)")


if __name__ == "__main__":
    main()
