from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic tabular Kaggle baseline.")
    parser.add_argument("--data-dir", required=True, help="Directory containing train.csv, test.csv, and sample_submission.csv.")
    parser.add_argument("--output", default="outputs/submissions/baseline.csv", help="Output submission CSV path.")
    parser.add_argument("--target", default=None, help="Target column. Inferred from sample_submission when omitted.")
    parser.add_argument("--id-column", default=None, help="ID column. Inferred from sample_submission when omitted.")
    parser.add_argument("--problem", choices=["auto", "classification", "regression"], default="auto")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_csv(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Expected {path}")
    return pd.read_csv(path)


def infer_id_column(sample_submission: pd.DataFrame, test: pd.DataFrame, provided: str | None) -> str:
    if provided:
        return provided
    for column in sample_submission.columns:
        if column in test.columns:
            return column
    return sample_submission.columns[0]


def infer_target(
    train: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_column: str,
    provided: str | None,
) -> str:
    if provided:
        return provided

    candidates = [
        column
        for column in sample_submission.columns
        if column != id_column and column in train.columns
    ]
    if len(candidates) == 1:
        return candidates[0]

    non_id_columns = [column for column in sample_submission.columns if column != id_column]
    if len(non_id_columns) == 1 and non_id_columns[0] in train.columns:
        return non_id_columns[0]

    common_names = ["target", "label", "y", "class", "score"]
    for name in common_names:
        if name in train.columns:
            return name

    raise ValueError("Could not infer target column. Pass --target explicitly.")


def infer_problem(y: pd.Series, requested: str) -> str:
    if requested != "auto":
        return requested
    if y.dtype == "object" or y.dtype.name == "category" or y.nunique(dropna=True) <= 20:
        return "classification"
    return "regression"


def build_pipeline(x: pd.DataFrame, problem: str, seed: int) -> Pipeline:
    numeric_columns = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in x.columns if column not in numeric_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if problem == "classification":
        model = HistGradientBoostingClassifier(random_state=seed)
    else:
        model = HistGradientBoostingRegressor(random_state=seed)

    return Pipeline(steps=[("preprocess", preprocess), ("model", model)])


def aligned_features(train: pd.DataFrame, test: pd.DataFrame, target: str, id_column: str) -> list[str]:
    excluded = {target, id_column}
    features = [column for column in train.columns if column not in excluded and column in test.columns]
    if not features:
        raise ValueError("No shared feature columns found between train and test.")
    return features


def cross_validate(
    x: pd.DataFrame,
    y: pd.Series,
    problem: str,
    cv: int,
    seed: int,
) -> dict[str, float]:
    if cv < 2:
        return {}

    if problem == "classification":
        splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
        scores = []
        for train_idx, valid_idx in splitter.split(x, y):
            pipeline = build_pipeline(x, problem, seed)
            pipeline.fit(x.iloc[train_idx], y.iloc[train_idx])
            predictions = pipeline.predict(x.iloc[valid_idx])
            scores.append(accuracy_score(y.iloc[valid_idx], predictions))
        return {"cv_accuracy_mean": float(np.mean(scores)), "cv_accuracy_std": float(np.std(scores))}

    splitter = KFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = []
    for train_idx, valid_idx in splitter.split(x):
        pipeline = build_pipeline(x, problem, seed)
        pipeline.fit(x.iloc[train_idx], y.iloc[train_idx])
        predictions = pipeline.predict(x.iloc[valid_idx])
        rmse = mean_squared_error(y.iloc[valid_idx], predictions, squared=False)
        scores.append(rmse)
    return {"cv_rmse_mean": float(np.mean(scores)), "cv_rmse_std": float(np.std(scores))}


def create_submission(
    sample_submission: pd.DataFrame,
    id_column: str,
    target: str,
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    problem: str,
) -> pd.DataFrame:
    submission = sample_submission.copy()
    target_columns = [column for column in submission.columns if column != id_column]

    if problem == "classification" and len(target_columns) > 1 and hasattr(pipeline[-1], "classes_"):
        probabilities = pipeline.predict_proba(x_test)
        classes = [str(value) for value in pipeline[-1].classes_]
        for column in target_columns:
            if column in classes:
                submission[column] = probabilities[:, classes.index(column)]
        return submission

    predictions = pipeline.predict(x_test)
    fill_column = target if target in submission.columns else target_columns[0]
    submission[fill_column] = predictions
    return submission


def main() -> int:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    train = read_csv(data_dir, "train.csv")
    test = read_csv(data_dir, "test.csv")
    sample_submission = read_csv(data_dir, "sample_submission.csv")

    id_column = infer_id_column(sample_submission, test, args.id_column)
    target = infer_target(train, sample_submission, id_column, args.target)
    features = aligned_features(train, test, target, id_column)

    x = train[features]
    y = train[target]
    x_test = test[features]
    problem = infer_problem(y, args.problem)

    metrics = cross_validate(x, y, problem, args.cv, args.seed)
    pipeline = build_pipeline(x, problem, args.seed)
    pipeline.fit(x, y)

    submission = create_submission(sample_submission, id_column, target, pipeline, x_test, problem)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    report = {
        "data_dir": str(data_dir),
        "train_shape": train.shape,
        "test_shape": test.shape,
        "id_column": id_column,
        "target": target,
        "problem": problem,
        "features": len(features),
        "output": str(output_path),
        **metrics,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "baseline_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

