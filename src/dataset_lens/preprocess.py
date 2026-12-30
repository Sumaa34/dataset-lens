from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    dropped_target_rows: int


def prepare_and_split(
    df: pd.DataFrame,
    target: str,
    task: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SplitData:
    """Validate target and task, drop missing targets, and split into train/test."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset.")

    clean_df = df.dropna(subset=[target]).copy()
    dropped_rows = len(df) - len(clean_df)

    if len(clean_df) < 5:
        raise ValueError(
            f"Not enough valid rows to train/test after dropping missing targets "
            f"(found {len(clean_df)}, need at least 5)."
        )

    y = clean_df[target]
    X = clean_df.drop(columns=[target])

    if X.empty:
        raise ValueError("Dataset must contain at least one feature column.")

    if task == "regression":
        if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
            raise ValueError(
                f"Regression requires a numeric target column, got dtype '{y.dtype}'."
            )
    elif task == "classification":
        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least 2 distinct target classes."
            )
    else:
        raise ValueError(f"Unsupported task '{task}'.")

    stratify = None
    if task == "classification":
        class_counts = y.value_counts()
        n_test_samples = max(1, int(round(len(clean_df) * test_size)))
        if (class_counts >= 2).all() and n_test_samples >= y.nunique():
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return SplitData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        dropped_target_rows=dropped_rows,
    )


def detect_feature_types(X_train: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Detect usable numeric and categorical feature columns from training data."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in X_train.columns:
        series = X_train[col]
        if series.isna().all():
            continue  # Ignore columns with zero observed values in training data

        if pd.api.types.is_bool_dtype(series):
            categorical_cols.append(col)
        elif pd.api.types.is_numeric_dtype(series):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable feature columns found (all features are empty).")

    return numeric_cols, categorical_cols


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features."""
    numeric_cols, categorical_cols = detect_feature_types(X_train)

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")