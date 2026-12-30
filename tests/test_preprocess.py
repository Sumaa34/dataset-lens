import numpy as np
import pandas as pd
import pytest

from dataset_lens.preprocess import build_preprocessor, prepare_and_split


def test_prepare_and_split_drops_missing_targets():
    df = pd.DataFrame(
        {
            "area": [100, 120, 140, 160, 180, 200],
            "city": ["A", "B", "A", "B", "A", "B"],
            "price": [100.0, None, 140.0, 160.0, 180.0, 200.0],
        }
    )

    split = prepare_and_split(df, target="price", task="regression", test_size=0.2)
    assert split.dropped_target_rows == 1
    assert len(split.X_train) == 4
    assert len(split.X_test) == 1
    assert "price" not in split.X_train.columns


def test_prepare_and_split_rejects_bad_targets():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "label": ["yes", "yes", "yes", "yes", "yes"],
        }
    )

    with pytest.raises(ValueError, match="not found"):
        prepare_and_split(df, target="missing_col", task="regression")

    with pytest.raises(ValueError, match="numeric target"):
        prepare_and_split(df, target="label", task="regression")

    with pytest.raises(ValueError, match="at least 2 distinct"):
        prepare_and_split(df, target="label", task="classification")


def test_preprocessor_handles_missing_and_unseen_categories():
    X_train = pd.DataFrame(
        {
            "age": [20.0, 30.0, None, 40.0],
            "city": ["Bole", "Sarbet", None, "Bole"],
            "member": [True, False, True, False],
            "all_empty": [None, None, None, None],
        }
    )
    X_test = pd.DataFrame(
        {
            "age": [None, 50.0],
            "city": ["UnseenCity", "Sarbet"],
            "member": [False, True],
            "all_empty": [1.0, 2.0],
        }
    )

    preprocessor = build_preprocessor(X_train)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # Zero NaNs allowed after preprocessing
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
    # Both train and test must have identical column count
    assert X_train_t.shape[1] == X_test_t.shape[1]