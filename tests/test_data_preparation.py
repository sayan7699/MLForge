import numpy as np
import pandas as pd
import pytest

from algorithms.data.data_preparation import DataPreparer


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Age": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        "Salary": [
            20000, 22000, 24000, 26000, 28000,
            30000, 32000, 34000, 36000, 38000
        ],
        "Experience": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        "Department": [
            "IT", "HR", "IT", "HR", "IT",
            "HR", "IT", "HR", "IT", "HR"
        ],
        "Purchased": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })


def test_basic_split(sample_data):
    preparer = DataPreparer(test_size=0.2, random_state=42)

    X_train, X_test, y_train, y_test = preparer.split(
        sample_data,
        target_column="Purchased"
    )

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert len(y_train) == 8
    assert len(y_test) == 2


def test_feature_target_separation(sample_data):
    preparer = DataPreparer(random_state=42)

    X_train, X_test, y_train, y_test = preparer.split(
        sample_data,
        "Purchased"
    )

    assert "Purchased" not in X_train.columns
    assert "Purchased" not in X_test.columns

    assert y_train.name == "Purchased"
    assert y_test.name == "Purchased"


def test_random_state_reproducibility(sample_data):
    first = DataPreparer(random_state=42)
    second = DataPreparer(random_state=42)

    X1, _, y1, _ = first.split(sample_data, "Purchased")
    X2, _, y2, _ = second.split(sample_data, "Purchased")

    pd.testing.assert_frame_equal(X1, X2)
    pd.testing.assert_series_equal(y1, y2)


def test_different_random_states(sample_data):
    first = DataPreparer(random_state=42)
    second = DataPreparer(random_state=10)

    X1, _, _, _ = first.split(sample_data, "Purchased")
    X2, _, _, _ = second.split(sample_data, "Purchased")

    assert not X1.index.equals(X2.index)


def test_integer_test_size(sample_data):
    preparer = DataPreparer(test_size=3, random_state=42)

    _, X_test, _, y_test = preparer.split(
        sample_data,
        "Purchased"
    )

    assert len(X_test) == 3
    assert len(y_test) == 3


def test_full_training_and_testing_count(sample_data):
    preparer = DataPreparer(test_size=0.3, random_state=42)

    X_train, X_test, _, _ = preparer.split(
        sample_data,
        "Purchased"
    )

    assert len(X_train) + len(X_test) == len(sample_data)


def test_drop_columns(sample_data):
    preparer = DataPreparer(random_state=42)

    X_train, X_test, _, _ = preparer.split(
        sample_data,
        "Purchased",
        drop_columns=["Department"]
    )

    assert "Department" not in X_train.columns
    assert "Department" not in X_test.columns


def test_stratified_split():
    data = pd.DataFrame({
        "Feature": range(100),
        "Target": [0] * 80 + [1] * 20
    })

    preparer = DataPreparer(
        test_size=0.2,
        stratify=True,
        random_state=42
    )

    _, _, y_train, y_test = preparer.split(data, "Target")

    train_ratio = y_train.mean()
    test_ratio = y_test.mean()

    assert abs(train_ratio - test_ratio) < 0.02


def test_stratified_class_presence():
    data = pd.DataFrame({
        "Feature": range(20),
        "Target": [0] * 10 + [1] * 10
    })

    preparer = DataPreparer(
        test_size=0.3,
        stratify=True,
        random_state=42
    )

    _, _, y_train, y_test = preparer.split(data, "Target")

    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}


def test_stratified_exact_test_size():
    data = pd.DataFrame({
        "Feature": range(30),
        "Target": [0] * 20 + [1] * 10
    })

    preparer = DataPreparer(
        test_size=7,
        stratify=True,
        random_state=42
    )

    _, X_test, _, _ = preparer.split(data, "Target")

    assert len(X_test) == 7


def test_split_summary(sample_data):
    preparer = DataPreparer(
        test_size=0.2,
        random_state=42
    )

    preparer.split(sample_data, "Purchased")

    summary = preparer.get_split_summary()

    assert summary["total_samples"] == 10
    assert summary["training_samples"] == 8
    assert summary["testing_samples"] == 2
    assert summary["number_of_features"] == 4
    assert summary["target_column"] == "Purchased"


def test_summary_before_split():
    preparer = DataPreparer()

    with pytest.raises(RuntimeError):
        preparer.get_split_summary()


def test_missing_target_column(sample_data):
    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(sample_data, "Missing")


def test_invalid_dataset_type():
    preparer = DataPreparer()

    with pytest.raises(TypeError):
        preparer.split(
            np.array([[1, 2], [3, 4]]),
            "Target"
        )


def test_empty_dataset():
    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(
            pd.DataFrame(),
            "Target"
        )


def test_invalid_test_size():
    with pytest.raises(ValueError):
        DataPreparer(test_size=1.0)

    with pytest.raises(ValueError):
        DataPreparer(test_size=0)


def test_invalid_test_size_integer(sample_data):
    preparer = DataPreparer(test_size=10)

    with pytest.raises(ValueError):
        preparer.split(sample_data, "Purchased")


def test_missing_target_values(sample_data):
    sample_data.loc[0, "Purchased"] = np.nan

    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(sample_data, "Purchased")


def test_stratification_with_missing_target():
    data = pd.DataFrame({
        "Feature": [1, 2, 3, 4],
        "Target": [0, 0, 1, np.nan]
    })

    preparer = DataPreparer(stratify=True)

    with pytest.raises(ValueError):
        preparer.split(data, "Target")


def test_invalid_drop_columns(sample_data):
    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(
            sample_data,
            "Purchased",
            drop_columns=["Unknown"]
        )


def test_cannot_drop_target_column(sample_data):
    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(
            sample_data,
            "Purchased",
            drop_columns=["Purchased"]
        )


def test_no_features_left(sample_data):
    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(
            sample_data,
            "Purchased",
            drop_columns=[
                "Age",
                "Salary",
                "Experience",
                "Department"
            ]
        )


def test_stratified_single_sample_class():
    data = pd.DataFrame({
        "Feature": range(5),
        "Target": [0, 0, 0, 1, 2]
    })

    preparer = DataPreparer(stratify=True)

    with pytest.raises(ValueError):
        preparer.split(data, "Target")


def test_duplicate_columns():
    data = pd.DataFrame(
        [[1, 2, 0], [3, 4, 1]],
        columns=["Feature", "Feature", "Target"]
    )

    preparer = DataPreparer()

    with pytest.raises(ValueError):
        preparer.split(data, "Target")


def test_no_shuffle_preserves_order(sample_data):
    preparer = DataPreparer(
        test_size=0.2,
        shuffle=False
    )

    X_train, X_test, _, _ = preparer.split(
        sample_data,
        "Purchased"
    )

    assert list(X_test.index) == [0, 1]
    assert list(X_train.index) == list(range(2, 10))