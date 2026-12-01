import pandas as pd
import numpy as np
import pytest

from backend.app.services.dataset_service import DatasetService
from backend.app.services.preprocessing_service import PreprocessingService
from backend.app.schemas.preprocessing import PreprocessingRequest


@pytest.fixture
def sample_dataset():
    dataframe = pd.DataFrame({
        "Age": [20, 25, np.nan, 35, 40],
        "Salary": [20000, 25000, 30000, 35000, 40000],
        "Department": [
            "IT", "HR", "IT", "Finance", "HR"
        ],
        "Target": [0, 1, 0, 1, 0]
    })

    metadata = DatasetService.save_dataset(
        dataframe.to_csv(index=False).encode("utf-8"),
        "preprocessing_test.csv"
    )

    return metadata["dataset_id"]


def test_mean_imputation(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        imputation_strategy="mean"
    )

    result = PreprocessingService.apply_preprocessing(request)

    processed_id = result["processed_dataset"]["dataset_id"]

    dataframe, _ = DatasetService.load_dataset(processed_id)

    assert dataframe["Age"].isna().sum() == 0
    assert dataframe["Age"].iloc[2] == pytest.approx(30.0)


def test_median_imputation(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        imputation_strategy="median"
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert dataframe["Age"].isna().sum() == 0
    assert dataframe["Age"].iloc[2] == pytest.approx(30.0)


def test_constant_imputation(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        imputation_strategy="constant",
        fill_value=100
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert dataframe["Age"].iloc[2] == pytest.approx(100.0)


def test_label_encoding(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        encoding_method="label",
        encoding_columns=["Department"]
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert pd.api.types.is_numeric_dtype(
        dataframe["Department"]
    )

    assert dataframe["Department"].nunique() == 3


def test_onehot_encoding(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        encoding_method="onehot",
        encoding_columns=["Department"]
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert "Department" not in dataframe.columns
    assert "Department_IT" in dataframe.columns
    assert "Department_HR" in dataframe.columns
    assert "Department_Finance" in dataframe.columns


def test_standard_scaling(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        scaling_method="standard",
        scaling_columns=["Salary"]
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert dataframe["Salary"].mean() == pytest.approx(0.0)
    assert dataframe["Salary"].std(ddof=0) == pytest.approx(1.0)


def test_minmax_scaling(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        scaling_method="minmax",
        scaling_columns=["Salary"]
    )

    result = PreprocessingService.apply_preprocessing(request)

    dataframe, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert dataframe["Salary"].min() == pytest.approx(0.0)
    assert dataframe["Salary"].max() == pytest.approx(1.0)


def test_duplicate_removal():

    dataframe = pd.DataFrame({
        "Age": [20, 25, 25, 30],
        "Salary": [20000, 25000, 25000, 30000]
    })

    metadata = DatasetService.save_dataset(
        dataframe.to_csv(index=False).encode("utf-8"),
        "duplicate_test.csv"
    )

    request = PreprocessingRequest(
        dataset_id=metadata["dataset_id"],
        remove_duplicates=True
    )

    result = PreprocessingService.apply_preprocessing(request)

    processed, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert len(processed) == 3


def test_infinity_handling():

    dataframe = pd.DataFrame({
        "Value": [10.0, 20.0, np.inf, 40.0]
    })

    metadata = DatasetService.save_dataset(
        dataframe.to_csv(index=False).encode("utf-8"),
        "infinity_test.csv"
    )

    request = PreprocessingRequest(
        dataset_id=metadata["dataset_id"],
        replace_infinity=True,
        imputation_strategy="mean"
    )

    result = PreprocessingService.apply_preprocessing(request)

    processed, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert np.isfinite(processed["Value"]).all()


def test_variance_feature_selection():

    dataframe = pd.DataFrame({
        "Constant": [5, 5, 5, 5, 5],
        "Variable": [1, 2, 3, 4, 5],
        "Target": [0, 1, 0, 1, 0]
    })

    metadata = DatasetService.save_dataset(
        dataframe.to_csv(index=False).encode("utf-8"),
        "variance_test.csv"
    )

    request = PreprocessingRequest(
        dataset_id=metadata["dataset_id"],
        feature_selection_method="variance",
        selection_columns=["Constant", "Variable"],
        target_column="Target"
    )

    result = PreprocessingService.apply_preprocessing(request)

    processed, _ = DatasetService.load_dataset(
        result["processed_dataset"]["dataset_id"]
    )

    assert "Constant" not in processed.columns
    assert "Variable" in processed.columns
    assert "Target" in processed.columns


def test_original_dataset_is_preserved(sample_dataset):

    original, _ = DatasetService.load_dataset(sample_dataset)

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        imputation_strategy="mean",
        scaling_method="standard",
        scaling_columns=["Salary"]
    )

    result = PreprocessingService.apply_preprocessing(request)

    processed_id = result["processed_dataset"]["dataset_id"]

    processed, _ = DatasetService.load_dataset(processed_id)

    original_after, _ = DatasetService.load_dataset(sample_dataset)

    pd.testing.assert_frame_equal(original, original_after)

    assert sample_dataset != processed_id
    assert not original.equals(processed)


def test_preprocessing_history(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        imputation_strategy="median"
    )

    result = PreprocessingService.apply_preprocessing(request)

    history = result["history"]

    assert history["source_dataset_id"] == sample_dataset

    assert (
        history["processed_dataset_id"]
        == result["processed_dataset"]["dataset_id"]
    )

    assert history["operations"]["imputation_strategy"] == "median"


def test_invalid_dataset():

    request = PreprocessingRequest(
        dataset_id="invalid_dataset_id"
    )

    with pytest.raises(ValueError):
        PreprocessingService.apply_preprocessing(request)


def test_invalid_column(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        scaling_method="standard",
        scaling_columns=["NonexistentColumn"]
    )

    with pytest.raises(ValueError, match="Columns not found"):
        PreprocessingService.apply_preprocessing(request)


def test_target_column_protection(sample_dataset):

    request = PreprocessingRequest(
        dataset_id=sample_dataset,
        scaling_method="standard",
        scaling_columns=["Target"],
        target_column="Target"
    )

    with pytest.raises(ValueError, match="Target column"):
        PreprocessingService.apply_preprocessing(request)
        