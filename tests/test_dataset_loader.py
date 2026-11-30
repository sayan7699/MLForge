import numpy as np
import pandas as pd
import pytest

from algorithms.data.dataset_loader import DatasetLoader


@pytest.fixture
def sample_csv(tmp_path):

    data = pd.DataFrame({
        "Age": [22, 25, 30, 35, 40],
        "Salary": [25000, 30000, 40000, 50000, 60000],
        "Department": [
            "Mining",
            "Computer Science",
            "Mechanical",
            "Mining",
            "Electrical"
        ],
        "Selected": [1, 1, 0, 1, 0]
    })

    path = tmp_path / "sample.csv"

    data.to_csv(path, index=False)

    return path


def test_load_csv(sample_csv):

    loader = DatasetLoader()

    data = loader.load_csv(sample_csv)

    assert isinstance(data, pd.DataFrame)
    assert data.shape == (5, 4)
    assert loader.is_loaded


def test_file_not_found():

    loader = DatasetLoader()

    with pytest.raises(FileNotFoundError):
        loader.load_csv("missing.csv")


def test_invalid_file_extension(tmp_path):

    file = tmp_path / "data.txt"
    file.write_text("sample data")

    loader = DatasetLoader()

    with pytest.raises(ValueError):
        loader.load_csv(file)


def test_empty_csv(tmp_path):

    file = tmp_path / "empty.csv"
    file.write_text("")

    loader = DatasetLoader()

    with pytest.raises(ValueError):
        loader.load_csv(file)


def test_csv_without_data_rows(tmp_path):

    file = tmp_path / "header_only.csv"
    file.write_text("Age,Salary\n")

    loader = DatasetLoader()

    with pytest.raises(ValueError):
        loader.load_csv(file)


def test_get_columns(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    assert loader.get_columns() == [
        "Age",
        "Salary",
        "Department",
        "Selected"
    ]


def test_get_shape(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    assert loader.get_shape() == (5, 4)


def test_preview(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    result = loader.preview(3)

    assert result.shape == (3, 4)


def test_preview_zero_rows(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    assert loader.preview(0).empty


def test_invalid_preview_size(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    with pytest.raises(ValueError):
        loader.preview(-1)


def test_numeric_columns(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    assert loader.get_numeric_columns() == [
        "Age",
        "Salary",
        "Selected"
    ]


def test_categorical_columns(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    assert loader.get_categorical_columns() == [
        "Department"
    ]


def test_get_dtypes(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    dtypes = loader.get_dtypes()

    assert dtypes["Age"] == "int64"
    assert dtypes["Department"] in ("object", "str")


def test_missing_values(tmp_path):

    data = pd.DataFrame({
        "Age": [20, np.nan, 30],
        "Salary": [10000, 20000, np.nan]
    })

    path = tmp_path / "missing.csv"
    data.to_csv(path, index=False)

    loader = DatasetLoader()
    loader.load_csv(path)

    missing = loader.get_missing_values()

    assert missing["Age"] == 1
    assert missing["Salary"] == 1


def test_duplicate_count(tmp_path):

    data = pd.DataFrame({
        "Age": [20, 20, 30],
        "Salary": [10000, 10000, 30000]
    })

    path = tmp_path / "duplicates.csv"
    data.to_csv(path, index=False)

    loader = DatasetLoader()
    loader.load_csv(path)

    assert loader.get_duplicate_count() == 1


def test_feature_target_extraction(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    X, y = loader.get_features_target("Selected")

    assert X.shape == (5, 3)
    assert y.shape == (5,)

    assert np.array_equal(y, [1, 1, 0, 1, 0])


def test_invalid_target_column(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    with pytest.raises(ValueError):
        loader.get_features_target("Unknown")


def test_get_dataframe_returns_copy(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    copied_data = loader.get_dataframe()

    copied_data.loc[0, "Age"] = 999

    assert loader.data.loc[0, "Age"] == 22


def test_summary(sample_csv):

    loader = DatasetLoader()
    loader.load_csv(sample_csv)

    summary = loader.get_summary()

    assert summary["rows"] == 5
    assert summary["columns"] == 4

    assert summary["total_missing_values"] == 0

    assert summary["duplicate_rows"] == 0

    assert summary["file_name"] == "sample.csv"


def test_operation_before_loading():

    loader = DatasetLoader()

    with pytest.raises(RuntimeError):
        loader.get_shape()

    with pytest.raises(RuntimeError):
        loader.preview()

    with pytest.raises(RuntimeError):
        loader.get_summary()

    with pytest.raises(RuntimeError):
        loader.get_features_target("Target")


def test_get_params_before_loading():

    loader = DatasetLoader()

    params = loader.get_params()

    assert params["is_loaded"] is False
    assert params["file_path"] is None


def test_load_csv_with_custom_separator(tmp_path):

    file = tmp_path / "data.csv"

    file.write_text(
        "Age;Salary\n20;10000\n30;20000\n"
    )

    loader = DatasetLoader()

    data = loader.load_csv(
        file,
        sep=";"
    )

    assert data.shape == (2, 2)