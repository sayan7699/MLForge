import numpy as np
import pandas as pd
import pytest

from algorithms.data.dataset_explorer import DatasetExplorer


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "Age": [20, 25, 30, 35, 40],
        "Salary": [20000, 30000, 40000, 50000, 60000],
        "Department": [
            "Mining",
            "Computer Science",
            "Mechanical",
            "Mining",
            "Electrical"
        ]
    })


@pytest.fixture
def explorer(sample_data):

    return DatasetExplorer(sample_data)


def test_initialization(sample_data):

    explorer = DatasetExplorer(sample_data)

    assert explorer.data.shape == (5, 3)


def test_input_must_be_dataframe():

    with pytest.raises(TypeError):
        DatasetExplorer(np.array([[1, 2], [3, 4]]))


def test_empty_dataframe():

    with pytest.raises(ValueError):
        DatasetExplorer(pd.DataFrame())


def test_duplicate_column_names():

    data = pd.DataFrame(
        [[1, 2]],
        columns=["Age", "Age"]
    )

    with pytest.raises(ValueError):
        DatasetExplorer(data)


def test_numeric_columns(explorer):

    assert explorer.get_numeric_columns() == [
        "Age",
        "Salary"
    ]


def test_categorical_columns(explorer):

    assert explorer.get_categorical_columns() == [
        "Department"
    ]


def test_numeric_statistics(explorer):

    result = explorer.describe_numeric()

    assert "mean" in result.columns
    assert "std" in result.columns
    assert "min" in result.columns
    assert "max" in result.columns

    assert result.loc["Age", "mean"] == 30


def test_categorical_summary(explorer):

    result = explorer.categorical_summary()

    assert "Department" in result

    assert result["Department"].loc["Mining", "count"] == 2


def test_categorical_percentages(explorer):

    result = explorer.categorical_summary()

    mining_percentage = (
        result["Department"].loc["Mining", "percentage"]
    )

    assert mining_percentage == 40


def test_correlation_matrix(explorer):

    result = explorer.correlation_matrix()

    assert result.shape == (2, 2)

    assert np.isclose(result.loc["Age", "Age"], 1)


def test_spearman_correlation(explorer):

    result = explorer.correlation_matrix(
        method="spearman"
    )

    assert result.shape == (2, 2)


def test_kendall_correlation(explorer):

    result = explorer.correlation_matrix(
        method="kendall"
    )

    assert result.shape == (2, 2)


def test_invalid_correlation_method(explorer):

    with pytest.raises(ValueError):
        explorer.correlation_matrix(method="invalid")


def test_missing_value_report():

    data = pd.DataFrame({
        "Age": [20, np.nan, 30],
        "Salary": [10000, 20000, np.nan]
    })

    explorer = DatasetExplorer(data)

    result = explorer.missing_value_report()

    assert result.loc["Age", "missing_count"] == 1
    assert result.loc["Salary", "missing_count"] == 1

    assert result.loc["Age", "missing_percentage"] == pytest.approx(
        100 / 3
    )


def test_duplicate_report():

    data = pd.DataFrame({
        "Age": [20, 20, 30],
        "Salary": [10000, 10000, 30000]
    })

    explorer = DatasetExplorer(data)

    result = explorer.duplicate_report()

    assert result["duplicate_count"] == 1
    assert result["unique_rows"] == 2


def test_outlier_detection():

    data = pd.DataFrame({
        "Age": [10, 11, 12, 13, 14, 100]
    })

    explorer = DatasetExplorer(data)

    result = explorer.outlier_summary()

    assert result["Age"]["outlier_count"] == 1


def test_outlier_percentage():

    data = pd.DataFrame({
        "Age": [10, 11, 12, 13, 14, 100]
    })

    explorer = DatasetExplorer(data)

    result = explorer.outlier_summary()

    assert result["Age"]["outlier_percentage"] == pytest.approx(
        100 / 6
    )


def test_quality_report(explorer):

    result = explorer.quality_report()

    assert result["total_rows"] == 5
    assert result["total_columns"] == 3
    assert result["numeric_columns"] == 2
    assert result["categorical_columns"] == 1
    assert result["missing_cells"] == 0


def test_complete_analysis(explorer):

    result = explorer.analyze()

    expected_keys = {
        "numerical_statistics",
        "categorical_statistics",
        "correlation_matrix",
        "missing_values",
        "duplicates",
        "outliers",
        "quality_report"
    }

    assert set(result.keys()) == expected_keys


def test_get_dataframe_returns_copy(explorer):

    copied_data = explorer.get_dataframe()

    copied_data.loc[0, "Age"] = 999

    assert explorer.data.loc[0, "Age"] == 20


def test_missing_categorical_values():

    data = pd.DataFrame({
        "Department": ["Mining", None, "Mining", "Mechanical"]
    })

    explorer = DatasetExplorer(data)

    result = explorer.categorical_summary()

    assert result["Department"]["count"].sum() == 4


def test_no_numeric_columns():

    data = pd.DataFrame({
        "Department": ["Mining", "Mechanical"]
    })

    explorer = DatasetExplorer(data)

    assert explorer.describe_numeric().empty
    assert explorer.correlation_matrix().empty


def test_no_categorical_columns():

    data = pd.DataFrame({
        "Age": [20, 30, 40],
        "Salary": [10000, 20000, 30000]
    })

    explorer = DatasetExplorer(data)

    assert explorer.categorical_summary() == {}


def test_original_dataframe_not_modified(sample_data):

    original = sample_data.copy(deep=True)

    DatasetExplorer(sample_data)

    pd.testing.assert_frame_equal(
        sample_data,
        original
    )