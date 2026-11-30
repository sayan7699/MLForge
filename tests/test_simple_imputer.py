import numpy as np
import pytest

from algorithms.preprocessing.simple_imputer import SimpleImputer


def test_mean_imputation():

    X = np.array([
        [10, 100],
        [20, np.nan],
        [30, 300]
    ])

    imputer = SimpleImputer(strategy="mean")
    X_result = imputer.fit_transform(X)

    assert np.allclose(
        X_result,
        [
            [10, 100],
            [20, 200],
            [30, 300]
        ]
    )


def test_median_imputation():

    X = np.array([
        [10],
        [20],
        [np.nan],
        [100]
    ])

    imputer = SimpleImputer(strategy="median")
    X_result = imputer.fit_transform(X)

    assert np.allclose(
        X_result[:, 0],
        [10, 20, 20, 100]
    )


def test_most_frequent_imputation():

    X = np.array([
        ["Red"],
        ["Blue"],
        [None],
        ["Red"]
    ], dtype=object)

    imputer = SimpleImputer(strategy="most_frequent")
    X_result = imputer.fit_transform(X)

    assert list(X_result[:, 0]) == [
        "Red",
        "Blue",
        "Red",
        "Red"
    ]


def test_constant_imputation():

    X = np.array([
        [10],
        [np.nan],
        [30]
    ])

    imputer = SimpleImputer(
        strategy="constant",
        fill_value=0
    )

    X_result = imputer.fit_transform(X)

    assert np.allclose(
        X_result[:, 0],
        [10, 0, 30]
    )


def test_constant_default_value():

    X = np.array([
        [1],
        [np.nan],
        [3]
    ])

    imputer = SimpleImputer(strategy="constant")
    X_result = imputer.fit_transform(X)

    assert np.allclose(
        X_result[:, 0],
        [1, 0, 3]
    )


def test_statistics_are_calculated():

    X = np.array([
        [10, 100],
        [20, 200],
        [30, 300]
    ])

    imputer = SimpleImputer(strategy="mean")
    imputer.fit(X)

    assert np.allclose(
        imputer.statistics_,
        [20, 200]
    )


def test_multiple_missing_values():

    X = np.array([
        [np.nan, 10],
        [np.nan, 20],
        [30, np.nan],
        [40, np.nan]
    ])

    imputer = SimpleImputer(strategy="mean")
    X_result = imputer.fit_transform(X)

    expected = np.array([
        [35, 10],
        [35, 20],
        [30, 15],
        [40, 15]
    ])

    assert np.allclose(X_result, expected)


def test_no_missing_values():

    X = np.array([
        [10, 20],
        [30, 40]
    ])

    imputer = SimpleImputer(strategy="mean")
    X_result = imputer.fit_transform(X)

    assert np.allclose(X_result, X)


def test_transform_before_fit():

    imputer = SimpleImputer()

    with pytest.raises(RuntimeError):
        imputer.transform(np.array([[1, 2]]))


def test_wrong_feature_count():

    imputer = SimpleImputer(strategy="mean")

    imputer.fit(np.array([
        [1, 2],
        [3, 4]
    ]))

    with pytest.raises(ValueError):
        imputer.transform(np.array([[1, 2, 3]]))


def test_invalid_strategy():

    with pytest.raises(ValueError):
        SimpleImputer(strategy="unknown")


def test_empty_input():

    imputer = SimpleImputer()

    with pytest.raises(ValueError):
        imputer.fit(np.empty((0, 2)))


def test_invalid_dimensions():

    imputer = SimpleImputer()

    with pytest.raises(ValueError):
        imputer.fit(np.array([1, 2, 3]))


def test_all_missing_column():

    X = np.array([
        [np.nan, 10],
        [np.nan, 20]
    ])

    imputer = SimpleImputer(strategy="mean")

    with pytest.raises(ValueError):
        imputer.fit(X)


def test_categorical_constant_imputation():

    X = np.array([
        ["Apple"],
        [None],
        ["Orange"]
    ], dtype=object)

    imputer = SimpleImputer(
        strategy="constant",
        fill_value="Unknown"
    )

    X_result = imputer.fit_transform(X)

    assert list(X_result[:, 0]) == [
        "Apple",
        "Unknown",
        "Orange"
    ]


def test_custom_missing_value():

    X = np.array([
        [10, -999],
        [20, 200],
        [30, 300]
    ])

    imputer = SimpleImputer(
        strategy="mean",
        missing_values=-999
    )

    X_result = imputer.fit_transform(X)

    assert np.allclose(
        X_result,
        [
            [10, 250],
            [20, 200],
            [30, 300]
        ]
    )


def test_most_frequent_tie():

    X = np.array([
        ["A"],
        ["B"],
        [None]
    ], dtype=object)

    imputer = SimpleImputer(strategy="most_frequent")
    X_result = imputer.fit_transform(X)

    # First occurring value wins a tie.
    assert X_result[2, 0] == "A"


def test_get_params():

    imputer = SimpleImputer(
        strategy="constant",
        fill_value=-1
    )

    params = imputer.get_params()

    assert params["strategy"] == "constant"
    assert params["fill_value"] == -1