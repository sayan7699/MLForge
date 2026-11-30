import numpy as np
import pytest

from algorithms.feature_selection.feature_selection import (
    VarianceThreshold,
    CorrelationSelector,
    SelectKBest,
    f_classif,
    f_regression
)


# ==================================================
# VARIANCE THRESHOLD TESTS
# ==================================================

def test_variance_threshold():

    X = np.array([
        [1, 10, 5],
        [2, 10, 5],
        [3, 10, 5],
        [4, 10, 5]
    ])

    selector = VarianceThreshold()

    result = selector.fit_transform(X)

    assert result.shape == (4, 1)

    assert np.allclose(
        result[:, 0],
        [1, 2, 3, 4]
    )


def test_variance_values():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    selector = VarianceThreshold()
    selector.fit(X)

    assert np.allclose(
        selector.variances_,
        [2 / 3, 200 / 3]
    )


def test_custom_variance_threshold():

    X = np.array([
        [1, 10],
        [2, 10],
        [3, 10],
        [4, 10]
    ])

    selector = VarianceThreshold(threshold=1.0)

    result = selector.fit_transform(X)

    assert result.shape == (4, 1)


def test_variance_get_support():

    X = np.array([
        [1, 10, 5],
        [2, 10, 5],
        [3, 10, 5]
    ])

    selector = VarianceThreshold()
    selector.fit(X)

    assert np.array_equal(
        selector.get_support(indices=True),
        [0]
    )


def test_variance_no_selected_features():

    X = np.ones((5, 3))

    selector = VarianceThreshold()

    with pytest.raises(ValueError):
        selector.fit(X)


def test_variance_invalid_threshold():

    with pytest.raises(ValueError):
        VarianceThreshold(threshold=-1)


def test_variance_transform_before_fit():

    selector = VarianceThreshold()

    with pytest.raises(RuntimeError):
        selector.transform(np.array([[1, 2]]))


# ==================================================
# CORRELATION SELECTOR TESTS
# ==================================================

def test_correlation_selector():

    X = np.array([
        [1, 2, 10],
        [2, 4, 20],
        [3, 6, 30],
        [4, 8, 40]
    ])

    selector = CorrelationSelector(threshold=0.95)

    result = selector.fit_transform(X)

    assert result.shape[1] == 1


def test_negative_correlation():

    X = np.array([
        [1, 4],
        [2, 3],
        [3, 2],
        [4, 1]
    ])

    selector = CorrelationSelector(threshold=0.9)

    result = selector.fit_transform(X)

    assert result.shape[1] == 1


def test_correlation_support():

    X = np.array([
        [1, 2, 10],
        [2, 4, 15],
        [3, 6, 10],
        [4, 8, 15]
    ])

    selector = CorrelationSelector(threshold=0.95)
    selector.fit(X)

    assert len(selector.get_support(indices=True)) == 2


def test_constant_feature_correlation():

    X = np.array([
        [1, 5],
        [2, 5],
        [3, 5],
        [4, 5]
    ])

    selector = CorrelationSelector()

    result = selector.fit_transform(X)

    assert result.shape == (4, 2)


def test_invalid_correlation_threshold():

    with pytest.raises(ValueError):
        CorrelationSelector(threshold=1.5)


def test_correlation_transform_before_fit():

    selector = CorrelationSelector()

    with pytest.raises(RuntimeError):
        selector.transform(np.array([[1, 2]]))


# ==================================================
# F_CLASSIF TESTS
# ==================================================

def test_f_classif():

    X = np.array([
        [1, 10],
        [2, 10],
        [3, 10],
        [8, 10],
        [9, 10],
        [10, 10]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    scores = f_classif(X, y)

    assert scores[0] > 0
    assert scores[1] == 0


def test_f_classif_perfect_separation():

    X = np.array([
        [1],
        [1],
        [1],
        [10],
        [10],
        [10]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    scores = f_classif(X, y)

    assert np.isinf(scores[0])


def test_f_classif_invalid_target():

    X = np.array([
        [1],
        [2],
        [3]
    ])

    y = np.array([0, 1])

    with pytest.raises(ValueError):
        f_classif(X, y)


def test_f_classif_single_class():

    X = np.array([
        [1],
        [2],
        [3]
    ])

    y = np.array([0, 0, 0])

    with pytest.raises(ValueError):
        f_classif(X, y)


# ==================================================
# F_REGRESSION TESTS
# ==================================================

def test_f_regression():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30],
        [4, 40],
        [5, 50]
    ])

    y = np.array([2, 4, 6, 8, 10])

    scores = f_regression(X, y)

    assert np.isinf(scores[0])
    assert np.isinf(scores[1])


def test_f_regression_constant_feature():

    X = np.array([
        [1, 5],
        [2, 5],
        [3, 5],
        [4, 5]
    ])

    y = np.array([1, 2, 3, 4])

    scores = f_regression(X, y)

    assert scores[1] == 0


def test_f_regression_constant_target():

    X = np.array([
        [1],
        [2],
        [3],
        [4]
    ])

    y = np.array([5, 5, 5, 5])

    scores = f_regression(X, y)

    assert scores[0] == 0


def test_f_regression_insufficient_samples():

    X = np.array([
        [1],
        [2]
    ])

    y = np.array([1, 2])

    with pytest.raises(ValueError):
        f_regression(X, y)


# ==================================================
# SELECT KBEST TESTS
# ==================================================

def test_select_k_best_classification():

    X = np.array([
        [1, 10, 5],
        [2, 10, 5],
        [3, 10, 5],
        [8, 10, 5],
        [9, 10, 5],
        [10, 10, 5]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    selector = SelectKBest(
        k=1,
        score_func="f_classif"
    )

    result = selector.fit_transform(X, y)

    assert result.shape == (6, 1)

    assert np.array_equal(
        result[:, 0],
        X[:, 0]
    )


def test_select_k_best_regression():

    X = np.array([
        [1, 10, 5],
        [2, 20, 5],
        [3, 30, 5],
        [4, 40, 5],
        [5, 50, 5]
    ])

    y = np.array([2, 4, 6, 8, 10])

    selector = SelectKBest(
        k=1,
        score_func="f_regression"
    )

    result = selector.fit_transform(X, y)

    assert result.shape == (5, 1)


def test_select_k_best_support():

    X = np.array([
        [1, 10, 5],
        [2, 10, 5],
        [3, 10, 5],
        [8, 10, 5],
        [9, 10, 5],
        [10, 10, 5]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    selector = SelectKBest(k=1)
    selector.fit(X, y)

    assert np.array_equal(
        selector.get_support(indices=True),
        [0]
    )


def test_select_k_best_invalid_k():

    with pytest.raises(ValueError):
        SelectKBest(k=0)

    with pytest.raises(ValueError):
        SelectKBest(k=5).fit(
            np.array([[1, 2], [3, 4]]),
            np.array([0, 1])
        )


def test_select_k_best_invalid_score_function():

    with pytest.raises(ValueError):
        SelectKBest(k=1, score_func="invalid")


def test_select_k_best_transform_before_fit():

    selector = SelectKBest(k=1)

    with pytest.raises(RuntimeError):
        selector.transform(np.array([[1, 2]]))


# ==================================================
# GENERAL VALIDATION TESTS
# ==================================================

def test_invalid_dimensions():

    selector = VarianceThreshold()

    with pytest.raises(ValueError):
        selector.fit(np.array([1, 2, 3]))


def test_empty_input():

    selector = VarianceThreshold()

    with pytest.raises(ValueError):
        selector.fit(np.empty((0, 2)))


def test_nan_input():

    selector = VarianceThreshold()

    with pytest.raises(ValueError):
        selector.fit(np.array([
            [1, 2],
            [3, np.nan]
        ]))


def test_infinite_input():

    selector = VarianceThreshold()

    with pytest.raises(ValueError):
        selector.fit(np.array([
            [1, 2],
            [3, np.inf]
        ]))


def test_wrong_feature_count():

    selector = VarianceThreshold()

    selector.fit(np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ]))

    with pytest.raises(ValueError):
        selector.transform(np.array([[1, 2, 3]]))