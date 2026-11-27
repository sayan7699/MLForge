import numpy as np
import pytest

from algorithms.supervised.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)


def test_classifier_training():

    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = DecisionTreeClassifier()

    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_classifier_prediction_shape():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier()
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (4,)


def test_classifier_predict_proba():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (4, 2)
    assert np.allclose(np.sum(probabilities, axis=1), 1.0)


def test_classifier_entropy():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model = DecisionTreeClassifier(criterion="entropy")
    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_classifier_max_depth():

    X = np.arange(10).reshape(-1, 1)
    y = np.array([0, 1] * 5)

    model = DecisionTreeClassifier(max_depth=1)
    model.fit(X, y)

    assert model.root is not None


def test_classifier_invalid_criterion():

    with pytest.raises(ValueError):
        DecisionTreeClassifier(criterion="invalid")


def test_classifier_untrained():

    model = DecisionTreeClassifier()

    with pytest.raises(ValueError):
        model.predict([[1]])


def test_regressor_training():

    X = np.arange(1, 7).reshape(-1, 1)
    y = np.array([2, 4, 6, 8, 10, 12])

    model = DecisionTreeRegressor()
    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_regressor_prediction_shape():

    X = np.arange(1, 6).reshape(-1, 1)
    y = X.flatten() * 2

    model = DecisionTreeRegressor()
    model.fit(X, y)

    assert model.predict(X).shape == (5,)


def test_regressor_mse():

    model = DecisionTreeRegressor()

    y_true = np.array([2, 4, 6])
    y_pred = np.array([2, 4, 6])

    assert model.mse(y_true, y_pred) == 0.0


def test_regressor_multiple_features():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ])

    y = np.array([3, 5, 7, 9])

    model = DecisionTreeRegressor()
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (4,)


def test_invalid_max_depth():

    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=0)


def test_mismatched_samples():

    X = np.array([[1], [2], [3]])
    y = np.array([0, 1])

    model = DecisionTreeClassifier()

    with pytest.raises(ValueError):
        model.fit(X, y)