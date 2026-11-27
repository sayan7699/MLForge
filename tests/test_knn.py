import numpy as np
import pytest

from algorithms.supervised.knn import KNNClassifier, KNNRegressor


def test_knn_classification():

    X = np.array([[1], [2], [3], [6], [7], [8]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = KNNClassifier(k=3)

    model.fit(X, y)

    predictions = model.predict([[1.5], [7.5]])

    assert np.array_equal(predictions, [0, 1])


def test_knn_regression():

    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    model = KNNRegressor(k=1)

    model.fit(X, y)

    predictions = model.predict([[2], [4]])

    assert np.array_equal(predictions, [4, 8])


def test_euclidean_distance():

    model = KNNClassifier(k=1)

    X = np.array([[0, 0], [3, 4]])
    y = np.array([0, 1])

    model.fit(X, y)

    prediction = model.predict([[2.9, 4]])

    assert prediction[0] == 1


def test_manhattan_distance():

    model = KNNClassifier(k=1, metric="manhattan")

    X = np.array([[0, 0], [3, 3]])
    y = np.array([0, 1])

    model.fit(X, y)

    prediction = model.predict([[2, 3]])

    assert prediction[0] == 1


def test_predict_proba():

    X = np.array([[1], [2], [3], [6], [7], [8]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = KNNClassifier(k=3)

    model.fit(X, y)

    probabilities = model.predict_proba([[1.5]])

    assert probabilities.shape == (1, 2)

    assert np.isclose(np.sum(probabilities[0]), 1.0)


def test_invalid_k():

    with pytest.raises(ValueError):
        KNNClassifier(k=0)


def test_k_greater_than_samples():

    model = KNNClassifier(k=5)

    with pytest.raises(ValueError):
        model.fit([[1], [2]], [0, 1])


def test_untrained_model():

    model = KNNClassifier(k=3)

    with pytest.raises(ValueError):
        model.predict([[1]])


def test_regression_mse():

    model = KNNRegressor()

    actual = np.array([2, 4, 6])
    predicted = np.array([2, 4, 6])

    assert model.mse(actual, predicted) == 0


def test_regression_multiple_features():

    X = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
        [4, 4]
    ])

    y = np.array([2, 4, 6, 8])

    model = KNNRegressor(k=1)

    model.fit(X, y)

    predictions = model.predict([[3, 3]])

    assert predictions[0] == 6