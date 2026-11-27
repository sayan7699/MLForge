import numpy as np
import pytest

from algorithms.supervised.linear_regression import LinearRegression


def test_linear_regression_training():

    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])

    model = LinearRegression(
        learning_rate=0.01,
        n_iterations=2000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert np.allclose(predictions, y, atol=0.1)


def test_prediction_shape():

    X = np.array([[1], [2], [3]])
    y = np.array([2, 4, 6])

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict([[4], [5]])

    assert predictions.shape == (2,)


def test_mse():

    model = LinearRegression()

    actual = np.array([2, 4, 6])
    predicted = np.array([2, 4, 6])

    assert model.mse(actual, predicted) == 0


def test_model_not_trained():

    model = LinearRegression()

    with pytest.raises(ValueError):
        model.predict([[1], [2]])


def test_multiple_features():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6]
    ])

    y = np.array([5, 8, 11, 14, 17])

    model = LinearRegression(
        learning_rate=0.01,
        n_iterations=3000
    )

    model.fit(X, y)

    assert model.score(X, y) > 0.99