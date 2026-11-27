import numpy as np
import pytest

from algorithms.supervised.polynomial_regression import PolynomialRegression


def test_polynomial_training():

    X = np.linspace(-3, 3, 50)

    y = 2 + 3 * X + 2 * X ** 2

    model = PolynomialRegression(
        degree=2,
        learning_rate=0.05,
        n_iterations=3000
    )

    model.fit(X, y)

    assert model.score(X, y) > 0.99


def test_prediction_shape():

    X = np.array([1, 2, 3, 4, 5])
    y = 2 + 3 * X + X ** 2

    model = PolynomialRegression(
        degree=2,
        learning_rate=0.05,
        n_iterations=2000
    )

    model.fit(X, y)

    predictions = model.predict([6, 7])

    assert predictions.shape == (2,)


def test_mse():

    model = PolynomialRegression()

    actual = np.array([2, 4, 6])
    predicted = np.array([2, 4, 6])

    assert model.mse(actual, predicted) == 0


def test_untrained_model():

    model = PolynomialRegression()

    with pytest.raises(ValueError):
        model.predict([1, 2, 3])


def test_invalid_degree():

    with pytest.raises(ValueError):
        PolynomialRegression(degree=0)


def test_multiple_features_rejected():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4]
    ])

    y = np.array([5, 8, 11])

    model = PolynomialRegression()

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_training_history():

    X = np.linspace(-2, 2, 30)
    y = 2 + 3 * X + X ** 2

    model = PolynomialRegression(
        degree=2,
        learning_rate=0.05,
        n_iterations=1000
    )

    model.fit(X, y)

    assert len(model.loss_history) == 1000