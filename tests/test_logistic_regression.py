import numpy as np
import pytest

from algorithms.supervised.logistic_regression import LogisticRegression


def test_sigmoid():

    result = LogisticRegression.sigmoid(np.array([0]))

    assert np.allclose(result, [0.5])


def test_model_training():

    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.1,
        n_iterations=3000
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert np.array_equal(predictions, y)


def test_probability_range():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_prediction_shape():

    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    predictions = model.predict([[5], [6]])

    assert predictions.shape == (2,)


def test_multiple_features():

    X = np.array([
        [1, 1],
        [2, 1],
        [1, 2],
        [5, 5],
        [6, 5],
        [5, 6]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.1,
        n_iterations=3000
    )

    model.fit(X, y)

    assert model.score(X, y) > 0.99


def test_untrained_model():

    model = LogisticRegression()

    with pytest.raises(ValueError):
        model.predict([[1], [2]])


def test_invalid_target():

    X = np.array([[1], [2], [3]])
    y = np.array([0, 1, 2])

    model = LogisticRegression()

    with pytest.raises(ValueError):
        model.fit(X, y)