import numpy as np
import pytest

from algorithms.supervised.naive_bayes import (
    GaussianNB,
    MultinomialNB
)


# =====================================
# GAUSSIAN NAIVE BAYES TESTS
# =====================================

def test_gaussian_training():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [7, 8],
        [8, 9],
        [9, 8]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = GaussianNB()
    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_gaussian_prediction_shape():

    X = np.array([[1], [2], [3], [7], [8], [9]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = GaussianNB()
    model.fit(X, y)

    assert model.predict(X).shape == (6,)


def test_gaussian_predict_proba():

    X = np.array([[1], [2], [3], [7], [8], [9]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = GaussianNB()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (6, 2)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_gaussian_multiple_features():

    X = np.array([
        [1, 2],
        [2, 3],
        [7, 8],
        [8, 9]
    ])

    y = np.array([0, 0, 1, 1])

    model = GaussianNB()
    model.fit(X, y)

    assert model.predict(X).shape == (4,)


def test_gaussian_untrained():

    model = GaussianNB()

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_gaussian_invalid_smoothing():

    with pytest.raises(ValueError):
        GaussianNB(var_smoothing=-1)


def test_gaussian_mismatched_samples():

    X = np.array([[1], [2], [3]])
    y = np.array([0, 1])

    model = GaussianNB()

    with pytest.raises(ValueError):
        model.fit(X, y)


# =====================================
# MULTINOMIAL NAIVE BAYES TESTS
# =====================================

def test_multinomial_training():

    X = np.array([
        [5, 1, 0],
        [4, 2, 0],
        [0, 1, 5],
        [0, 2, 4]
    ])

    y = np.array([0, 0, 1, 1])

    model = MultinomialNB()
    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_multinomial_prediction_shape():

    X = np.array([
        [5, 1],
        [4, 2],
        [0, 5],
        [1, 4]
    ])

    y = np.array([0, 0, 1, 1])

    model = MultinomialNB()
    model.fit(X, y)

    assert model.predict(X).shape == (4,)


def test_multinomial_predict_proba():

    X = np.array([
        [5, 1],
        [4, 2],
        [0, 5],
        [1, 4]
    ])

    y = np.array([0, 0, 1, 1])

    model = MultinomialNB()
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (4, 2)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )


def test_multinomial_alpha_smoothing():

    X = np.array([
        [1, 0],
        [0, 1]
    ])

    y = np.array([0, 1])

    model = MultinomialNB(alpha=1.0)
    model.fit(X, y)

    assert np.all(np.isfinite(model.feature_log_prob))


def test_multinomial_negative_values():

    X = np.array([
        [1, -1],
        [2, 3]
    ])

    y = np.array([0, 1])

    model = MultinomialNB()

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_multinomial_invalid_alpha():

    with pytest.raises(ValueError):
        MultinomialNB(alpha=0)


def test_multinomial_untrained():

    model = MultinomialNB()

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_multinomial_mismatched_samples():

    X = np.array([[1, 2], [3, 4]])
    y = np.array([0])

    model = MultinomialNB()

    with pytest.raises(ValueError):
        model.fit(X, y)