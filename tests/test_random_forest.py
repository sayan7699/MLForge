import numpy as np
import pytest

from algorithms.ensemble.random_forest import (
    RandomForestClassifier,
    RandomForestRegressor
)


def test_classifier_training():

    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) >= 0.8


def test_classifier_prediction_shape():

    X = np.arange(10).reshape(-1, 1)
    y = np.array([0] * 5 + [1] * 5)

    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)

    assert model.predict(X).shape == (10,)


def test_classifier_predict_proba():

    X = np.arange(10).reshape(-1, 1)
    y = np.array([0] * 5 + [1] * 5)

    model = RandomForestClassifier(n_estimators=5, random_state=42)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (10, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_classifier_reproducibility():

    X = np.arange(20).reshape(-1, 1)
    y = np.array([0] * 10 + [1] * 10)

    model1 = RandomForestClassifier(n_estimators=10, random_state=42)
    model2 = RandomForestClassifier(n_estimators=10, random_state=42)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.array_equal(model1.predict(X), model2.predict(X))


def test_classifier_entropy():

    X = np.arange(10).reshape(-1, 1)
    y = np.array([0] * 5 + [1] * 5)

    model = RandomForestClassifier(
        n_estimators=5,
        criterion="entropy",
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) >= 0.8


def test_classifier_invalid_criterion():

    with pytest.raises(ValueError):
        RandomForestClassifier(criterion="invalid")


def test_classifier_untrained():

    model = RandomForestClassifier()

    with pytest.raises(ValueError):
        model.predict([[1]])


def test_regressor_training():

    X = np.arange(1, 11).reshape(-1, 1)
    y = X.flatten() * 2

    model = RandomForestRegressor(
        n_estimators=20,
        max_depth=5,
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) > 0.8


def test_regressor_prediction_shape():

    X = np.arange(10).reshape(-1, 1)
    y = X.flatten() * 3

    model = RandomForestRegressor(n_estimators=5, random_state=42)
    model.fit(X, y)

    assert model.predict(X).shape == (10,)


def test_regressor_mse():

    model = RandomForestRegressor()

    assert model.mse(
        np.array([1, 2, 3]),
        np.array([1, 2, 3])
    ) == 0


def test_regressor_multiple_features():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 6]
    ])

    y = np.array([3, 5, 7, 9, 11])

    model = RandomForestRegressor(n_estimators=5, random_state=42)
    model.fit(X, y)

    assert model.predict(X).shape == (5,)


def test_invalid_n_estimators():

    with pytest.raises(ValueError):
        RandomForestClassifier(n_estimators=0)


def test_invalid_max_features():

    with pytest.raises(ValueError):
        RandomForestClassifier(max_features="invalid")


def test_mismatched_samples():

    X = np.array([[1], [2], [3]])
    y = np.array([0, 1])

    model = RandomForestClassifier()

    with pytest.raises(ValueError):
        model.fit(X, y)