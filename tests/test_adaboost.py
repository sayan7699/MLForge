import numpy as np
import pytest

from algorithms.ensemble.adaboost import (
    AdaBoostClassifier,
    DecisionStump
)


def test_decision_stump_fit():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([-1, -1, 1, 1])

    weights = np.full(4, 0.25)

    stump = DecisionStump()

    error = stump.fit(X, y, weights)

    assert error == 0


def test_decision_stump_prediction():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([-1, -1, 1, 1])

    stump = DecisionStump()

    stump.fit(X, y, np.full(4, 0.25))

    predictions = stump.predict(X)

    assert np.array_equal(predictions, y)


def test_adaboost_fit():

    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = AdaBoostClassifier(n_estimators=10)

    assert model.fit(X, y) is model


def test_prediction_shape():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([0, 0, 1, 1])

    model = AdaBoostClassifier(n_estimators=5)

    model.fit(X, y)

    assert model.predict(X).shape == (4,)


def test_prediction_accuracy():

    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = AdaBoostClassifier(n_estimators=10)

    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_estimator_count():

    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = AdaBoostClassifier(n_estimators=10)

    model.fit(X, y)

    assert len(model.estimators_) >= 1


def test_estimator_weights():

    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = AdaBoostClassifier(n_estimators=5)

    model.fit(X, y)

    assert all(weight > 0 for weight in model.estimator_weights_)


def test_decision_function():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([0, 0, 1, 1])

    model = AdaBoostClassifier(n_estimators=5)

    model.fit(X, y)

    scores = model.decision_function(X)

    assert scores.shape == (4,)


def test_invalid_estimators():

    with pytest.raises(ValueError):

        AdaBoostClassifier(n_estimators=0)


def test_invalid_dimensions():

    model = AdaBoostClassifier()

    with pytest.raises(ValueError):

        model.fit(
            np.array([1, 2, 3]),
            np.array([0, 1, 1])
        )


def test_mismatched_samples():

    model = AdaBoostClassifier()

    with pytest.raises(ValueError):

        model.fit(
            np.array([[1], [2]]),
            np.array([0])
        )


def test_more_than_two_classes():

    model = AdaBoostClassifier()

    with pytest.raises(ValueError):

        model.fit(
            np.array([[1], [2], [3]]),
            np.array([0, 1, 2])
        )


def test_predict_before_fit():

    model = AdaBoostClassifier()

    with pytest.raises(RuntimeError):

        model.predict(np.array([[1]]))


def test_get_params():

    model = AdaBoostClassifier(n_estimators=25)

    assert model.get_params()["n_estimators"] == 25


def test_reproducible_predictions():

    X = np.array([[1], [2], [3], [4], [5], [6]])

    y = np.array([0, 0, 0, 1, 1, 1])

    model1 = AdaBoostClassifier(n_estimators=5)
    model2 = AdaBoostClassifier(n_estimators=5)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.array_equal(
        model1.predict(X),
        model2.predict(X)
    )