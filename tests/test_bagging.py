import numpy as np
import pytest

from algorithms.ensemble.bagging import (
    BaggingClassifier,
    BaggingRegressor
)


class SimpleClassifier:

    def fit(self, X, y):

        self.classes_ = np.unique(y)

        self.majority_class_ = max(
            self.classes_,
            key=lambda label: np.sum(y == label)
        )

        return self

    def predict(self, X):

        return np.full(
            len(X),
            self.majority_class_
        )

    def predict_proba(self, X):

        probabilities = []

        for label in self.classes_:

            probabilities.append(
                np.mean(self.classes_ == label)
                * np.ones(len(X))
            )

        return np.column_stack(probabilities)


class SimpleRegressor:

    def fit(self, X, y):

        self.mean_ = np.mean(y)

        return self

    def predict(self, X):

        return np.full(len(X), self.mean_)


def test_classifier_fit():

    X = np.array([[1], [2], [3], [4], [5], [6]])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = BaggingClassifier(
        estimator=SimpleClassifier(),
        n_estimators=5,
        random_state=42
    )

    assert model.fit(X, y) is model


def test_classifier_prediction_shape():

    X = np.array([[1], [2], [3], [4], [5], [6]])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=5,
        random_state=42
    )

    model.fit(X, y)

    assert model.predict(X).shape == (6,)


def test_classifier_score():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([0, 0, 0, 0])

    model = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=3,
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) == 1.0


def test_regressor_prediction_shape():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([2, 4, 6, 8])

    model = BaggingRegressor(
        SimpleRegressor(),
        n_estimators=5,
        random_state=42
    )

    model.fit(X, y)

    assert model.predict(X).shape == (4,)


def test_regressor_prediction():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([2, 4, 6, 8])

    model = BaggingRegressor(
        SimpleRegressor(),
        n_estimators=5,
        random_state=42
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (4,)
    assert np.all(np.isfinite(predictions))

    # Bagging prediction should equal the average
    # prediction of all individual estimators.

    individual_predictions = np.array([
        estimator.predict(X)
        for estimator in model.estimators_
    ])

    expected = np.mean(individual_predictions, axis=0)

    assert np.allclose(predictions, expected)


def test_bootstrap_samples_created():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([0, 0, 1, 1])

    model = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=7,
        random_state=42
    )

    model.fit(X, y)

    assert len(model.estimators_samples_) == 7


def test_estimator_count():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([0, 0, 1, 1])

    model = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=4,
        random_state=42
    )

    model.fit(X, y)

    assert len(model.estimators_) == 4


def test_predict_before_fit():

    model = BaggingClassifier(SimpleClassifier())

    with pytest.raises(RuntimeError):

        model.predict(np.array([[1], [2]]))


def test_invalid_estimator():

    with pytest.raises(ValueError):

        BaggingClassifier(None)


def test_invalid_estimators():

    with pytest.raises(ValueError):

        BaggingClassifier(
            SimpleClassifier(),
            n_estimators=0
        )


def test_invalid_dataset():

    model = BaggingClassifier(SimpleClassifier())

    with pytest.raises(ValueError):

        model.fit(
            np.array([[1], [2]]),
            np.array([0])
        )


def test_reproducibility():

    X = np.array([[1], [2], [3], [4], [5]])

    y = np.array([0, 0, 1, 1, 1])

    model1 = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=5,
        random_state=42
    )

    model2 = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=5,
        random_state=42
    )

    model1.fit(X, y)
    model2.fit(X, y)

    for a, b in zip(
        model1.estimators_samples_,
        model2.estimators_samples_
    ):

        assert np.array_equal(a, b)


def test_get_params():

    model = BaggingClassifier(
        SimpleClassifier(),
        n_estimators=20,
        random_state=42
    )

    params = model.get_params()

    assert params["n_estimators"] == 20
    assert params["random_state"] == 42


def test_regressor_score():

    X = np.array([[1], [2], [3], [4]])

    y = np.array([5, 5, 5, 5])

    model = BaggingRegressor(
        SimpleRegressor(),
        n_estimators=5,
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) == 1.0