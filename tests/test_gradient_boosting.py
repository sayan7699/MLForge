import numpy as np
import pytest

from algorithms.ensemble.gradient_boosting import (
    GradientBoostingRegressor
)


def create_dataset():

    X = np.linspace(0, 10, 100).reshape(-1, 1)

    y = 2 * X.ravel() + np.sin(X.ravel())

    return X, y


def test_model_fit():

    X, y = create_dataset()

    model = GradientBoostingRegressor(
        n_estimators=10,
        learning_rate=0.1,
        max_depth=2
    )

    assert model.fit(X, y) is model


def test_prediction_shape():

    X, y = create_dataset()

    model = GradientBoostingRegressor(n_estimators=10)

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (100,)


def test_prediction_finite():

    X, y = create_dataset()

    model = GradientBoostingRegressor(n_estimators=10)

    model.fit(X, y)

    predictions = model.predict(X)

    assert np.all(np.isfinite(predictions))


def test_estimator_count():

    X, y = create_dataset()

    model = GradientBoostingRegressor(n_estimators=15)

    model.fit(X, y)

    assert len(model.estimators_) == 15


def test_training_score_count():

    X, y = create_dataset()

    model = GradientBoostingRegressor(n_estimators=12)

    model.fit(X, y)

    assert len(model.train_score_) == 12


def test_training_loss_reduction():

    X, y = create_dataset()

    model = GradientBoostingRegressor(
        n_estimators=50,
        learning_rate=0.1,
        max_depth=2
    )

    model.fit(X, y)

    assert model.train_score_[-1] < model.train_score_[0]


def test_score():

    X, y = create_dataset()

    model = GradientBoostingRegressor(
        n_estimators=50,
        learning_rate=0.1,
        max_depth=2
    )

    model.fit(X, y)

    score = model.score(X, y)

    assert score > 0.5


def test_initial_prediction():

    X, y = create_dataset()

    model = GradientBoostingRegressor(n_estimators=5)

    model.fit(X, y)

    assert np.isclose(
        model.init_prediction_,
        np.mean(y)
    )


def test_invalid_estimators():

    with pytest.raises(ValueError):

        GradientBoostingRegressor(n_estimators=0)


def test_invalid_learning_rate():

    with pytest.raises(ValueError):

        GradientBoostingRegressor(learning_rate=0)


def test_invalid_depth():

    with pytest.raises(ValueError):

        GradientBoostingRegressor(max_depth=0)


def test_predict_before_fit():

    model = GradientBoostingRegressor()

    with pytest.raises(RuntimeError):

        model.predict(np.array([[1], [2]]))


def test_invalid_dimensions():

    model = GradientBoostingRegressor()

    with pytest.raises(ValueError):

        model.fit(
            np.array([1, 2, 3]),
            np.array([2, 4, 6])
        )


def test_mismatched_samples():

    model = GradientBoostingRegressor()

    with pytest.raises(ValueError):

        model.fit(
            np.array([[1], [2], [3]]),
            np.array([2, 4])
        )


def test_get_params():

    model = GradientBoostingRegressor(
        n_estimators=20,
        learning_rate=0.05,
        max_depth=4
    )

    params = model.get_params()

    assert params["n_estimators"] == 20
    assert params["learning_rate"] == 0.05
    assert params["max_depth"] == 4