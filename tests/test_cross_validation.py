import numpy as np
import pytest

from algorithms.evaluation.cross_validation import (
    KFold,
    cross_val_score
)


class MeanRegressor:

    def fit(self, X, y):

        self.mean_ = np.mean(y)

        return self

    def predict(self, X):

        return np.full(len(X), self.mean_)

    def score(self, X, y):

        predictions = self.predict(X)

        ss_res = np.sum((y - predictions) ** 2)

        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1 - ss_res / ss_tot


def test_default_kfold():

    X = np.arange(100).reshape(100, 1)

    kfold = KFold()

    splits = list(kfold.split(X))

    assert len(splits) == 5


def test_custom_number_of_folds():

    X = np.arange(100).reshape(100, 1)

    kfold = KFold(n_splits=10)

    splits = list(kfold.split(X))

    assert len(splits) == 10


def test_validation_fold_sizes():

    X = np.arange(100).reshape(100, 1)

    kfold = KFold(n_splits=5)

    splits = list(kfold.split(X))

    for _, validation_indices in splits:

        assert len(validation_indices) == 20


def test_unequal_fold_sizes():

    X = np.arange(11).reshape(11, 1)

    kfold = KFold(n_splits=5)

    splits = list(kfold.split(X))

    sizes = [
        len(validation_indices)
        for _, validation_indices in splits
    ]

    assert sizes == [3, 2, 2, 2, 2]


def test_every_sample_validated_once():

    X = np.arange(100).reshape(100, 1)

    kfold = KFold(n_splits=5)

    validation_indices = np.concatenate([
        validation
        for _, validation in kfold.split(X)
    ])

    assert np.array_equal(
        np.sort(validation_indices),
        np.arange(100)
    )


def test_no_overlap_between_train_and_validation():

    X = np.arange(50).reshape(50, 1)

    kfold = KFold(n_splits=5)

    for train, validation in kfold.split(X):

        assert len(
            np.intersect1d(train, validation)
        ) == 0


def test_shuffle_reproducibility():

    X = np.arange(50).reshape(50, 1)

    kfold1 = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    kfold2 = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    splits1 = list(kfold1.split(X))
    splits2 = list(kfold2.split(X))

    for (train1, val1), (train2, val2) in zip(splits1, splits2):

        assert np.array_equal(train1, train2)
        assert np.array_equal(val1, val2)


def test_invalid_number_of_splits():

    with pytest.raises(ValueError):

        KFold(n_splits=1)


def test_more_splits_than_samples():

    X = np.arange(3).reshape(3, 1)

    kfold = KFold(n_splits=5)

    with pytest.raises(ValueError):

        list(kfold.split(X))


def test_cross_val_score_shape():

    X = np.arange(100).reshape(100, 1)

    y = np.arange(100)

    model = MeanRegressor()

    scores = cross_val_score(
        model,
        X,
        y,
        cv=5
    )

    assert scores.shape == (5,)


def test_cross_val_score_values():

    X = np.arange(100).reshape(100, 1)

    y = np.ones(100)

    model = MeanRegressor()

    scores = cross_val_score(
        model,
        X,
        y,
        cv=5
    )

    assert np.allclose(scores, 1.0)


def test_custom_scoring_function():

    X = np.arange(20).reshape(20, 1)

    y = np.ones(20)

    model = MeanRegressor()

    def custom_accuracy(y_true, y_pred):

        return np.mean(y_true == y_pred)

    scores = cross_val_score(
        model,
        X,
        y,
        cv=4,
        scoring=custom_accuracy
    )

    assert np.allclose(scores, 1.0)


def test_invalid_X_dimensions():

    with pytest.raises(ValueError):

        cross_val_score(
            MeanRegressor(),
            np.array([1, 2, 3]),
            np.array([1, 2, 3]),
            cv=3
        )


def test_mismatched_samples():

    with pytest.raises(ValueError):

        cross_val_score(
            MeanRegressor(),
            np.array([[1], [2], [3]]),
            np.array([1, 2]),
            cv=2
        )


def test_get_params():

    model = KFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    params = model.get_params()

    assert params["n_splits"] == 4
    assert params["shuffle"] is True
    assert params["random_state"] == 42


def test_invalid_cv_type():

    with pytest.raises(ValueError):

        cross_val_score(
            MeanRegressor(),
            np.array([[1], [2], [3], [4]]),
            np.array([1, 2, 3, 4]),
            cv="five"
        )