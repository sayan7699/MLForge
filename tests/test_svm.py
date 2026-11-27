import numpy as np
import pytest

from algorithms.supervised.svm import SVMClassifier


def test_linear_svm_training():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [7, 8],
        [8, 9],
        [9, 8]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="linear",
        C=1.0,
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) >= 0.95


def test_linear_svm_prediction_shape():

    X = np.array([[1], [2], [3], [7], [8], [9]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="linear",
        random_state=42
    )

    model.fit(X, y)

    assert model.predict(X).shape == (6,)


def test_rbf_kernel():

    X = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
        [7, 7],
        [8, 8],
        [9, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="rbf",
        random_state=42
    )

    model.fit(X, y)

    assert model.score(X, y) >= 0.95


def test_polynomial_kernel():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [7, 8],
        [8, 9],
        [9, 8]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="poly",
        degree=2,
        random_state=42
    )

    model.fit(X, y)

    assert model.predict(X).shape == (6,)


def test_multiclass_classification():

    X = np.array([
        [1, 1],
        [1, 2],
        [2, 1],
        [7, 7],
        [8, 7],
        [7, 8],
        [4, 9],
        [5, 9],
        [5, 10]
    ])

    y = np.array([
        0, 0, 0,
        1, 1, 1,
        2, 2, 2
    ])

    model = SVMClassifier(
        kernel="linear",
        random_state=42
    )

    model.fit(X, y)

    assert model.predict(X).shape == (9,)
    assert model.score(X, y) >= 0.85


def test_decision_function():

    X = np.array([[1], [2], [3], [7], [8], [9]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="linear",
        random_state=42
    )

    model.fit(X, y)

    scores = model.decision_function(X)

    assert scores.shape == (6,)


def test_support_vectors():

    X = np.array([[1], [2], [3], [7], [8], [9]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = SVMClassifier(
        kernel="linear",
        random_state=42
    )

    model.fit(X, y)

    assert model.n_support_ is not None
    assert model.n_support_[0] > 0


def test_untrained_model():

    model = SVMClassifier()

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_invalid_kernel():

    with pytest.raises(ValueError):
        SVMClassifier(kernel="invalid")


def test_invalid_C():

    with pytest.raises(ValueError):
        SVMClassifier(C=0)


def test_invalid_target():

    X = np.array([[1], [2], [3]])

    y = np.array([0, 0, 0])

    model = SVMClassifier()

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_mismatched_samples():

    X = np.array([[1], [2], [3]])

    y = np.array([0, 1])

    model = SVMClassifier()

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_reproducibility():

    X = np.array([
        [1, 2],
        [2, 3],
        [3, 3],
        [7, 8],
        [8, 9],
        [9, 8]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model1 = SVMClassifier(random_state=42)
    model2 = SVMClassifier(random_state=42)

    model1.fit(X, y)
    model2.fit(X, y)

    assert np.array_equal(
        model1.predict(X),
        model2.predict(X)
    )