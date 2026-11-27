import numpy as np
import pytest

from algorithms.evaluation.train_test_split import train_test_split


def create_dataset():

    X = np.arange(200).reshape(100, 2)

    y = np.arange(100)

    return X, y


def test_default_split():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(X, y)

    assert len(X_train) == 80
    assert len(X_test) == 20

    assert len(y_train) == 80
    assert len(y_test) == 20


def test_custom_test_size():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3
    )

    assert len(X_test) == 30
    assert len(X_train) == 70


def test_integer_test_size():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=15
    )

    assert len(X_test) == 15
    assert len(X_train) == 85


def test_reproducibility():

    X, y = create_dataset()

    result1 = train_test_split(
        X, y, random_state=42
    )

    result2 = train_test_split(
        X, y, random_state=42
    )

    for a, b in zip(result1, result2):

        assert np.array_equal(a, b)


def test_shuffle_false():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False
    )

    assert np.array_equal(X_test, X[:20])
    assert np.array_equal(X_train, X[20:])

    assert np.array_equal(y_test, y[:20])
    assert np.array_equal(y_train, y[20:])


def test_all_samples_preserved():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42
    )

    combined_X = np.vstack([X_train, X_test])

    combined_y = np.concatenate([y_train, y_test])

    assert len(combined_X) == len(X)
    assert len(combined_y) == len(y)


def test_feature_target_alignment():

    X, y = create_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42
    )

    assert np.array_equal(X_train[:, 0] // 2, y_train)
    assert np.array_equal(X_test[:, 0] // 2, y_test)


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        train_test_split(
            np.array([1, 2, 3]),
            np.array([1, 2, 3])
        )


def test_mismatched_samples():

    with pytest.raises(ValueError):

        train_test_split(
            np.array([[1], [2], [3]]),
            np.array([1, 2])
        )


def test_invalid_test_size_zero():

    X, y = create_dataset()

    with pytest.raises(ValueError):

        train_test_split(X, y, test_size=0)


def test_invalid_test_size_one():

    X, y = create_dataset()

    with pytest.raises(ValueError):

        train_test_split(X, y, test_size=1.0)


def test_invalid_integer_test_size():

    X, y = create_dataset()

    with pytest.raises(ValueError):

        train_test_split(X, y, test_size=100)


def test_boolean_test_size():

    X, y = create_dataset()

    with pytest.raises(ValueError):

        train_test_split(X, y, test_size=True)


def test_invalid_shuffle():

    X, y = create_dataset()

    with pytest.raises(ValueError):

        train_test_split(X, y, shuffle="yes")


def test_single_sample():

    with pytest.raises(ValueError):

        train_test_split(
            np.array([[1]]),
            np.array([1])
        )