import numpy as np
import pytest

from algorithms.preprocessing.standard_scaler import StandardScaler


def test_fit_calculates_mean():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler()
    scaler.fit(X)

    assert np.allclose(scaler.mean_, [2, 20])


def test_fit_calculates_variance():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler()
    scaler.fit(X)

    assert np.allclose(scaler.var_, [2 / 3, 200 / 3])


def test_standardized_mean_is_zero():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(np.mean(X_scaled, axis=0), 0)


def test_standardized_std_is_one():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(np.std(X_scaled, axis=0), 1)


def test_constant_feature():

    X = np.array([
        [1, 5],
        [2, 5],
        [3, 5]
    ])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled[:, 1], 0)


def test_inverse_transform():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)
    X_original = scaler.inverse_transform(X_scaled)

    assert np.allclose(X_original, X)


def test_transform_before_fit():

    scaler = StandardScaler()

    X = np.array([[1, 2]])

    with pytest.raises(RuntimeError):
        scaler.transform(X)


def test_inverse_transform_before_fit():

    scaler = StandardScaler()

    X = np.array([[1, 2]])

    with pytest.raises(RuntimeError):
        scaler.inverse_transform(X)


def test_wrong_number_of_features():

    scaler = StandardScaler()

    scaler.fit(np.array([
        [1, 2],
        [3, 4]
    ]))

    with pytest.raises(ValueError):
        scaler.transform(np.array([[1, 2, 3]]))


def test_invalid_dimensions():

    scaler = StandardScaler()

    with pytest.raises(ValueError):
        scaler.fit(np.array([1, 2, 3]))


def test_empty_array():

    scaler = StandardScaler()

    with pytest.raises(ValueError):
        scaler.fit(np.empty((0, 2)))


def test_nan_values():

    scaler = StandardScaler()

    X = np.array([
        [1, 2],
        [3, np.nan]
    ])

    with pytest.raises(ValueError):
        scaler.fit(X)


def test_infinite_values():

    scaler = StandardScaler()

    X = np.array([
        [1, 2],
        [3, np.inf]
    ])

    with pytest.raises(ValueError):
        scaler.fit(X)


def test_without_mean():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler(with_mean=False)
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(
        X_scaled,
        X / np.std(X, axis=0)
    )


def test_without_std():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = StandardScaler(with_std=False)
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(
        X_scaled,
        X - np.mean(X, axis=0)
    )