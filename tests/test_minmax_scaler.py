import numpy as np
import pytest

from algorithms.preprocessing.minmax_scaler import MinMaxScaler


def test_default_scaling():

    X = np.array([
        [10],
        [20],
        [30],
        [40],
        [50]
    ])

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    expected = np.array([
        [0.00],
        [0.25],
        [0.50],
        [0.75],
        [1.00]
    ])

    assert np.allclose(X_scaled, expected)


def test_multiple_features():

    X = np.array([
        [10, 100],
        [20, 200],
        [30, 300]
    ])

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(
        np.min(X_scaled, axis=0),
        [0, 0]
    )

    assert np.allclose(
        np.max(X_scaled, axis=0),
        [1, 1]
    )


def test_custom_feature_range():

    X = np.array([
        [10],
        [20],
        [30]
    ])

    scaler = MinMaxScaler(feature_range=(-1, 1))

    X_scaled = scaler.fit_transform(X)

    expected = np.array([
        [-1],
        [0],
        [1]
    ])

    assert np.allclose(X_scaled, expected)


def test_constant_feature():

    X = np.array([
        [5],
        [5],
        [5]
    ])

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.allclose(X_scaled, 0)


def test_inverse_transform():

    X = np.array([
        [10, 100],
        [20, 200],
        [30, 300]
    ])

    scaler = MinMaxScaler()

    X_scaled = scaler.fit_transform(X)
    X_original = scaler.inverse_transform(X_scaled)

    assert np.allclose(X_original, X)


def test_fit_calculates_minimum():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = MinMaxScaler()
    scaler.fit(X)

    assert np.allclose(scaler.data_min_, [1, 10])


def test_fit_calculates_maximum():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = MinMaxScaler()
    scaler.fit(X)

    assert np.allclose(scaler.data_max_, [3, 30])


def test_fit_calculates_range():

    X = np.array([
        [1, 10],
        [2, 20],
        [3, 30]
    ])

    scaler = MinMaxScaler()
    scaler.fit(X)

    assert np.allclose(scaler.data_range_, [2, 20])


def test_transform_before_fit():

    scaler = MinMaxScaler()

    with pytest.raises(RuntimeError):
        scaler.transform(np.array([[1, 2]]))


def test_wrong_feature_count():

    scaler = MinMaxScaler()

    scaler.fit(np.array([
        [1, 2],
        [3, 4]
    ]))

    with pytest.raises(ValueError):
        scaler.transform(np.array([[1, 2, 3]]))


def test_invalid_dimensions():

    scaler = MinMaxScaler()

    with pytest.raises(ValueError):
        scaler.fit(np.array([1, 2, 3]))


def test_empty_input():

    scaler = MinMaxScaler()

    with pytest.raises(ValueError):
        scaler.fit(np.empty((0, 2)))


def test_nan_input():

    scaler = MinMaxScaler()

    X = np.array([
        [1, 2],
        [3, np.nan]
    ])

    with pytest.raises(ValueError):
        scaler.fit(X)


def test_infinite_input():

    scaler = MinMaxScaler()

    X = np.array([
        [1, 2],
        [3, np.inf]
    ])

    with pytest.raises(ValueError):
        scaler.fit(X)


def test_invalid_feature_range():

    with pytest.raises(ValueError):
        MinMaxScaler(feature_range=(1, 1))

    with pytest.raises(ValueError):
        MinMaxScaler(feature_range=(2, 1))

    with pytest.raises(ValueError):
        MinMaxScaler(feature_range=(0, np.inf))


def test_feature_range_outside_zero_one():

    X = np.array([
        [10],
        [20],
        [30]
    ])

    scaler = MinMaxScaler(feature_range=(2, 5))

    X_scaled = scaler.fit_transform(X)

    assert np.isclose(np.min(X_scaled), 2)
    assert np.isclose(np.max(X_scaled), 5)


def test_get_params():

    scaler = MinMaxScaler(feature_range=(-1, 1))

    params = scaler.get_params()

    assert params["feature_range"] == (-1, 1)