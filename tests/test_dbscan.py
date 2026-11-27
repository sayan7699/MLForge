import numpy as np
import pytest

from algorithms.unsupervised.dbscan import DBSCAN


def test_dbscan_finds_two_clusters():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1],
        [5.0, 5.0],
        [5.1, 5.0],
        [5.0, 5.1]
    ])

    model = DBSCAN(eps=0.3, min_samples=2)

    model.fit(X)

    assert model.n_clusters_ == 2


def test_fit_predict():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1]
    ])

    model = DBSCAN(eps=0.3, min_samples=2)

    labels = model.fit_predict(X)

    assert labels.shape == (3,)


def test_noise_detection():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1],
        [10.0, 10.0]
    ])

    model = DBSCAN(eps=0.3, min_samples=2)

    model.fit(X)

    assert -1 in model.labels_


def test_no_noise_when_all_points_are_connected():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1]
    ])

    model = DBSCAN(eps=0.5, min_samples=2)

    model.fit(X)

    assert -1 not in model.labels_


def test_core_sample_indices():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1]
    ])

    model = DBSCAN(eps=0.5, min_samples=2)

    model.fit(X)

    assert len(model.core_sample_indices_) > 0


def test_components_shape():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.0, 1.1]
    ])

    model = DBSCAN(eps=0.5, min_samples=2)

    model.fit(X)

    assert model.components_.shape[1] == 2


def test_labels_shape():

    X = np.random.default_rng(42).random((20, 2))

    model = DBSCAN(eps=0.5, min_samples=2)

    model.fit(X)

    assert model.labels_.shape == (20,)


def test_invalid_eps():

    with pytest.raises(ValueError):

        DBSCAN(eps=0)


def test_invalid_min_samples():

    with pytest.raises(ValueError):

        DBSCAN(min_samples=0)


def test_empty_dataset():

    model = DBSCAN()

    with pytest.raises(ValueError):

        model.fit(np.array([]))


def test_invalid_dimensions():

    model = DBSCAN()

    with pytest.raises(ValueError):

        model.fit(np.array([1, 2, 3]))


def test_non_finite_values():

    X = np.array([
        [1.0, 2.0],
        [np.nan, 3.0]
    ])

    model = DBSCAN()

    with pytest.raises(ValueError):

        model.fit(X)


def test_get_params():

    model = DBSCAN(eps=0.7, min_samples=4)

    params = model.get_params()

    assert params["eps"] == 0.7
    assert params["min_samples"] == 4


def test_single_cluster():

    X = np.array([
        [1.0, 1.0],
        [1.1, 1.0],
        [1.2, 1.0],
        [1.3, 1.0]
    ])

    model = DBSCAN(eps=0.5, min_samples=2)

    model.fit(X)

    assert model.n_clusters_ == 1