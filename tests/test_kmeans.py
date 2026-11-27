import numpy as np
import pytest

from algorithms.unsupervised.kmeans import KMeans


def test_kmeans_training():

    X = np.array([
        [1, 2],
        [1, 3],
        [2, 2],
        [8, 8],
        [8, 9],
        [9, 8]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    model.fit(X)

    assert model.cluster_centers_.shape == (2, 2)
    assert model.labels_.shape == (6,)


def test_kmeans_prediction():

    X = np.array([
        [1, 2],
        [1, 3],
        [8, 8],
        [9, 8]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    model.fit(X)

    predictions = model.predict(X)

    assert predictions.shape == (4,)


def test_kmeans_fit_predict():

    X = np.array([
        [1, 2],
        [2, 2],
        [8, 8],
        [9, 9]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    labels = model.fit_predict(X)

    assert labels.shape == (4,)
    assert model.labels_ is not None


def test_kmeans_inertia():

    X = np.array([
        [1, 1],
        [1, 2],
        [8, 8],
        [8, 9]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    model.fit(X)

    assert model.inertia_ >= 0


def test_kmeans_kmeans_plus_plus():

    X = np.random.default_rng(42).normal(
        size=(30, 2)
    )

    model = KMeans(
        n_clusters=3,
        init="kmeans++",
        random_state=42
    )

    model.fit(X)

    assert model.cluster_centers_.shape == (3, 2)


def test_kmeans_random_initialization():

    X = np.random.default_rng(42).normal(
        size=(30, 2)
    )

    model = KMeans(
        n_clusters=3,
        init="random",
        random_state=42
    )

    model.fit(X)

    assert model.cluster_centers_.shape == (3, 2)


def test_kmeans_reproducibility():

    X = np.random.default_rng(42).normal(
        size=(30, 2)
    )

    model1 = KMeans(
        n_clusters=3,
        random_state=42
    )

    model2 = KMeans(
        n_clusters=3,
        random_state=42
    )

    model1.fit(X)
    model2.fit(X)

    assert np.allclose(
        model1.cluster_centers_,
        model2.cluster_centers_
    )


def test_kmeans_transform():

    X = np.array([
        [1, 2],
        [2, 3],
        [8, 8],
        [9, 9]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    model.fit(X)

    distances = model.transform(X)

    assert distances.shape == (4, 2)
    assert np.all(distances >= 0)


def test_kmeans_untrained_prediction():

    model = KMeans(n_clusters=2)

    with pytest.raises(ValueError):
        model.predict([[1, 2]])


def test_kmeans_invalid_clusters():

    with pytest.raises(ValueError):
        KMeans(n_clusters=0)


def test_kmeans_more_clusters_than_samples():

    X = np.array([
        [1, 2],
        [3, 4]
    ])

    model = KMeans(n_clusters=3)

    with pytest.raises(ValueError):
        model.fit(X)


def test_kmeans_invalid_initialization():

    with pytest.raises(ValueError):
        KMeans(init="invalid")


def test_kmeans_multiple_features():

    X = np.array([
        [1, 2, 3],
        [2, 3, 4],
        [8, 8, 8],
        [9, 9, 9]
    ])

    model = KMeans(
        n_clusters=2,
        random_state=42
    )

    model.fit(X)

    assert model.cluster_centers_.shape == (2, 3)


def test_kmeans_non_finite_data():

    X = np.array([
        [1, 2],
        [np.nan, 3],
        [8, 9]
    ])

    model = KMeans(n_clusters=2)

    with pytest.raises(ValueError):
        model.fit(X)