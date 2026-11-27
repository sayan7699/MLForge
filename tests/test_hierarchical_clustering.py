import numpy as np
import pytest

from algorithms.unsupervised.hierarchical_clustering import (
    AgglomerativeClustering
)


def create_dataset():

    return np.array([
        [1, 1],
        [1, 2],
        [2, 1],
        [8, 8],
        [8, 9],
        [9, 8]
    ])


def test_single_linkage():

    X = create_dataset()

    model = AgglomerativeClustering(
        n_clusters=2,
        linkage="single"
    )

    model.fit(X)

    assert len(np.unique(model.labels_)) == 2


def test_complete_linkage():

    X = create_dataset()

    model = AgglomerativeClustering(
        n_clusters=2,
        linkage="complete"
    )

    model.fit(X)

    assert len(np.unique(model.labels_)) == 2


def test_average_linkage():

    X = create_dataset()

    model = AgglomerativeClustering(
        n_clusters=2,
        linkage="average"
    )

    model.fit(X)

    assert len(np.unique(model.labels_)) == 2


def test_fit_predict():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=2)

    labels = model.fit_predict(X)

    assert labels.shape == (6,)


def test_cluster_labels_shape():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=3)

    model.fit(X)

    assert model.labels_.shape == (6,)


def test_children_shape():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=2)

    model.fit(X)

    assert model.children_.shape == (4, 2)


def test_distances_shape():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=2)

    model.fit(X)

    assert model.distances_.shape == (4,)


def test_distance_matrix():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=2)

    model.fit(X)

    assert model.distance_matrix_.shape == (6, 6)

    assert np.allclose(
        model.distance_matrix_,
        model.distance_matrix_.T
    )


def test_single_cluster():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=1)

    model.fit(X)

    assert len(np.unique(model.labels_)) == 1


def test_each_point_its_own_cluster():

    X = create_dataset()

    model = AgglomerativeClustering(n_clusters=6)

    model.fit(X)

    assert len(np.unique(model.labels_)) == 6


def test_invalid_linkage():

    with pytest.raises(ValueError):
        AgglomerativeClustering(linkage="invalid")


def test_invalid_clusters():

    with pytest.raises(ValueError):
        AgglomerativeClustering(n_clusters=0)


def test_more_clusters_than_samples():

    X = np.array([[1, 2], [3, 4]])

    model = AgglomerativeClustering(n_clusters=3)

    with pytest.raises(ValueError):
        model.fit(X)


def test_non_finite_data():

    X = np.array([
        [1, 2],
        [np.nan, 3],
        [4, 5]
    ])

    model = AgglomerativeClustering(n_clusters=2)

    with pytest.raises(ValueError):
        model.fit(X)