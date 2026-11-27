import numpy as np
import pytest

from algorithms.unsupervised.pca import PCA


def test_fit_transform_shape():

    X = np.random.default_rng(42).random((100, 5))

    model = PCA(n_components=2)

    X_transformed = model.fit_transform(X)

    assert X_transformed.shape == (100, 2)


def test_components_shape():

    X = np.random.default_rng(42).random((100, 5))

    model = PCA(n_components=2)

    model.fit(X)

    assert model.components_.shape == (2, 5)


def test_explained_variance():

    X = np.random.default_rng(42).random((100, 4))

    model = PCA(n_components=2)

    model.fit(X)

    assert len(model.explained_variance_) == 2


def test_explained_variance_ratio():

    X = np.random.default_rng(42).random((100, 4))

    model = PCA(n_components=2)

    model.fit(X)

    assert np.all(model.explained_variance_ratio_ >= 0)
    assert np.all(model.explained_variance_ratio_ <= 1)


def test_variance_ratio_sum():

    X = np.random.default_rng(42).random((100, 4))

    model = PCA()

    model.fit(X)

    assert np.isclose(
        np.sum(model.explained_variance_ratio_),
        1.0
    )


def test_inverse_transform_shape():

    X = np.random.default_rng(42).random((100, 5))

    model = PCA(n_components=2)

    transformed = model.fit_transform(X)

    reconstructed = model.inverse_transform(transformed)

    assert reconstructed.shape == X.shape


def test_inverse_transform_full_components():

    X = np.random.default_rng(42).random((100, 3))

    model = PCA(n_components=3)

    transformed = model.fit_transform(X)

    reconstructed = model.inverse_transform(transformed)

    assert np.allclose(reconstructed, X)


def test_fit_returns_self():

    X = np.random.default_rng(42).random((20, 3))

    model = PCA(n_components=2)

    assert model.fit(X) is model


def test_invalid_components():

    with pytest.raises(ValueError):

        PCA(n_components=0)


def test_too_many_components():

    X = np.random.default_rng(42).random((10, 3))

    model = PCA(n_components=4)

    with pytest.raises(ValueError):

        model.fit(X)


def test_invalid_dimensions():

    model = PCA()

    with pytest.raises(ValueError):

        model.fit(np.array([1, 2, 3]))


def test_non_finite_values():

    X = np.array([
        [1, 2],
        [3, np.nan]
    ])

    model = PCA()

    with pytest.raises(ValueError):

        model.fit(X)


def test_transform_before_fit():

    model = PCA(n_components=2)

    with pytest.raises(RuntimeError):

        model.transform(np.array([[1, 2]]))


def test_inverse_transform_before_fit():

    model = PCA(n_components=2)

    with pytest.raises(RuntimeError):

        model.inverse_transform(np.array([[1, 2]]))


def test_get_params():

    model = PCA(n_components=2)

    assert model.get_params()["n_components"] == 2