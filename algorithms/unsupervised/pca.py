import numpy as np


class PCA:

    def __init__(self, n_components=None):

        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be at least 1")

        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.n_components_ = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[0] < 2:
            raise ValueError("At least two samples are required")

        if X.shape[1] < 1:
            raise ValueError("X must contain at least one feature")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")

        return X

    def fit(self, X):

        X = self._validate_X(X)

        n_samples, n_features = X.shape

        if self.n_components is not None:
            if self.n_components > min(n_samples, n_features):
                raise ValueError(
                    "n_components cannot exceed min(n_samples, n_features)"
                )

        self.mean_ = np.mean(X, axis=0)

        X_centered = X - self.mean_

        covariance_matrix = np.cov(
            X_centered,
            rowvar=False
        )

        covariance_matrix = np.atleast_2d(covariance_matrix)

        eigenvalues, eigenvectors = np.linalg.eigh(
            covariance_matrix
        )

        sorted_indices = np.argsort(eigenvalues)[::-1]

        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        eigenvalues = np.maximum(eigenvalues, 0)

        if self.n_components is None:
            n_components = min(n_samples, n_features)
        else:
            n_components = self.n_components

        self.components_ = eigenvectors[:, :n_components].T

        self.explained_variance_ = eigenvalues[:n_components]

        total_variance = np.sum(eigenvalues)

        if total_variance > 0:
            self.explained_variance_ratio_ = (
                self.explained_variance_ / total_variance
            )
        else:
            self.explained_variance_ratio_ = np.zeros(n_components)

        self.n_components_ = n_components

        return self

    def transform(self, X):

        if self.components_ is None:
            raise RuntimeError("PCA must be fitted before transform")

        X = self._validate_X(X)

        if X.shape[1] != len(self.mean_):
            raise ValueError("Feature count does not match fitted data")

        X_centered = X - self.mean_

        return np.dot(X_centered, self.components_.T)

    def fit_transform(self, X):

        self.fit(X)

        return self.transform(X)

    def inverse_transform(self, X_transformed):

        if self.components_ is None:
            raise RuntimeError("PCA must be fitted before inverse_transform")

        X_transformed = np.asarray(X_transformed, dtype=float)

        if X_transformed.ndim != 2:
            raise ValueError("Input must be a 2D array")

        if X_transformed.shape[1] != self.n_components_:
            raise ValueError("Transformed feature count does not match PCA")

        return np.dot(
            X_transformed,
            self.components_
        ) + self.mean_

    def get_params(self):

        return {
            "n_components": self.n_components
        }