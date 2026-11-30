import numpy as np


class StandardScaler:
    """
    Standardizes features by removing the mean and scaling
    to unit variance.

    Formula:

        X_scaled = (X - mean) / standard_deviation
    """

    def __init__(self, with_mean=True, with_std=True):

        self.with_mean = with_mean
        self.with_std = with_std

        self.mean_ = None
        self.var_ = None
        self.scale_ = None

        self.n_features_in_ = None
        self.n_samples_seen_ = None

        self.is_fitted = False

    def _validate_input(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("Input cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Input contains NaN or infinite values.")

        return X

    def fit(self, X):

        X = self._validate_input(X)

        self.n_features_in_ = X.shape[1]
        self.n_samples_seen_ = X.shape[0]

        # Calculate feature-wise mean and variance
        self.mean_ = np.mean(X, axis=0)
        self.var_ = np.var(X, axis=0)

        # Standard deviation
        self.scale_ = np.sqrt(self.var_)

        # Avoid division by zero for constant features
        self.scale_[self.scale_ == 0] = 1.0

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before transformation.")

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fitted data.")

        X_transformed = X.copy()

        if self.with_mean:
            X_transformed -= self.mean_

        if self.with_std:
            X_transformed /= self.scale_

        return X_transformed

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def inverse_transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before inverse transformation.")

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fitted data.")

        X_original = X.copy()

        if self.with_std:
            X_original *= self.scale_

        if self.with_mean:
            X_original += self.mean_

        return X_original

    def get_params(self):

        return {
            "with_mean": self.with_mean,
            "with_std": self.with_std,
        }