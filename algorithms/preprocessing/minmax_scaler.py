import numpy as np


class MinMaxScaler:
    """
    Transform features by scaling each feature
    to a specified range.

    Default range: [0, 1]
    """

    def __init__(self, feature_range=(0, 1)):

        if not isinstance(feature_range, (tuple, list)):
            raise ValueError("feature_range must be a tuple or list.")

        if len(feature_range) != 2:
            raise ValueError("feature_range must contain exactly two values.")

        self.feature_range = tuple(feature_range)

        self.data_min_ = None
        self.data_max_ = None
        self.data_range_ = None

        self.scale_ = None
        self.min_ = None

        self.n_features_in_ = None
        self.n_samples_seen_ = None

        self.is_fitted = False

        lower, upper = self.feature_range

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("Feature range must contain finite values.")

        if lower >= upper:
            raise ValueError("Minimum range must be smaller than maximum range.")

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

        self.data_min_ = np.min(X, axis=0)
        self.data_max_ = np.max(X, axis=0)

        self.data_range_ = self.data_max_ - self.data_min_

        lower, upper = self.feature_range

        # Avoid division by zero for constant features
        safe_range = self.data_range_.copy()
        safe_range[safe_range == 0] = 1.0

        self.scale_ = (upper - lower) / safe_range

        self.min_ = lower - self.data_min_ * self.scale_

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before transformation.")

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fitted data.")

        return X * self.scale_ + self.min_

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def inverse_transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before inverse transformation.")

        X = self._validate_input(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Number of features does not match fitted data.")

        return (X - self.min_) / self.scale_

    def get_params(self):

        return {
            "feature_range": self.feature_range
        }