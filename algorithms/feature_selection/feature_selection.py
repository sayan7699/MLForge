import numpy as np


def _validate_X(X):
    """Validate a numerical feature matrix."""

    X = np.asarray(X, dtype=float)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X cannot be empty.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values.")

    return X


def _validate_fitted_features(X, n_features):
    """Validate feature count during transformation."""

    X = _validate_X(X)

    if X.shape[1] != n_features:
        raise ValueError(
            "Number of features does not match fitted data."
        )

    return X


# ==================================================
# 1. VARIANCE THRESHOLD
# ==================================================

class VarianceThreshold:
    """
    Remove features whose variance is not greater
    than the specified threshold.
    """

    def __init__(self, threshold=0.0):

        if not isinstance(threshold, (int, float, np.integer, np.floating)):
            raise ValueError("Threshold must be numeric.")

        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Threshold must be finite and non-negative.")

        self.threshold = float(threshold)

        self.variances_ = None
        self.support_ = None
        self.n_features_in_ = None
        self.is_fitted = False

    def fit(self, X):

        X = _validate_X(X)

        self.n_features_in_ = X.shape[1]

        self.variances_ = np.var(X, axis=0)

        self.support_ = self.variances_ > self.threshold

        if not np.any(self.support_):
            raise ValueError(
                "No features meet the variance threshold."
            )

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        X = _validate_fitted_features(
            X,
            self.n_features_in_
        )

        return X[:, self.support_]

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def get_support(self, indices=False):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        if indices:
            return np.flatnonzero(self.support_)

        return self.support_.copy()

    def get_params(self):

        return {
            "threshold": self.threshold
        }


# ==================================================
# 2. CORRELATION SELECTOR
# ==================================================

class CorrelationSelector:
    """
    Remove highly correlated features.

    Features are examined from left to right.
    When a feature is highly correlated with an
    already retained feature, it is removed.
    """

    def __init__(self, threshold=0.95):

        if not isinstance(threshold, (int, float, np.integer, np.floating)):
            raise ValueError("Threshold must be numeric.")

        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = float(threshold)

        self.correlation_matrix_ = None
        self.support_ = None
        self.n_features_in_ = None
        self.is_fitted = False

    def fit(self, X):

        X = _validate_X(X)

        self.n_features_in_ = X.shape[1]

        if X.shape[1] < 2:
            self.correlation_matrix_ = np.eye(X.shape[1])
            self.support_ = np.ones(X.shape[1], dtype=bool)
            self.is_fitted = True
            return self

        with np.errstate(divide="ignore", invalid="ignore"):
            self.correlation_matrix_ = np.corrcoef(X, rowvar=False)

        self.correlation_matrix_ = np.nan_to_num(
            self.correlation_matrix_,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Constant columns can produce NaN correlations.
        self.correlation_matrix_ = np.nan_to_num(
            self.correlation_matrix_,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        support = np.ones(
            self.n_features_in_,
            dtype=bool
        )

        for i in range(self.n_features_in_):

            if not support[i]:
                continue

            for j in range(i + 1, self.n_features_in_):

                if not support[j]:
                    continue

                correlation = abs(
                    self.correlation_matrix_[i, j]
                )

                if correlation > self.threshold:
                    support[j] = False

        if not np.any(support):
            raise ValueError("No features were retained.")

        self.support_ = support
        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        X = _validate_fitted_features(
            X,
            self.n_features_in_
        )

        return X[:, self.support_]

    def fit_transform(self, X):

        return self.fit(X).transform(X)

    def get_support(self, indices=False):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        if indices:
            return np.flatnonzero(self.support_)

        return self.support_.copy()

    def get_params(self):

        return {
            "threshold": self.threshold
        }


# ==================================================
# 3. STATISTICAL FEATURE SCORES
# ==================================================

def f_classif(X, y):
    """
    Calculate ANOVA F-statistics for classification.

    Measures how strongly each numerical feature
    differs across target classes.
    """

    X = _validate_X(X)
    y = np.asarray(y)

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if len(y) != X.shape[0]:
        raise ValueError("X and y have different sample counts.")

    if len(y) == 0:
        raise ValueError("y cannot be empty.")

    if any(value is None for value in y):
        raise ValueError("y contains missing values.")

    try:
        if np.issubdtype(y.dtype, np.number):
            if not np.all(np.isfinite(y)):
                raise ValueError("y contains NaN or infinite values.")
    except TypeError:
        raise ValueError("Invalid target values.")

    classes = np.unique(y)

    n_samples = X.shape[0]
    n_classes = len(classes)

    if n_classes < 2:
        raise ValueError("Classification requires at least two classes.")

    if n_samples <= n_classes:
        raise ValueError("Insufficient samples for ANOVA F-statistics.")

    overall_mean = np.mean(X, axis=0)

    between_group_ss = np.zeros(X.shape[1])
    within_group_ss = np.zeros(X.shape[1])

    for label in classes:

        group = X[y == label]

        group_mean = np.mean(group, axis=0)

        between_group_ss += (
            len(group) *
            (group_mean - overall_mean) ** 2
        )

        within_group_ss += np.sum(
            (group - group_mean) ** 2,
            axis=0
        )

    between_df = n_classes - 1
    within_df = n_samples - n_classes

    between_ms = between_group_ss / between_df
    within_ms = within_group_ss / within_df

    scores = np.zeros(X.shape[1])

    valid = within_ms > 0

    scores[valid] = (
        between_ms[valid] / within_ms[valid]
    )

    scores[(within_ms == 0) & (between_ms > 0)] = np.inf

    return scores


def f_regression(X, y):
    """
    Calculate univariate regression F-statistics.

    Uses the squared Pearson correlation between
    each feature and the numerical target.

    F = (r² / (1-r²)) * (n-2)
    """

    X = _validate_X(X)

    y = np.asarray(y, dtype=float)

    if y.ndim != 1:
        raise ValueError("y must be a 1D array.")

    if len(y) != X.shape[0]:
        raise ValueError("X and y have different sample counts.")

    if len(y) < 3:
        raise ValueError("At least three samples are required.")

    if not np.all(np.isfinite(y)):
        raise ValueError("y contains NaN or infinite values.")

    y_centered = y - np.mean(y)

    y_norm = np.linalg.norm(y_centered)

    scores = np.zeros(X.shape[1])

    if y_norm == 0:
        return scores

    X_centered = X - np.mean(X, axis=0)

    X_norm = np.linalg.norm(X_centered, axis=0)

    valid = X_norm > 0

    correlations = np.zeros(X.shape[1])

    correlations[valid] = (
        X_centered[:, valid].T @ y_centered
    ) / (
        X_norm[valid] * y_norm
    )

    correlations = np.clip(
        correlations,
        -1.0,
        1.0
    )

    r_squared = correlations ** 2

    perfect = np.isclose(
        r_squared,
        1.0,
        rtol=1e-12,
        atol=1e-12
    )

    valid_scores = ~perfect

    scores[valid_scores] = (
        r_squared[valid_scores] /
        (1 - r_squared[valid_scores])
    ) * (len(y) - 2)

    scores[perfect] = np.inf

    return scores


# ==================================================
# 4. SELECT K BEST
# ==================================================

class SelectKBest:
    """
    Select the K highest-scoring features.

    Supported score functions:
        - f_classif
        - f_regression
    """

    SCORE_FUNCTIONS = {
        "f_classif": f_classif,
        "f_regression": f_regression
    }

    def __init__(self, k=10, score_func="f_classif"):

        if score_func not in self.SCORE_FUNCTIONS:
            raise ValueError(
                "score_func must be f_classif or f_regression."
            )

        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
            raise ValueError("k must be an integer.")

        if k < 1:
            raise ValueError("k must be at least 1.")

        self.k = k
        self.score_func = score_func

        self.scores_ = None
        self.support_ = None
        self.n_features_in_ = None
        self.is_fitted = False

    def fit(self, X, y):

        X = _validate_X(X)

        if self.k > X.shape[1]:
            raise ValueError(
                "k cannot exceed the number of input features."
            )

        self.n_features_in_ = X.shape[1]

        scoring_function = self.SCORE_FUNCTIONS[
            self.score_func
        ]

        self.scores_ = scoring_function(X, y)

        # Stable sorting ensures deterministic tie handling.
        ranked_indices = np.argsort(
            -self.scores_,
            kind="stable"
        )

        selected_indices = np.sort(
            ranked_indices[:self.k]
        )

        self.support_ = np.zeros(
            self.n_features_in_,
            dtype=bool
        )

        self.support_[selected_indices] = True

        self.is_fitted = True

        return self

    def transform(self, X):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        X = _validate_fitted_features(
            X,
            self.n_features_in_
        )

        return X[:, self.support_]

    def fit_transform(self, X, y):

        return self.fit(X, y).transform(X)

    def get_support(self, indices=False):

        if not self.is_fitted:
            raise RuntimeError("Selector must be fitted first.")

        if indices:
            return np.flatnonzero(self.support_)

        return self.support_.copy()

    def get_params(self):

        return {
            "k": self.k,
            "score_func": self.score_func
        }