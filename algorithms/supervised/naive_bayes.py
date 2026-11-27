import numpy as np


class GaussianNB:

    def __init__(self, var_smoothing=1e-9):

        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative.")

        self.var_smoothing = var_smoothing
        self.classes = None
        self.class_prior = None
        self.theta = None
        self.var = None
        self.n_features = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        return X

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target dimensions or sample count.")

        if len(y) == 0:
            raise ValueError("y cannot be empty.")

        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        n_classes = len(self.classes)

        self.theta = np.zeros((n_classes, self.n_features))
        self.var = np.zeros((n_classes, self.n_features))
        self.class_prior = np.zeros(n_classes)

        epsilon = self.var_smoothing * np.var(X)

        for index, class_value in enumerate(self.classes):

            X_class = X[y == class_value]

            self.theta[index] = np.mean(X_class, axis=0)

            self.var[index] = np.var(X_class, axis=0) + epsilon

            self.class_prior[index] = len(X_class) / len(X)

        return self

    def _joint_log_likelihood(self, X):

        if self.classes is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features:
            raise ValueError("Feature count does not match training data.")

        joint_log_likelihood = []

        for index in range(len(self.classes)):

            mean = self.theta[index]
            variance = self.var[index]

            log_prior = np.log(self.class_prior[index])

            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * variance)
                +
                ((X - mean) ** 2) / variance,
                axis=1
            )

            joint_log_likelihood.append(
                log_prior + log_likelihood
            )

        return np.array(joint_log_likelihood).T

    def predict(self, X):

        likelihood = self._joint_log_likelihood(X)

        indices = np.argmax(likelihood, axis=1)

        return self.classes[indices]

    def predict_proba(self, X):

        log_probabilities = self._joint_log_likelihood(X)

        max_log = np.max(log_probabilities, axis=1, keepdims=True)

        probabilities = np.exp(log_probabilities - max_log)

        return probabilities / np.sum(
            probabilities,
            axis=1,
            keepdims=True
        )

    def score(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == np.asarray(y))


class MultinomialNB:

    def __init__(self, alpha=1.0):

        if alpha <= 0:
            raise ValueError("alpha must be greater than zero.")

        self.alpha = alpha

        self.classes = None
        self.class_count = None
        self.feature_count = None
        self.feature_log_prob = None
        self.class_log_prior = None
        self.n_features = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        if np.any(X < 0):
            raise ValueError("MultinomialNB requires non-negative features.")

        return X

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target dimensions or sample count.")

        if len(y) == 0:
            raise ValueError("y cannot be empty.")

        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        n_classes = len(self.classes)

        self.class_count = np.zeros(n_classes)
        self.feature_count = np.zeros(
            (n_classes, self.n_features)
        )

        for index, class_value in enumerate(self.classes):

            X_class = X[y == class_value]

            self.class_count[index] = len(X_class)

            self.feature_count[index] = np.sum(
                X_class,
                axis=0
            )

        smoothed_feature_count = self.feature_count + self.alpha

        self.feature_log_prob = np.log(
            smoothed_feature_count
            /
            smoothed_feature_count.sum(axis=1, keepdims=True)
        )

        self.class_log_prior = np.log(
            self.class_count / len(X)
        )

        return self

    def _joint_log_likelihood(self, X):

        if self.classes is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features:
            raise ValueError("Feature count does not match training data.")

        return (
            X @ self.feature_log_prob.T
            +
            self.class_log_prior
        )

    def predict(self, X):

        likelihood = self._joint_log_likelihood(X)

        indices = np.argmax(likelihood, axis=1)

        return self.classes[indices]

    def predict_proba(self, X):

        log_probabilities = self._joint_log_likelihood(X)

        max_log = np.max(log_probabilities, axis=1, keepdims=True)

        probabilities = np.exp(log_probabilities - max_log)

        return probabilities / np.sum(
            probabilities,
            axis=1,
            keepdims=True
        )

    def score(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == np.asarray(y))