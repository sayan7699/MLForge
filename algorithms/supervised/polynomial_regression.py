import numpy as np


class PolynomialRegression:

    def __init__(
        self,
        degree=2,
        learning_rate=0.01,
        n_iterations=2000
    ):

        if degree < 1:
            raise ValueError("Degree must be at least 1.")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if n_iterations <= 0:
            raise ValueError("Iterations must be positive.")

        self.degree = degree
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        self.weights = None
        self.bias = None

        self.feature_mean = None
        self.feature_std = None

        self.loss_history = []

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2 or X.shape[1] != 1:
            raise ValueError(
                "PolynomialRegression currently supports one input feature."
            )

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return X

    def _polynomial_features(self, X):

        return np.hstack([
            X ** power
            for power in range(1, self.degree + 1)
        ])

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            raise ValueError("Target y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must contain the same number of samples."
            )

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        # Generate polynomial features
        X_poly = self._polynomial_features(X)

        # Standardize polynomial features
        self.feature_mean = np.mean(X_poly, axis=0)
        self.feature_std = np.std(X_poly, axis=0)

        self.feature_std[self.feature_std == 0] = 1.0

        X_scaled = (
            X_poly - self.feature_mean
        ) / self.feature_std

        n_samples, n_features = X_scaled.shape

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        self.loss_history = []

        # Gradient descent
        for _ in range(self.n_iterations):

            predictions = (
                np.dot(X_scaled, self.weights) + self.bias
            )

            error = predictions - y

            dw = (
                2 / n_samples
            ) * np.dot(X_scaled.T, error)

            db = (
                2 / n_samples
            ) * np.sum(error)

            self.weights -= self.learning_rate * dw

            self.bias -= self.learning_rate * db

            loss = np.mean(error ** 2)

            self.loss_history.append(loss)

        return self

    def predict(self, X):

        if self.weights is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        X_poly = self._polynomial_features(X)

        X_scaled = (
            X_poly - self.feature_mean
        ) / self.feature_std

        return np.dot(X_scaled, self.weights) + self.bias

    def mse(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                "Actual and predicted values must have matching shapes."
            )

        return np.mean((y_true - y_pred) ** 2)

    def score(self, X, y):

        y = np.asarray(y, dtype=float)

        predictions = self.predict(X)

        if y.shape != predictions.shape:
            raise ValueError("Target shape does not match predictions.")

        ss_res = np.sum((y - predictions) ** 2)

        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            raise ValueError("R² is undefined for a constant target.")

        return 1 - (ss_res / ss_tot)

    def get_params(self):

        return {
            "degree": self.degree,
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
            "weights": self.weights,
            "bias": self.bias
        }