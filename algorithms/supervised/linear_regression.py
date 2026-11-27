import numpy as np


class LinearRegression:

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if y.ndim != 1:
            raise ValueError("Target y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0

        self.loss_history = []

        for _ in range(self.n_iterations):

            y_predicted = np.dot(X, self.weights) + self.bias

            error = y_predicted - y

            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

        return self

    def predict(self, X):

        if self.weights is None:
            raise ValueError("Model has not been trained. Call fit() first.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.shape[1] != len(self.weights):
            raise ValueError("Number of features does not match training data.")

        return np.dot(X, self.weights) + self.bias

    def mse(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError("Actual and predicted values must have the same shape.")

        return np.mean((y_true - y_pred) ** 2)

    def score(self, X, y):

        y = np.asarray(y, dtype=float)
        predictions = self.predict(X)

        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            raise ValueError("R² is undefined for a constant target.")

        return 1 - (ss_res / ss_tot)

    def get_params(self):

        return {
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
            "weights": self.weights,
            "bias": self.bias
        }