import numpy as np


class LogisticRegression:

    def __init__(
        self,
        learning_rate=0.01,
        n_iterations=1000,
        threshold=0.5
    ):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if n_iterations <= 0:
            raise ValueError("Number of iterations must be positive.")

        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.threshold = threshold

        self.weights = None
        self.bias = None
        self.loss_history = []

    @staticmethod
    def sigmoid(z):
        z = np.asarray(z, dtype=float)

        # Numerical stability
        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return X

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            raise ValueError("Target y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Target values must be either 0 or 1.")

        if len(np.unique(y)) < 2:
            raise ValueError("Training data must contain both classes.")

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):

            # Forward propagation
            linear_output = np.dot(X, self.weights) + self.bias

            y_predicted = self.sigmoid(linear_output)

            # Binary cross-entropy loss
            epsilon = 1e-15

            probabilities = np.clip(
                y_predicted,
                epsilon,
                1 - epsilon
            )

            loss = -np.mean(
                y * np.log(probabilities)
                + (1 - y) * np.log(1 - probabilities)
            )

            self.loss_history.append(loss)

            # Gradient calculation
            dw = np.dot(X.T, y_predicted - y) / n_samples

            db = np.sum(y_predicted - y) / n_samples

            # Parameter updates
            self.weights -= self.learning_rate * dw

            self.bias -= self.learning_rate * db

        return self

    def predict_proba(self, X):

        if self.weights is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != len(self.weights):
            raise ValueError("Number of features does not match training data.")

        linear_output = np.dot(X, self.weights) + self.bias

        return self.sigmoid(linear_output)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return (probabilities >= self.threshold).astype(int)

    def score(self, X, y):

        y = np.asarray(y)

        predictions = self.predict(X)

        if y.ndim != 1 or y.shape != predictions.shape:
            raise ValueError("Actual and predicted labels must have matching shapes.")

        return np.mean(predictions == y)

    def get_params(self):

        return {
            "learning_rate": self.learning_rate,
            "n_iterations": self.n_iterations,
            "threshold": self.threshold,
            "weights": self.weights,
            "bias": self.bias
        }