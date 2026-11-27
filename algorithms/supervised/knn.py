import numpy as np
from collections import Counter


class KNNClassifier:

    def __init__(self, k=3, metric="euclidean"):

        if k < 1:
            raise ValueError("k must be at least 1.")

        if metric not in ("euclidean", "manhattan"):
            raise ValueError("Metric must be euclidean or manhattan.")

        self.k = k
        self.metric = metric

        self.X_train = None
        self.y_train = None
        self.classes_ = None

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim != 1:
            raise ValueError("y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have equal samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if self.k > X.shape[0]:
            raise ValueError("k cannot exceed training sample count.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        if len(y) == 0:
            raise ValueError("Target cannot be empty.")

        self.X_train = X
        self.y_train = y
        self.classes_ = np.unique(y)

        return self

    def _calculate_distances(self, X):

        if self.metric == "euclidean":

            distances = np.sqrt(
                np.sum(
                    (self.X_train - X) ** 2,
                    axis=1
                )
            )

        else:

            distances = np.sum(
                np.abs(self.X_train - X),
                axis=1
            )

        return distances

    def _get_neighbors(self, X):

        distances = self._calculate_distances(X)

        indices = np.argsort(distances)[:self.k]

        return self.y_train[indices]

    def predict(self, X):

        if self.X_train is None:
            raise ValueError("Model has not been trained.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Feature count does not match training data.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        predictions = []

        for sample in X:

            neighbors = self._get_neighbors(sample)

            prediction = Counter(neighbors).most_common(1)[0][0]

            predictions.append(prediction)

        return np.asarray(predictions)

    def predict_proba(self, X):

        if self.X_train is None:
            raise ValueError("Model has not been trained.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Invalid input feature dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        probabilities = []

        for sample in X:

            neighbors = self._get_neighbors(sample)

            probabilities.append([
                np.mean(neighbors == label)
                for label in self.classes_
            ])

        return np.asarray(probabilities)

    def score(self, X, y):

        y = np.asarray(y)

        predictions = self.predict(X)

        if y.ndim != 1 or y.shape != predictions.shape:
            raise ValueError("Target shape does not match predictions.")

        return np.mean(predictions == y)


class KNNRegressor:

    def __init__(self, k=3, metric="euclidean"):

        if k < 1:
            raise ValueError("k must be at least 1.")

        if metric not in ("euclidean", "manhattan"):
            raise ValueError("Metric must be euclidean or manhattan.")

        self.k = k
        self.metric = metric

        self.X_train = None
        self.y_train = None

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim != 1:
            raise ValueError("y must be one-dimensional.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have equal samples.")

        if X.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if self.k > X.shape[0]:
            raise ValueError("k cannot exceed training sample count.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must contain finite values.")

        self.X_train = X
        self.y_train = y

        return self

    def _calculate_distances(self, X):

        if self.metric == "euclidean":

            return np.sqrt(
                np.sum((self.X_train - X) ** 2, axis=1)
            )

        return np.sum(
            np.abs(self.X_train - X),
            axis=1
        )

    def predict(self, X):

        if self.X_train is None:
            raise ValueError("Model has not been trained.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            if self.X_train.shape[1] == 1:
                X = X.reshape(-1, 1)
            else:
                X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.X_train.shape[1]:
            raise ValueError("Feature count does not match training data.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        predictions = []

        for sample in X:

            distances = self._calculate_distances(sample)

            indices = np.argsort(distances)[:self.k]

            prediction = np.mean(self.y_train[indices])

            predictions.append(prediction)

        return np.asarray(predictions)

    def mse(self, y_true, y_pred):

        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if y_true.shape != y_pred.shape:
            raise ValueError("Shapes must match.")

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