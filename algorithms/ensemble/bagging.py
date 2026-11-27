import copy
import numpy as np
from collections import Counter


class BaseBagging:

    def __init__(
        self,
        estimator,
        n_estimators=10,
        max_samples=None,
        bootstrap=True,
        random_state=None
    ):

        if estimator is None:
            raise ValueError("An estimator must be provided")

        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")

        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be greater than 0")

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.estimators_ = []
        self.estimators_samples_ = []

    def _validate_X_y(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")

        if len(X) != len(y):
            raise ValueError("X and y must have equal sample counts")

        if len(X) == 0:
            raise ValueError("Dataset cannot be empty")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        return X, y

    def _get_sample_size(self, n_samples):

        if self.max_samples is None:
            return n_samples

        if isinstance(self.max_samples, float):

            if not 0 < self.max_samples <= 1:
                raise ValueError(
                    "Float max_samples must be between 0 and 1"
                )

            return max(1, int(self.max_samples * n_samples))

        if isinstance(self.max_samples, int):

            if self.max_samples < 1:
                raise ValueError("max_samples must be positive")

            return self.max_samples

        raise ValueError("max_samples must be an integer or float")

    def _bootstrap_sample(self, X, y, rng):

        n_samples = len(X)

        sample_size = self._get_sample_size(n_samples)

        if self.bootstrap:

            indices = rng.choice(
                n_samples,
                size=sample_size,
                replace=True
            )

        else:

            if sample_size > n_samples:
                raise ValueError(
                    "Without replacement, max_samples cannot exceed "
                    "the dataset size"
                )

            indices = rng.choice(
                n_samples,
                size=sample_size,
                replace=False
            )

        return X[indices], y[indices], indices

    def fit(self, X, y):

        X, y = self._validate_X_y(X, y)

        rng = np.random.default_rng(self.random_state)

        self.estimators_ = []
        self.estimators_samples_ = []

        for _ in range(self.n_estimators):

            X_sample, y_sample, indices = self._bootstrap_sample(
                X, y, rng
            )

            model = copy.deepcopy(self.estimator)

            model.fit(X_sample, y_sample)

            self.estimators_.append(model)

            self.estimators_samples_.append(indices)

        self.n_features_in_ = X.shape[1]

        return self

    def _validate_prediction_X(self, X):

        if not self.estimators_:
            raise RuntimeError("Model must be fitted before prediction")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match training data")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        return X

    def get_params(self):

        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "bootstrap": self.bootstrap,
            "random_state": self.random_state
        }


class BaggingClassifier(BaseBagging):

    def predict(self, X):

        X = self._validate_prediction_X(X)

        predictions = np.array([
            estimator.predict(X)
            for estimator in self.estimators_
        ])

        results = []

        for sample_predictions in predictions.T:

            counts = Counter(sample_predictions.tolist())

            results.append(
                max(counts, key=counts.get)
            )

        return np.asarray(results)

    def predict_proba(self, X):

        X = self._validate_prediction_X(X)

        if not all(
            hasattr(estimator, "predict_proba")
            for estimator in self.estimators_
        ):
            raise AttributeError(
                "All base estimators must implement predict_proba"
            )

        probabilities = np.array([
            estimator.predict_proba(X)
            for estimator in self.estimators_
        ])

        return np.mean(probabilities, axis=0)

    def score(self, X, y):

        y = np.asarray(y)

        predictions = self.predict(X)

        if y.ndim != 1 or len(y) != len(predictions):
            raise ValueError("Invalid target shape")

        return np.mean(predictions == y)


class BaggingRegressor(BaseBagging):

    def predict(self, X):

        X = self._validate_prediction_X(X)

        predictions = np.array([
            estimator.predict(X)
            for estimator in self.estimators_
        ])

        return np.mean(predictions, axis=0)

    def score(self, X, y):

        y = np.asarray(y, dtype=float)

        predictions = self.predict(X)

        if y.ndim != 1 or len(y) != len(predictions):
            raise ValueError("Invalid target shape")

        ss_res = np.sum((y - predictions) ** 2)

        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1 - (ss_res / ss_tot)