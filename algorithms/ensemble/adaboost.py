import numpy as np


class DecisionStump:

    def __init__(self):

        self.feature_index = None
        self.threshold = None
        self.polarity = 1
        self.alpha = 0.0

    def fit(self, X, y, sample_weights):

        n_samples, n_features = X.shape

        best_error = float("inf")

        for feature_index in range(n_features):

            thresholds = np.unique(X[:, feature_index])

            for threshold in thresholds:

                for polarity in [1, -1]:

                    predictions = np.ones(n_samples)

                    predictions[
                        polarity * X[:, feature_index] < polarity * threshold
                    ] = -1

                    error = np.sum(
                        sample_weights[predictions != y]
                    )

                    if error < best_error:

                        best_error = error
                        self.feature_index = feature_index
                        self.threshold = threshold
                        self.polarity = polarity

        return best_error

    def predict(self, X):

        X = np.asarray(X, dtype=float)

        predictions = np.ones(len(X))

        condition = (
            self.polarity
            * X[:, self.feature_index]
            < self.polarity * self.threshold
        )

        predictions[condition] = -1

        return predictions


class AdaBoostClassifier:

    def __init__(self, n_estimators=50):

        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")

        self.n_estimators = n_estimators

        self.estimators_ = []
        self.estimator_weights_ = []
        self.estimator_errors_ = []

        self.classes_ = None
        self.training_error_ = []

    def _validate_X_y(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if y.ndim != 1:
            raise ValueError("y must be a 1D array")

        if len(X) != len(y):
            raise ValueError("X and y must have equal sample counts")

        if len(X) == 0 or X.shape[1] == 0:
            raise ValueError("Dataset cannot be empty")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain finite values")

        classes = np.unique(y)

        if len(classes) != 2:
            raise ValueError("AdaBoostClassifier requires exactly 2 classes")

        return X, y, classes

    def fit(self, X, y):

        X, y, classes = self._validate_X_y(X, y)

        self.classes_ = classes

        # Convert classes to -1 and +1

        y_encoded = np.where(y == classes[0], -1, 1)

        n_samples = len(X)

        # Initialize equal sample weights

        sample_weights = np.full(
            n_samples,
            1.0 / n_samples
        )

        self.estimators_ = []
        self.estimator_weights_ = []
        self.estimator_errors_ = []
        self.training_error_ = []

        for _ in range(self.n_estimators):

            stump = DecisionStump()

            error = stump.fit(
                X,
                y_encoded,
                sample_weights
            )

            error = np.clip(error, 1e-12, 1 - 1e-12)

            # Stop if weak learner performs worse than random guessing

            if error >= 0.5:
                break

            # Calculate estimator weight

            alpha = 0.5 * np.log((1 - error) / error)

            stump.alpha = alpha

            predictions = stump.predict(X)

            # Update sample weights

            sample_weights *= np.exp(
                -alpha * y_encoded * predictions
            )

            sample_weights /= np.sum(sample_weights)

            self.estimators_.append(stump)
            self.estimator_weights_.append(alpha)
            self.estimator_errors_.append(error)

            # Track training error

            current_predictions = self._decision_function_encoded(X)

            training_predictions = np.where(
                current_predictions >= 0,
                1,
                -1
            )

            self.training_error_.append(
                np.mean(training_predictions != y_encoded)
            )

            # Stop if classification is perfect

            if error <= 1e-12:
                break

        if not self.estimators_:
            raise ValueError(
                "Unable to train a weak learner with error below 0.5"
            )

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

    def _decision_function_encoded(self, X):

        scores = np.zeros(len(X))

        for estimator, alpha in zip(
            self.estimators_,
            self.estimator_weights_
        ):

            scores += alpha * estimator.predict(X)

        return scores

    def decision_function(self, X):

        X = self._validate_prediction_X(X)

        return self._decision_function_encoded(X)

    def predict(self, X):

        scores = self.decision_function(X)

        predictions = np.where(
            scores >= 0,
            self.classes_[1],
            self.classes_[0]
        )

        return predictions

    def score(self, X, y):

        y = np.asarray(y)

        predictions = self.predict(X)

        if y.ndim != 1 or len(y) != len(predictions):
            raise ValueError("Invalid target shape")

        return np.mean(predictions == y)

    def get_params(self):

        return {
            "n_estimators": self.n_estimators
        }