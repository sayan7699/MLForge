import numpy as np

from algorithms.supervised.decision_tree import DecisionTreeRegressor


class GradientBoostingRegressor:

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3
    ):

        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")

        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0")

        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth

        self.estimators_ = []
        self.init_prediction_ = None
        self.train_score_ = []
        self.n_features_in_ = None

    def _validate_X_y(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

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

        return X, y

    def fit(self, X, y):

        X, y = self._validate_X_y(X, y)

        self.n_features_in_ = X.shape[1]

        # Step 1: Initialize predictions with target mean

        self.init_prediction_ = np.mean(y)

        predictions = np.full(
            len(y),
            self.init_prediction_
        )

        self.estimators_ = []
        self.train_score_ = []

        # Step 2: Sequentially train decision trees

        for _ in range(self.n_estimators):

            # Calculate residuals

            residuals = y - predictions

            # Train a decision tree on residuals

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth
            )

            tree.fit(X, residuals)

            # Predict residuals

            residual_predictions = tree.predict(X)

            # Update predictions

            predictions += (
                self.learning_rate * residual_predictions
            )

            self.estimators_.append(tree)

            # Calculate training MSE

            mse = np.mean((y - predictions) ** 2)

            self.train_score_.append(mse)

        return self

    def _validate_prediction_X(self, X):

        if self.init_prediction_ is None:
            raise RuntimeError("Model must be fitted before prediction")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Feature count does not match training data")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values")

        return X

    def predict(self, X):

        X = self._validate_prediction_X(X)

        predictions = np.full(
            len(X),
            self.init_prediction_
        )

        # Combine predictions from all trees

        for tree in self.estimators_:

            predictions += (
                self.learning_rate * tree.predict(X)
            )

        return predictions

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

    def get_params(self):

        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth
        }