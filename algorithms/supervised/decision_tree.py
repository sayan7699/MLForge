import numpy as np
from dataclasses import dataclass


@dataclass
class TreeNode:
    value: object
    feature_index: int = None
    threshold: float = None
    left: object = None
    right: object = None
    class_probs: object = None

    @property
    def is_leaf(self):
        return self.feature_index is None


class BaseDecisionTree:

    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1
    ):

        if max_depth is not None and (
            not isinstance(max_depth, int) or max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None.")

        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.root = None
        self.n_features = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return X

    def _impurity(self, y):
        raise NotImplementedError

    def _leaf_value(self, y):
        raise NotImplementedError

    def _is_pure(self, y):
        return False

    def _create_leaf(self, y):

        return TreeNode(
            value=self._leaf_value(y)
        )

    def _best_split(self, X, y):

        n_samples, n_features = X.shape

        parent_impurity = self._impurity(y)

        best_gain = 0.0
        best_feature = None
        best_threshold = None

        for feature in range(n_features):

            values = np.unique(X[:, feature])

            if len(values) < 2:
                continue

            thresholds = (
                values[:-1] + values[1:]
            ) / 2

            for threshold in thresholds:

                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)

                if (
                    n_left < self.min_samples_leaf
                    or n_right < self.min_samples_leaf
                ):
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                weighted_impurity = (
                    (n_left / n_samples) * self._impurity(y_left)
                    +
                    (n_right / n_samples) * self._impurity(y_right)
                )

                gain = parent_impurity - weighted_impurity

                if gain > best_gain:

                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    def _build_tree(self, X, y, depth):

        if (
            self._is_pure(y)
            or len(y) < self.min_samples_split
            or (
                self.max_depth is not None
                and depth >= self.max_depth
            )
        ):
            return self._create_leaf(y)

        feature, threshold, gain = self._best_split(X, y)

        if feature is None or gain <= 1e-12:
            return self._create_leaf(y)

        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        left_child = self._build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1
        )

        right_child = self._build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1
        )

        return TreeNode(
            value=None,
            feature_index=feature,
            threshold=threshold,
            left=left_child,
            right=right_child
        )

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        self.n_features = X.shape[1]

        self.root = self._build_tree(X, y, 0)

        return self

    def _traverse(self, sample, node):

        if node.is_leaf:
            return node

        if sample[node.feature_index] <= node.threshold:
            return self._traverse(sample, node.left)

        return self._traverse(sample, node.right)

    def _validate_predict(self, X):

        if self.root is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features:
            raise ValueError("Feature count does not match training data.")

        return X

    def get_params(self):

        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf
        }


class DecisionTreeClassifier(BaseDecisionTree):

    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        criterion="gini"
    ):

        super().__init__(
            max_depth,
            min_samples_split,
            min_samples_leaf
        )

        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'.")

        self.criterion = criterion
        self.classes = None

    def _impurity(self, y):

        _, counts = np.unique(y, return_counts=True)

        probabilities = counts / len(y)

        if self.criterion == "gini":
            return 1.0 - np.sum(probabilities ** 2)

        probabilities = probabilities[probabilities > 0]

        return -np.sum(
            probabilities * np.log2(probabilities)
        )

    def _leaf_value(self, y):

        values, counts = np.unique(y, return_counts=True)

        return values[np.argmax(counts)]

    def _is_pure(self, y):

        return len(np.unique(y)) == 1

    def _create_leaf(self, y):

        values, counts = np.unique(y, return_counts=True)

        probabilities = np.zeros(len(self.classes))

        for value, count in zip(values, counts):

            class_index = np.where(self.classes == value)[0][0]

            probabilities[class_index] = count / len(y)

        return TreeNode(
            value=values[np.argmax(counts)],
            class_probs=probabilities
        )

    def fit(self, X, y):

        y = np.asarray(y)

        if y.ndim != 1:
            raise ValueError("y must be a 1D array.")

        if len(y) == 0:
            raise ValueError("y cannot be empty.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values.")

        self.classes = np.unique(y)

        return super().fit(X, y)

    def predict(self, X):

        X = self._validate_predict(X)

        predictions = []

        for sample in X:

            leaf = self._traverse(sample, self.root)

            predictions.append(leaf.value)

        return np.asarray(predictions)

    def predict_proba(self, X):

        X = self._validate_predict(X)

        probabilities = []

        for sample in X:

            leaf = self._traverse(sample, self.root)

            probabilities.append(leaf.class_probs)

        return np.asarray(probabilities)

    def score(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == np.asarray(y))


class DecisionTreeRegressor(BaseDecisionTree):

    def _impurity(self, y):

        return np.mean((y - np.mean(y)) ** 2)

    def _leaf_value(self, y):

        return float(np.mean(y))

    def predict(self, X):

        X = self._validate_predict(X)

        predictions = []

        for sample in X:

            leaf = self._traverse(sample, self.root)

            predictions.append(leaf.value)

        return np.asarray(predictions)

    def mse(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        return np.mean((y_true - y_pred) ** 2)

    def score(self, X, y):

        y = np.asarray(y)

        predictions = self.predict(X)

        ss_res = np.sum((y - predictions) ** 2)
        ss_total = np.sum((y - np.mean(y)) ** 2)

        if ss_total == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1 - (ss_res / ss_total)