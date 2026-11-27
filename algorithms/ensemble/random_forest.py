import numpy as np
from dataclasses import dataclass

@dataclass
class TreeNode:
    value: object = None
    probabilities: object = None
    feature_index: int = None
    threshold: float = None
    left: object = None
    right: object = None

    @property
    def is_leaf(self):
        return self.feature_index is None


class BaseRandomForest:

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=None
    ):

        if not isinstance(n_estimators, int) or n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer.")

        if max_depth is not None and (
            not isinstance(max_depth, int) or max_depth < 1
        ):
            raise ValueError("max_depth must be positive or None.")

        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1.")

        if isinstance(max_features, str) and max_features not in (
            "sqrt", "log2"
        ):
            raise ValueError("max_features must be sqrt, log2, int, float or None.")

        if isinstance(max_features, float) and not 0 < max_features <= 1:
            raise ValueError("Float max_features must be in (0, 1].")

        if isinstance(max_features, int) and max_features < 1:
            raise ValueError("Integer max_features must be positive.")

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

        self.trees = []
        self.n_features = None
        self.rng = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        return X

    def _get_max_features(self):

        if self.max_features is None:
            return self.n_features

        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features)))

        if self.max_features == "log2":
            return max(1, int(np.log2(self.n_features)))

        if isinstance(self.max_features, float):
            return max(1, int(self.max_features * self.n_features))

        return min(self.max_features, self.n_features)

    def _impurity(self, y):
        raise NotImplementedError

    def _leaf_node(self, y):
        raise NotImplementedError

    def _is_pure(self, y):
        return False

    def _build_tree(self, X, y, depth):

        if (
            self._is_pure(y)
            or len(y) < self.min_samples_split
            or (
                self.max_depth is not None
                and depth >= self.max_depth
            )
        ):
            return self._leaf_node(y)

        feature_count = self._get_max_features()

        features = self.rng.choice(
            self.n_features,
            size=feature_count,
            replace=False
        )

        parent_impurity = self._impurity(y)

        best_gain = 0
        best_feature = None
        best_threshold = None

        for feature in features:

            values = np.unique(X[:, feature])

            if len(values) < 2:
                continue

            thresholds = (values[:-1] + values[1:]) / 2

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

                left_y = y[left_mask]
                right_y = y[right_mask]

                weighted_impurity = (
                    (n_left / len(y)) * self._impurity(left_y)
                    +
                    (n_right / len(y)) * self._impurity(right_y)
                )

                gain = parent_impurity - weighted_impurity

                if gain > best_gain:

                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        if best_feature is None or best_gain <= 1e-12:
            return self._leaf_node(y)

        left_mask = X[:, best_feature] <= best_threshold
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
            feature_index=best_feature,
            threshold=best_threshold,
            left=left_child,
            right=right_child
        )

    def _traverse(self, sample, node):

        if node.is_leaf:
            return node

        if sample[node.feature_index] <= node.threshold:
            return self._traverse(sample, node.left)

        return self._traverse(sample, node.right)

    def _validate_predict(self, X):

        if not self.trees:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features:
            raise ValueError("Feature count does not match training data.")

        return X

    def get_params(self):

        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "random_state": self.random_state
        }


class RandomForestClassifier(BaseRandomForest):

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        criterion="gini",
        random_state=None
    ):

        super().__init__(
            n_estimators,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            max_features,
            random_state
        )

        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be gini or entropy.")

        self.criterion = criterion
        self.classes = None

    def _impurity(self, y):

        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)

        if self.criterion == "gini":
            return 1 - np.sum(probabilities ** 2)

        return -np.sum(
            probabilities * np.log2(probabilities)
        )

    def _is_pure(self, y):
        return len(np.unique(y)) == 1

    def _leaf_node(self, y):

        values, counts = np.unique(y, return_counts=True)

        probabilities = np.zeros(len(self.classes))

        for value, count in zip(values, counts):

            index = np.where(self.classes == value)[0][0]
            probabilities[index] = count / len(y)

        return TreeNode(
            value=values[np.argmax(counts)],
            probabilities=probabilities
        )

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target dimensions or sample count.")

        if len(y) == 0:
            raise ValueError("y cannot be empty.")

        if np.issubdtype(y.dtype, np.number):
            if not np.all(np.isfinite(y)):
                raise ValueError("y must contain finite values.")

        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        self.rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):

            indices = self.rng.choice(
                len(X),
                size=len(X),
                replace=True
            )

            X_sample = X[indices]
            y_sample = y[indices]

            tree = self._build_tree(X_sample, y_sample, 0)

            self.trees.append(tree)

        return self

    def predict_proba(self, X):

        X = self._validate_predict(X)

        all_probabilities = []

        for tree in self.trees:

            tree_probabilities = []

            for sample in X:

                leaf = self._traverse(sample, tree)
                tree_probabilities.append(leaf.probabilities)

            all_probabilities.append(tree_probabilities)

        return np.mean(all_probabilities, axis=0)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        indices = np.argmax(probabilities, axis=1)

        return self.classes[indices]

    def score(self, X, y):

        predictions = self.predict(X)

        return np.mean(predictions == np.asarray(y))


class RandomForestRegressor(BaseRandomForest):

    def _impurity(self, y):

        return np.mean((y - np.mean(y)) ** 2)

    def _leaf_node(self, y):

        return TreeNode(value=float(np.mean(y)))

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target dimensions or sample count.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain finite values.")

        self.n_features = X.shape[1]
        self.rng = np.random.default_rng(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):

            indices = self.rng.choice(
                len(X),
                size=len(X),
                replace=True
            )

            X_sample = X[indices]
            y_sample = y[indices]

            tree = self._build_tree(X_sample, y_sample, 0)

            self.trees.append(tree)

        return self

    def predict(self, X):

        X = self._validate_predict(X)

        all_predictions = []

        for tree in self.trees:

            predictions = []

            for sample in X:

                leaf = self._traverse(sample, tree)
                predictions.append(leaf.value)

            all_predictions.append(predictions)

        return np.mean(all_predictions, axis=0)

    def mse(self, y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        return np.mean((y_true - y_pred) ** 2)

    def score(self, X, y):

        y = np.asarray(y, dtype=float)
        predictions = self.predict(X)

        if len(y) != len(predictions):
            raise ValueError("y must have the same number of samples as X.")

        ss_res = np.sum((y - predictions) ** 2)
        ss_total = np.sum((y - np.mean(y)) ** 2)

        if ss_total == 0:
            return 1.0 if ss_res == 0 else 0.0

        return 1 - ss_res / ss_total