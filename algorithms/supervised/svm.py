import numpy as np


class SVMClassifier:

    def __init__(
        self,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma=None,
        coef0=1.0,
        tol=1e-3,
        max_passes=10,
        max_iter=10000,
        random_state=None
    ):

        if C <= 0:
            raise ValueError("C must be positive.")

        if kernel not in ("linear", "poly", "rbf"):
            raise ValueError("Unsupported kernel.")

        if degree < 1:
            raise ValueError("degree must be at least 1.")

        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be positive.")

        if tol <= 0:
            raise ValueError("tol must be positive.")

        if max_passes < 1 or max_iter < 1:
            raise ValueError("max_passes and max_iter must be positive.")

        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.tol = tol
        self.max_passes = max_passes
        self.max_iter = max_iter
        self.random_state = random_state

        self.classes = None
        self.models = []
        self.n_features = None
        self.gamma_value = None
        self.n_support_ = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        return X

    def _kernel_function(self, X1, X2):

        dot_product = X1 @ X2.T

        if self.kernel == "linear":
            return dot_product

        if self.kernel == "poly":

            return (
                self.gamma_value * dot_product + self.coef0
            ) ** self.degree

        if self.kernel == "rbf":

            squared_distances = (
                np.sum(X1 ** 2, axis=1).reshape(-1, 1)
                +
                np.sum(X2 ** 2, axis=1).reshape(1, -1)
                -
                2 * dot_product
            )

            squared_distances = np.maximum(
                squared_distances, 0
            )

            return np.exp(
                -self.gamma_value * squared_distances
            )

    def _train_binary(self, K, y, rng):

        n_samples = len(y)

        alphas = np.zeros(n_samples)
        b = 0.0

        passes = 0
        iterations = 0
        epsilon = 1e-8

        while passes < self.max_passes and iterations < self.max_iter:

            changed = 0

            for i in range(n_samples):

                if iterations >= self.max_iter:
                    break

                iterations += 1

                error_i = (
                    np.sum(alphas * y * K[:, i]) + b - y[i]
                )

                condition_1 = (
                    y[i] * error_i < -self.tol
                    and alphas[i] < self.C - epsilon
                )

                condition_2 = (
                    y[i] * error_i > self.tol
                    and alphas[i] > epsilon
                )

                if not (condition_1 or condition_2):
                    continue

                candidates = np.delete(
                    np.arange(n_samples), i
                )

                j = rng.choice(candidates)

                error_j = (
                    np.sum(alphas * y * K[:, j]) + b - y[j]
                )

                alpha_i_old = alphas[i]
                alpha_j_old = alphas[j]

                if y[i] != y[j]:

                    L = max(
                        0,
                        alpha_j_old - alpha_i_old
                    )

                    H = min(
                        self.C,
                        self.C + alpha_j_old - alpha_i_old
                    )

                else:

                    L = max(
                        0,
                        alpha_i_old + alpha_j_old - self.C
                    )

                    H = min(
                        self.C,
                        alpha_i_old + alpha_j_old
                    )

                if abs(H - L) < epsilon:
                    continue

                eta = (
                    2 * K[i, j]
                    - K[i, i]
                    - K[j, j]
                )

                if eta >= 0:
                    continue

                alpha_j_new = (
                    alpha_j_old
                    -
                    y[j] * (error_i - error_j) / eta
                )

                alpha_j_new = np.clip(
                    alpha_j_new, L, H
                )

                if abs(alpha_j_new - alpha_j_old) < epsilon:
                    continue

                alpha_i_new = (
                    alpha_i_old
                    +
                    y[i] * y[j]
                    * (alpha_j_old - alpha_j_new)
                )

                alphas[i] = alpha_i_new
                alphas[j] = alpha_j_new

                b1 = (
                    b
                    - error_i
                    - y[i] * (alpha_i_new - alpha_i_old) * K[i, i]
                    - y[j] * (alpha_j_new - alpha_j_old) * K[i, j]
                )

                b2 = (
                    b
                    - error_j
                    - y[i] * (alpha_i_new - alpha_i_old) * K[i, j]
                    - y[j] * (alpha_j_new - alpha_j_old) * K[j, j]
                )

                if epsilon < alpha_i_new < self.C - epsilon:
                    b = b1

                elif epsilon < alpha_j_new < self.C - epsilon:
                    b = b2

                else:
                    b = (b1 + b2) / 2

                changed += 1

            if changed == 0:
                passes += 1
            else:
                passes = 0

        support_mask = alphas > epsilon

        return {
            "support_vectors": support_mask,
            "dual_coef": alphas[support_mask] * y[support_mask],
            "intercept": b
        }

    def fit(self, X, y):

        X = self._validate_X(X)
        y = np.asarray(y)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("Invalid target dimensions or sample count.")

        if len(y) == 0:
            raise ValueError("y cannot be empty.")

        if len(np.unique(y)) < 2:
            raise ValueError("SVM requires at least two classes.")

        self.classes = np.unique(y)
        self.n_features = X.shape[1]

        if self.gamma is None:
            self.gamma_value = 1.0 / self.n_features
        else:
            self.gamma_value = self.gamma

        rng = np.random.default_rng(self.random_state)

        K = self._kernel_function(X, X)

        self.models = []

        for class_value in self.classes:

            binary_y = np.where(
                y == class_value, 1.0, -1.0
            )

            model = self._train_binary(
                K, binary_y, rng
            )

            model["X_support"] = X[
                model["support_vectors"]
            ]

            self.models.append(model)

        self.n_support_ = [
            len(model["dual_coef"])
            for model in self.models
        ]

        return self

    def decision_function(self, X):

        if not self.models:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features:
            raise ValueError("Feature count does not match training data.")

        scores = []

        for model in self.models:

            support_vectors = model["X_support"]

            if len(support_vectors) == 0:
                score = np.full(len(X), model["intercept"])

            else:

                K = self._kernel_function(
                    X, support_vectors
                )

                score = (
                    K @ model["dual_coef"]
                    + model["intercept"]
                )

            scores.append(score)

        scores = np.asarray(scores).T

        if len(self.classes) == 2:
            return scores[:, 1] - scores[:, 0]

        return scores

    def predict(self, X):

        scores = self.decision_function(X)

        if len(self.classes) == 2:
            indices = (scores >= 0).astype(int)

        else:
            indices = np.argmax(scores, axis=1)

        return self.classes[indices]

    def score(self, X, y):

        predictions = self.predict(X)

        y = np.asarray(y)

        if len(y) != len(predictions):
            raise ValueError("y must have the same number of samples as X.")

        return np.mean(predictions == y)

    def get_params(self):

        return {
            "C": self.C,
            "kernel": self.kernel,
            "degree": self.degree,
            "gamma": self.gamma,
            "coef0": self.coef0,
            "tol": self.tol,
            "max_passes": self.max_passes,
            "max_iter": self.max_iter,
            "random_state": self.random_state
        }