import numpy as np

class KMeans:

    def __init__(
        self,
        n_clusters=3,
        max_iter=300,
        tol=1e-4,
        init="kmeans++",
        n_init=10,
        random_state=None
    ):

        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")

        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")

        if tol < 0:
            raise ValueError("tol must be non-negative.")

        if init not in ("random", "kmeans++"):
            raise ValueError("init must be 'random' or 'kmeans++'.")

        if not isinstance(n_init, int) or n_init < 1:
            raise ValueError("n_init must be a positive integer.")

        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.n_init = n_init
        self.random_state = random_state

        self.cluster_centers_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = None
        self.n_features_in_ = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        return X

    def _squared_distances(self, X, centers):

        distances = (
            np.sum(X ** 2, axis=1, keepdims=True)
            +
            np.sum(centers ** 2, axis=1)
            -
            2 * X @ centers.T
        )

        return np.maximum(distances, 0.0)

    def _initialize_random(self, X, rng):

        indices = rng.choice(
            len(X),
            size=self.n_clusters,
            replace=False
        )

        return X[indices].copy()

    def _initialize_kmeans_plus_plus(self, X, rng):

        centers = []

        first_index = rng.integers(len(X))

        centers.append(X[first_index])

        for _ in range(1, self.n_clusters):

            centers_array = np.asarray(centers)

            distances = self._squared_distances(
                X,
                centers_array
            )

            closest_distances = np.min(
                distances,
                axis=1
            )

            total_distance = np.sum(closest_distances)

            if total_distance == 0:

                remaining = [
                    i for i in range(len(X))
                    if not np.any(
                        np.all(X[i] == centers_array, axis=1)
                    )
                ]

                if not remaining:
                    index = rng.integers(len(X))
                else:
                    index = rng.choice(remaining)

            else:

                probabilities = (
                    closest_distances / total_distance
                )

                index = rng.choice(
                    len(X),
                    p=probabilities
                )

            centers.append(X[index])

        return np.asarray(centers, dtype=float)

    def _initialize_centers(self, X, rng):

        if self.init == "random":
            return self._initialize_random(X, rng)

        return self._initialize_kmeans_plus_plus(X, rng)

    def _assign_clusters(self, X, centers):

        distances = self._squared_distances(X, centers)

        return np.argmin(distances, axis=1)

    def _update_centers(self, X, labels, old_centers):

        new_centers = np.zeros_like(old_centers)

        distances = self._squared_distances(
            X,
            old_centers
        )

        closest_distances = np.min(
            distances,
            axis=1
        )

        for cluster in range(self.n_clusters):

            cluster_points = X[labels == cluster]

            if len(cluster_points) > 0:

                new_centers[cluster] = np.mean(
                    cluster_points,
                    axis=0
                )

            else:

                # Reinitialize an empty cluster using
                # the point farthest from its current center.

                farthest_index = np.argmax(closest_distances)

                new_centers[cluster] = X[farthest_index]

                closest_distances[farthest_index] = -1

        return new_centers

    def _calculate_inertia(self, X, labels, centers):

        differences = X - centers[labels]

        return float(
            np.sum(differences ** 2)
        )

    def _fit_once(self, X, rng):

        centers = self._initialize_centers(X, rng)

        for iteration in range(self.max_iter):

            labels = self._assign_clusters(X, centers)

            new_centers = self._update_centers(
                X,
                labels,
                centers
            )

            center_shift = np.sum(
                (new_centers - centers) ** 2
            )

            centers = new_centers

            if center_shift <= self.tol ** 2:
                break

        # Reassign samples using the final centroids.
        labels = self._assign_clusters(X, centers)

        inertia = self._calculate_inertia(
            X,
            labels,
            centers
        )

        return centers, labels, inertia, iteration + 1

    def fit(self, X):

        X = self._validate_X(X)

        if self.n_clusters > len(X):
            raise ValueError(
                "n_clusters cannot exceed the number of samples."
            )

        self.n_features_in_ = X.shape[1]

        rng = np.random.default_rng(self.random_state)

        best_result = None
        best_inertia = np.inf

        for _ in range(self.n_init):

            centers, labels, inertia, n_iter = self._fit_once(
                X,
                rng
            )

            if inertia < best_inertia:

                best_inertia = inertia

                best_result = (
                    centers,
                    labels,
                    inertia,
                    n_iter
                )

        (
            self.cluster_centers_,
            self.labels_,
            self.inertia_,
            self.n_iter_
        ) = best_result

        return self

    def predict(self, X):

        if self.cluster_centers_ is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Feature count does not match training data."
            )

        return self._assign_clusters(
            X,
            self.cluster_centers_
        )

    def fit_predict(self, X):

        self.fit(X)

        return self.labels_

    def transform(self, X):

        if self.cluster_centers_ is None:
            raise ValueError("Model has not been trained.")

        X = self._validate_X(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Feature count does not match training data."
            )

        distances = self._squared_distances(
            X,
            self.cluster_centers_
        )

        return np.sqrt(distances)

    def get_params(self):

        return {
            "n_clusters": self.n_clusters,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "init": self.init,
            "n_init": self.n_init,
            "random_state": self.random_state
        }