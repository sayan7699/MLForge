import numpy as np


class DBSCAN:

    def __init__(self, eps=0.5, min_samples=5):

        if eps <= 0:
            raise ValueError("eps must be greater than 0")

        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")

        self.eps = eps
        self.min_samples = min_samples

        self.labels_ = None
        self.core_sample_indices_ = None
        self.components_ = None
        self.n_clusters_ = 0

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array")

        if X.shape[0] == 0:
            raise ValueError("X cannot be empty")

        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")

        return X

    def _region_query(self, X, point_index):

        distances = np.sqrt(
            np.sum((X - X[point_index]) ** 2, axis=1)
        )

        return np.where(distances <= self.eps)[0]

    def fit(self, X):

        X = self._validate_X(X)

        n_samples = X.shape[0]

        UNVISITED = -2
        NOISE = -1

        labels = np.full(n_samples, UNVISITED)

        cluster_id = 0

        core_indices = []

        for point_index in range(n_samples):

            if labels[point_index] != UNVISITED:
                continue

            neighbors = self._region_query(X, point_index)

            if len(neighbors) < self.min_samples:

                labels[point_index] = NOISE
                continue

            core_indices.append(point_index)

            labels[point_index] = cluster_id

            seeds = list(neighbors)

            seed_set = set(seeds)

            i = 0

            while i < len(seeds):

                current_point = seeds[i]

                if labels[current_point] == NOISE:
                    labels[current_point] = cluster_id

                if labels[current_point] != UNVISITED:
                    i += 1
                    continue

                labels[current_point] = cluster_id

                current_neighbors = self._region_query(
                    X, current_point
                )

                if len(current_neighbors) >= self.min_samples:

                    core_indices.append(current_point)

                    for neighbor in current_neighbors:

                        if neighbor not in seed_set:

                            seeds.append(neighbor)
                            seed_set.add(neighbor)

                i += 1

            cluster_id += 1

        self.labels_ = labels

        self.n_clusters_ = len(set(labels) - {NOISE})

        self.core_sample_indices_ = np.array(
            sorted(set(core_indices)),
            dtype=int
        )

        self.components_ = X[self.core_sample_indices_].copy()

        self.X_train = X.copy()

        return self

    def fit_predict(self, X):

        self.fit(X)

        return self.labels_

    def get_params(self):

        return {
            "eps": self.eps,
            "min_samples": self.min_samples
        }