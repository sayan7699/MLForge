import numpy as np


class AgglomerativeClustering:

    def __init__(
        self,
        n_clusters=2,
        linkage="single"
    ):

        if not isinstance(n_clusters, int) or n_clusters < 1:
            raise ValueError("n_clusters must be a positive integer.")

        if linkage not in ("single", "complete", "average"):
            raise ValueError(
                "linkage must be single, complete or average."
            )

        self.n_clusters = n_clusters
        self.linkage = linkage

        self.labels_ = None
        self.children_ = None
        self.distances_ = None
        self.n_leaves_ = None
        self.n_features_in_ = None
        self.distance_matrix_ = None

    def _validate_X(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain finite values.")

        return X

    def _pairwise_distances(self, A, B):

        differences = (
            A[:, np.newaxis, :]
            -
            B[np.newaxis, :, :]
        )

        return np.sqrt(
            np.sum(differences ** 2, axis=2)
        )

    def _cluster_distance(self, X, cluster_a, cluster_b):

        distances = self._pairwise_distances(
            X[cluster_a],
            X[cluster_b]
        )

        if self.linkage == "single":
            return np.min(distances)

        if self.linkage == "complete":
            return np.max(distances)

        return np.mean(distances)

    def _build_clusters(self, X):

        n_samples = len(X)

        clusters = {
            i: [i]
            for i in range(n_samples)
        }

        active_clusters = list(range(n_samples))

        children = []
        merge_distances = []

        while len(active_clusters) > self.n_clusters:

            best_distance = np.inf
            best_pair = None

            for i in range(len(active_clusters)):

                for j in range(i + 1, len(active_clusters)):

                    cluster_a = active_clusters[i]
                    cluster_b = active_clusters[j]

                    distance = self._cluster_distance(
                        X,
                        clusters[cluster_a],
                        clusters[cluster_b]
                    )

                    if distance < best_distance:

                        best_distance = distance
                        best_pair = (cluster_a, cluster_b)

            cluster_a, cluster_b = best_pair

            new_cluster_id = n_samples + len(children)

            merged_points = (
                clusters[cluster_a]
                +
                clusters[cluster_b]
            )

            clusters[new_cluster_id] = merged_points

            children.append([cluster_a, cluster_b])
            merge_distances.append(best_distance)

            active_clusters.remove(cluster_a)
            active_clusters.remove(cluster_b)

            active_clusters.append(new_cluster_id)

        return clusters, active_clusters, children, merge_distances

    def fit(self, X):

        X = self._validate_X(X)

        n_samples = len(X)

        if self.n_clusters > n_samples:
            raise ValueError(
                "n_clusters cannot exceed the number of samples."
            )

        self.n_features_in_ = X.shape[1]
        self.n_leaves_ = n_samples

        (
            clusters,
            active_clusters,
            children,
            merge_distances
        ) = self._build_clusters(X)

        labels = np.zeros(n_samples, dtype=int)

        for label, cluster_id in enumerate(active_clusters):

            labels[clusters[cluster_id]] = label

        self.labels_ = labels

        self.children_ = np.asarray(
            children,
            dtype=int
        ).reshape(-1, 2)

        self.distances_ = np.asarray(
            merge_distances,
            dtype=float
        )

        self.distance_matrix_ = self._pairwise_distances(
            X, X
        )

        return self

    def fit_predict(self, X):

        self.fit(X)

        return self.labels_

    def get_params(self):

        return {
            "n_clusters": self.n_clusters,
            "linkage": self.linkage
        }