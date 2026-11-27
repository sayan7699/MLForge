import numpy as np
import matplotlib.pyplot as plt

from algorithms.unsupervised.dbscan import DBSCAN


rng = np.random.default_rng(42)

# Generate three clusters

cluster_1 = rng.normal(
    loc=[2, 2],
    scale=0.3,
    size=(100, 2)
)

cluster_2 = rng.normal(
    loc=[5, 5],
    scale=0.3,
    size=(100, 2)
)

cluster_3 = rng.normal(
    loc=[8, 2],
    scale=0.3,
    size=(100, 2)
)

# Generate noise

noise = rng.uniform(
    low=0,
    high=10,
    size=(25, 2)
)

X = np.vstack([
    cluster_1,
    cluster_2,
    cluster_3,
    noise
])

# Apply DBSCAN

model = DBSCAN(
    eps=0.5,
    min_samples=5
)

labels = model.fit_predict(X)

# Visualize

plt.figure(figsize=(10, 7))

for cluster_id in sorted(set(labels)):

    mask = labels == cluster_id

    if cluster_id == -1:

        plt.scatter(
            X[mask, 0],
            X[mask, 1],
            marker="x",
            label="Noise"
        )

    else:

        plt.scatter(
            X[mask, 0],
            X[mask, 1],
            label=f"Cluster {cluster_id}"
        )

plt.title("DBSCAN Clustering From Scratch")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.legend()
plt.grid(True)

plt.show()

print("Number of clusters:", model.n_clusters_)

print(
    "Number of noise points:",
    np.sum(labels == -1)
)

print(
    "Core samples:",
    len(model.core_sample_indices_)
)