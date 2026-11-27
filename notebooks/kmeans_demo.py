import numpy as np
import matplotlib.pyplot as plt

from algorithms.unsupervised.kmeans import KMeans


np.random.seed(42)


# =========================================
# K-MEANS CLUSTERING
# =========================================

print("MLForge - K-Means Clustering")
print("----------------------------")

# Generate three clusters.

cluster_1 = np.random.randn(100, 2) + [2, 2]

cluster_2 = np.random.randn(100, 2) + [7, 7]

cluster_3 = np.random.randn(100, 2) + [2, 8]

X = np.vstack((
    cluster_1,
    cluster_2,
    cluster_3
))


# Train K-Means.

model = KMeans(
    n_clusters=3,
    init="kmeans++",
    n_init=10,
    max_iter=300,
    random_state=42
)

labels = model.fit_predict(X)

print("Number of Clusters:", model.n_clusters)
print("Number of Iterations:", model.n_iter_)
print("Inertia:", model.inertia_)

print("\nCluster Centers:")
print(model.cluster_centers_)


# =========================================
# CLUSTER VISUALIZATION
# =========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels,
    s=35,
    edgecolors="black"
)

plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    marker="X",
    s=250,
    label="Centroids"
)

plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()


# =========================================
# ELBOW METHOD
# =========================================

print("\nMLForge - Elbow Method")
print("----------------------")

inertias = []

K_values = range(1, 11)

for k in K_values:

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    kmeans.fit(X)

    inertias.append(kmeans.inertia_)

    print(f"K = {k}, Inertia = {kmeans.inertia_}")


plt.figure(figsize=(9, 6))

plt.plot(
    list(K_values),
    inertias,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(K_values))
plt.grid(True)
plt.show()