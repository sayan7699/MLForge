import numpy as np
import matplotlib.pyplot as plt

from algorithms.unsupervised.hierarchical_clustering import (
    AgglomerativeClustering
)


np.random.seed(42)


# =========================================
# GENERATE DATASET
# =========================================

print("MLForge - Hierarchical Clustering")
print("---------------------------------")

cluster_1 = np.random.randn(30, 2) + [2, 2]

cluster_2 = np.random.randn(30, 2) + [7, 7]

cluster_3 = np.random.randn(30, 2) + [2, 8]

X = np.vstack((
    cluster_1,
    cluster_2,
    cluster_3
))


# =========================================
# SINGLE LINKAGE
# =========================================

print("\nSingle Linkage")

single_model = AgglomerativeClustering(
    n_clusters=3,
    linkage="single"
)

single_labels = single_model.fit_predict(X)

print("Clusters:", len(np.unique(single_labels)))


# =========================================
# COMPLETE LINKAGE
# =========================================

print("\nComplete Linkage")

complete_model = AgglomerativeClustering(
    n_clusters=3,
    linkage="complete"
)

complete_labels = complete_model.fit_predict(X)

print("Clusters:", len(np.unique(complete_labels)))


# =========================================
# AVERAGE LINKAGE
# =========================================

print("\nAverage Linkage")

average_model = AgglomerativeClustering(
    n_clusters=3,
    linkage="average"
)

average_labels = average_model.fit_predict(X)

print("Clusters:", len(np.unique(average_labels)))


# =========================================
# VISUALIZE ALL LINKAGE METHODS
# =========================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

results = [
    ("Single Linkage", single_labels),
    ("Complete Linkage", complete_labels),
    ("Average Linkage", average_labels)
]

for ax, (title, labels) in zip(axes, results):

    ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        edgecolors="black"
    )

    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

plt.tight_layout()
plt.show()


# =========================================
# DENDROGRAM-STYLE MERGE DISTANCE PLOT
# =========================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(average_model.distances_) + 1),
    average_model.distances_,
    marker="o"
)

plt.title("Hierarchical Clustering - Merge Distances")
plt.xlabel("Merge Number")
plt.ylabel("Merge Distance")
plt.grid(True)

plt.show()