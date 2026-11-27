import numpy as np
import matplotlib.pyplot as plt

from algorithms.unsupervised.pca import PCA


rng = np.random.default_rng(42)

# Generate a dataset with three features

X = rng.normal(size=(200, 3))

X[:, 1] = 0.8 * X[:, 0] + 0.3 * X[:, 1]
X[:, 2] = 0.5 * X[:, 0] + 0.5 * X[:, 2]

# Apply PCA

model = PCA(n_components=2)

X_pca = model.fit_transform(X)

print("Original shape:", X.shape)
print("Reduced shape:", X_pca.shape)

print(
    "Explained variance ratio:",
    model.explained_variance_ratio_
)

print(
    "Total explained variance:",
    np.sum(model.explained_variance_ratio_)
)

# Plot original data

fig = plt.figure(figsize=(12, 5))

ax = fig.add_subplot(121, projection="3d")

ax.scatter(
    X[:, 0],
    X[:, 1],
    X[:, 2]
)

ax.set_title("Original 3D Dataset")

# Plot reduced data

plt.subplot(122)

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1]
)

plt.title("PCA: Reduced 2D Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.tight_layout()
plt.show()

# Explained variance plot

plt.figure(figsize=(7, 5))

plt.bar(
    range(1, len(model.explained_variance_ratio_) + 1),
    model.explained_variance_ratio_
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Explained Variance")

plt.show()