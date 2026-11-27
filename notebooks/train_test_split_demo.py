import numpy as np
import matplotlib.pyplot as plt

from algorithms.evaluation.train_test_split import train_test_split


rng = np.random.default_rng(42)

# Generate dataset

X = rng.normal(size=(200, 2))

y = 3 * X[:, 0] + 2 * X[:, 1] + rng.normal(0, 0.5, 200)

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=True,
    random_state=42
)

# Display results

print("Original dataset:", X.shape)

print("Training features:", X_train.shape)

print("Testing features:", X_test.shape)

print("Training targets:", y_train.shape)

print("Testing targets:", y_test.shape)

print("Training percentage:", len(X_train) / len(X) * 100)

print("Testing percentage:", len(X_test) / len(X) * 100)

# Visualize split

plt.figure(figsize=(10, 6))

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    label="Training Data",
    alpha=0.7
)

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    label="Testing Data",
    alpha=0.7
)

plt.title("Train-Test Split Visualization")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.legend()
plt.grid(True)

plt.show()