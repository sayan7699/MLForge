import numpy as np
import matplotlib.pyplot as plt

from algorithms.evaluation.cross_validation import (
    KFold,
    cross_val_score
)

from algorithms.supervised.linear_regression import LinearRegression


rng = np.random.default_rng(42)

# Generate dataset

X = np.linspace(0, 10, 100).reshape(-1, 1)

y = 3 * X.ravel() + 5 + rng.normal(0, 2, 100)

# Create KFold

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Visualize folds

plt.figure(figsize=(10, 5))

for fold_number, (train_indices, validation_indices) in enumerate(
    kfold.split(X),
    start=1
):

    plt.scatter(
        train_indices,
        np.full(len(train_indices), fold_number),
        label=f"Fold {fold_number} Training" if fold_number == 1 else None
    )

    plt.scatter(
        validation_indices,
        np.full(len(validation_indices), fold_number),
        marker="x",
        label="Validation Data" if fold_number == 1 else None
    )

plt.xlabel("Sample Index")
plt.ylabel("Fold Number")

plt.title("K-Fold Cross-Validation")

plt.legend()
plt.grid(True)

plt.show()


# Perform cross-validation

model = LinearRegression(
    learning_rate=0.01,
    n_iterations=1000
)

scores = cross_val_score(
    model,
    X,
    y,
    cv=kfold
)

print("Cross-validation scores:", scores)

print("Mean R2 Score:", np.mean(scores))

print("Standard Deviation:", np.std(scores))


# Visualize scores

plt.figure(figsize=(8, 5))

plt.bar(
    range(1, len(scores) + 1),
    scores
)

plt.axhline(
    np.mean(scores),
    linestyle="--",
    label=f"Mean Score = {np.mean(scores):.3f}"
)

plt.xlabel("Fold")
plt.ylabel("R2 Score")

plt.title("K-Fold Cross-Validation Scores")

plt.legend()
plt.grid(axis="y")

plt.show()