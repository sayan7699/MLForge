import numpy as np
import matplotlib.pyplot as plt

from algorithms.ensemble.bagging import (
    BaggingClassifier,
    BaggingRegressor
)

from algorithms.supervised.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)


rng = np.random.default_rng(42)

# ==================================
# CLASSIFICATION
# ==================================

X_class = rng.uniform(-3, 3, (300, 2))

y_class = (
    X_class[:, 0] ** 2 + X_class[:, 1] ** 2 < 4
).astype(int)

# Individual Decision Tree

tree = DecisionTreeClassifier(max_depth=5)

tree.fit(X_class, y_class)

# Bagging Classifier

bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(max_depth=5),
    n_estimators=20,
    random_state=42
)

bagging.fit(X_class, y_class)

# Create visualization grid

xx, yy = np.meshgrid(
    np.linspace(-3, 3, 150),
    np.linspace(-3, 3, 150)
)

grid = np.c_[xx.ravel(), yy.ravel()]

tree_predictions = tree.predict(grid).reshape(xx.shape)

bagging_predictions = bagging.predict(grid).reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].contourf(xx, yy, tree_predictions, alpha=0.3)

axes[0].scatter(
    X_class[:, 0],
    X_class[:, 1],
    c=y_class
)

axes[0].set_title("Single Decision Tree")

axes[1].contourf(xx, yy, bagging_predictions, alpha=0.3)

axes[1].scatter(
    X_class[:, 0],
    X_class[:, 1],
    c=y_class
)

axes[1].set_title("Bagging Classifier")

plt.tight_layout()
plt.show()


# ==================================
# REGRESSION
# ==================================

X_reg = np.linspace(0, 10, 150).reshape(-1, 1)

y_reg = (
    2 * X_reg.ravel()
    + np.sin(2 * X_reg.ravel())
    + rng.normal(0, 1, 150)
)

tree_reg = DecisionTreeRegressor(max_depth=5)

tree_reg.fit(X_reg, y_reg)

bagging_reg = BaggingRegressor(
    estimator=DecisionTreeRegressor(max_depth=5),
    n_estimators=20,
    random_state=42
)

bagging_reg.fit(X_reg, y_reg)

tree_predictions = tree_reg.predict(X_reg)

bagging_predictions = bagging_reg.predict(X_reg)

plt.figure(figsize=(10, 6))

plt.scatter(
    X_reg.ravel(),
    y_reg,
    label="Actual data"
)

plt.plot(
    X_reg.ravel(),
    tree_predictions,
    label="Single Decision Tree"
)

plt.plot(
    X_reg.ravel(),
    bagging_predictions,
    label="Bagging Regressor"
)

plt.title("Decision Tree vs Bagging Regression")

plt.xlabel("X")
plt.ylabel("Y")

plt.legend()
plt.grid(True)

plt.show()

print("Bagging Classification Accuracy:", bagging.score(X_class, y_class))

print("Bagging Regression R2 Score:", bagging_reg.score(X_reg, y_reg))