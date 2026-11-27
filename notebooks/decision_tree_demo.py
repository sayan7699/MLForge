import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)


# =====================================
# DECISION TREE CLASSIFICATION
# =====================================

print("MLForge - Decision Tree Classification")
print("---------------------------------------")

np.random.seed(42)

class_0 = np.random.randn(50, 2) + [2, 2]
class_1 = np.random.randn(50, 2) + [5, 5]

X = np.vstack((class_0, class_1))

y = np.array([0] * 50 + [1] * 50)

classifier = DecisionTreeClassifier(
    max_depth=4,
    criterion="gini"
)

classifier.fit(X, y)

predictions = classifier.predict(X)

accuracy = classifier.score(X, y)

print("Criterion:", classifier.criterion)
print("Max Depth:", classifier.max_depth)
print("Accuracy:", accuracy)


# Decision boundary

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = classifier.predict(grid)

Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors="black"
)

plt.title("Decision Tree Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()


# =====================================
# DECISION TREE REGRESSION
# =====================================

print("\nMLForge - Decision Tree Regression")
print("-----------------------------------")

X_reg = np.linspace(0, 10, 100).reshape(-1, 1)

y_reg = np.sin(X_reg[:, 0]) + np.random.normal(
    0, 0.1, 100
)

regressor = DecisionTreeRegressor(
    max_depth=4,
    min_samples_leaf=3
)

regressor.fit(X_reg, y_reg)

reg_predictions = regressor.predict(X_reg)

mse = regressor.mse(y_reg, reg_predictions)

r2 = regressor.score(X_reg, y_reg)

print("Max Depth:", regressor.max_depth)
print("MSE:", mse)
print("R2 Score:", r2)


plt.figure(figsize=(8, 6))

plt.scatter(
    X_reg,
    y_reg,
    label="Actual Data"
)

plt.plot(
    X_reg,
    reg_predictions,
    label="Decision Tree Prediction",
    linewidth=2
)

plt.title("Decision Tree Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()

plt.show()