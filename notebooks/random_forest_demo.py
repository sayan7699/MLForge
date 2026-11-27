import numpy as np
import matplotlib.pyplot as plt

from algorithms.ensemble.random_forest import (
    RandomForestClassifier,
    RandomForestRegressor
)


# =========================================
# RANDOM FOREST CLASSIFICATION
# =========================================

print("MLForge - Random Forest Classification")
print("---------------------------------------")

np.random.seed(42)

class_0 = np.random.randn(100, 2) + [2, 2]
class_1 = np.random.randn(100, 2) + [5, 5]

X = np.vstack((class_0, class_1))
y = np.array([0] * 100 + [1] * 100)

classifier = RandomForestClassifier(
    n_estimators=20,
    max_depth=5,
    max_features="sqrt",
    random_state=42
)

classifier.fit(X, y)

predictions = classifier.predict(X)

print("Number of Trees:", classifier.n_estimators)
print("Accuracy:", classifier.score(X, y))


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

plt.title("Random Forest Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


# =========================================
# RANDOM FOREST REGRESSION
# =========================================

print("\nMLForge - Random Forest Regression")
print("-----------------------------------")

X_reg = np.linspace(0, 10, 150).reshape(-1, 1)

y_reg = (
    np.sin(X_reg[:, 0])
    + np.random.normal(0, 0.1, 150)
)

regressor = RandomForestRegressor(
    n_estimators=20,
    max_depth=6,
    max_features="sqrt",
    random_state=42
)

regressor.fit(X_reg, y_reg)

reg_predictions = regressor.predict(X_reg)

print("Number of Trees:", regressor.n_estimators)
print("MSE:", regressor.mse(y_reg, reg_predictions))
print("R2 Score:", regressor.score(X_reg, y_reg))

plt.figure(figsize=(8, 6))

plt.scatter(
    X_reg[:, 0],
    y_reg,
    label="Actual Data"
)

plt.plot(
    X_reg[:, 0],
    reg_predictions,
    label="Random Forest Prediction",
    linewidth=2
)

plt.title("Random Forest Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.show()