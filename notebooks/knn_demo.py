import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.knn import KNNClassifier, KNNRegressor


# ======================================
# KNN CLASSIFICATION
# ======================================

np.random.seed(42)

class_0 = np.random.randn(50, 2) + [-2, -2]
class_1 = np.random.randn(50, 2) + [2, 2]

X = np.vstack((class_0, class_1))

y = np.array([0] * 50 + [1] * 50)

classifier = KNNClassifier(k=5)

classifier.fit(X, y)

accuracy = classifier.score(X, y)

print("MLForge - KNN Classification")
print("--------------------------------")
print("K:", classifier.k)
print("Accuracy:", accuracy)


# Create decision boundary
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = classifier.predict(grid)

Z = Z.reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X[y == 0, 0],
    X[y == 0, 1],
    label="Class 0"
)

plt.scatter(
    X[y == 1, 0],
    X[y == 1, 1],
    label="Class 1"
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.title("MLForge - KNN Classification")

plt.legend()
plt.show()


# ======================================
# KNN REGRESSION
# ======================================

X_reg = np.linspace(0, 10, 50)

y_reg = 2 * X_reg + np.sin(X_reg) * 3

regressor = KNNRegressor(k=5)

regressor.fit(X_reg, y_reg)

X_test = np.linspace(0, 10, 200)

predictions = regressor.predict(X_test)

print("\nMLForge - KNN Regression")
print("--------------------------------")
print("K:", regressor.k)
print("MSE:", regressor.mse(
    y_reg,
    regressor.predict(X_reg)
))


plt.figure(figsize=(9, 6))

plt.scatter(X_reg, y_reg, label="Actual Data")

plt.plot(
    X_test,
    predictions,
    label="KNN Regression"
)

plt.xlabel("Input Feature")
plt.ylabel("Target")

plt.title("MLForge - KNN Regression")

plt.legend()
plt.show()