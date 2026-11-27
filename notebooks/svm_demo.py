import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.svm import SVMClassifier


np.random.seed(42)


# =========================================
# DATASET 1: LINEAR CLASSIFICATION
# =========================================

print("MLForge - Linear SVM")
print("--------------------")

class_0 = np.random.randn(60, 2) + [2, 2]
class_1 = np.random.randn(60, 2) + [5, 5]

X = np.vstack((class_0, class_1))

y = np.array([0] * 60 + [1] * 60)

linear_svm = SVMClassifier(
    C=1.0,
    kernel="linear",
    random_state=42
)

linear_svm.fit(X, y)

print("Kernel:", linear_svm.kernel)
print("Accuracy:", linear_svm.score(X, y))
print("Support Vectors:", linear_svm.n_support_)


# Decision boundary

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = linear_svm.predict(grid).reshape(xx.shape)

plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors="black"
)

plt.title("Linear SVM Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


# =========================================
# DATASET 2: NONLINEAR CLASSIFICATION
# =========================================

print("\nMLForge - RBF Kernel SVM")
print("------------------------")

angles = np.random.uniform(0, 2 * np.pi, 100)

inner_radius = np.random.uniform(0, 1, 100)

outer_radius = np.random.uniform(2, 3, 100)

inner = np.column_stack((
    inner_radius * np.cos(angles),
    inner_radius * np.sin(angles)
))

outer = np.column_stack((
    outer_radius * np.cos(angles),
    outer_radius * np.sin(angles)
))

X_nonlinear = np.vstack((inner, outer))

y_nonlinear = np.array([0] * 100 + [1] * 100)

rbf_svm = SVMClassifier(
    C=10,
    kernel="rbf",
    gamma=0.5,
    random_state=42
)

rbf_svm.fit(X_nonlinear, y_nonlinear)

print("Kernel:", rbf_svm.kernel)
print("Accuracy:", rbf_svm.score(X_nonlinear, y_nonlinear))
print("Support Vectors:", rbf_svm.n_support_)


xx, yy = np.meshgrid(
    np.linspace(-4, 4, 150),
    np.linspace(-4, 4, 150)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = rbf_svm.predict(grid).reshape(xx.shape)

plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X_nonlinear[:, 0],
    X_nonlinear[:, 1],
    c=y_nonlinear,
    edgecolors="black"
)

plt.title("RBF Kernel SVM Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


# =========================================
# DATASET 3: POLYNOMIAL KERNEL
# =========================================

print("\nMLForge - Polynomial Kernel SVM")
print("--------------------------------")

poly_svm = SVMClassifier(
    C=1.0,
    kernel="poly",
    degree=3,
    random_state=42
)

poly_svm.fit(X, y)

print("Kernel:", poly_svm.kernel)
print("Degree:", poly_svm.degree)
print("Accuracy:", poly_svm.score(X, y))