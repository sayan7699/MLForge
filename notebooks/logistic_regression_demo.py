import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.logistic_regression import LogisticRegression


# Generate synthetic classification dataset
np.random.seed(42)

class_0 = np.random.randn(100, 2) + [-2, -2]
class_1 = np.random.randn(100, 2) + [2, 2]

X = np.vstack((class_0, class_1))

y = np.array([0] * 100 + [1] * 100)


# Train Logistic Regression
model = LogisticRegression(
    learning_rate=0.1,
    n_iterations=3000
)

model.fit(X, y)


# Predictions
predictions = model.predict(X)

probabilities = model.predict_proba(X)


# Evaluation
accuracy = model.score(X, y)

print("MLForge - Logistic Regression")
print("--------------------------------")
print("Weights:", model.weights)
print("Bias:", model.bias)
print("Accuracy:", accuracy)
print("Average Probability:", np.mean(probabilities))


# Decision boundary visualization
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = model.predict_proba(grid)

Z = Z.reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(xx, yy, Z, levels=20, alpha=0.3)

plt.contour(
    xx,
    yy,
    Z,
    levels=[0.5],
    colors="black"
)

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
plt.title("MLForge - Logistic Regression Decision Boundary")

plt.legend()
plt.show()


# Training loss visualization
plt.figure(figsize=(9, 5))

plt.plot(model.loss_history)

plt.xlabel("Iterations")
plt.ylabel("Binary Cross-Entropy Loss")

plt.title("Logistic Regression - Training Loss")

plt.show()