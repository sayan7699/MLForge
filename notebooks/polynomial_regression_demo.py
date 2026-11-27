import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.polynomial_regression import PolynomialRegression


# Generate synthetic dataset
np.random.seed(42)

X = np.linspace(-5, 5, 100)

y = 2 + 1.5 * X - 0.8 * X ** 2 + np.random.randn(100) * 2

# Train model
model = PolynomialRegression(
    degree=2,
    learning_rate=0.05,
    n_iterations=3000
)

model.fit(X, y)

# Predictions
predictions = model.predict(X)

# Evaluation
print("MLForge - Polynomial Regression")
print("--------------------------------")
print("Degree:", model.degree)
print("Weights:", model.weights)
print("Bias:", model.bias)
print("MSE:", model.mse(y, predictions))
print("R2 Score:", model.score(X, y))


# Sort data for plotting
sorted_indices = np.argsort(X)

X_sorted = X[sorted_indices]
predictions_sorted = predictions[sorted_indices]

# Regression visualization
plt.figure(figsize=(10, 6))

plt.scatter(X, y, label="Actual Data")

plt.plot(
    X_sorted,
    predictions_sorted,
    label="Polynomial Regression"
)

plt.xlabel("Input Feature")
plt.ylabel("Target")
plt.title("MLForge - Polynomial Regression")

plt.legend()
plt.show()


# Loss visualization
plt.figure(figsize=(10, 5))

plt.plot(model.loss_history)

plt.xlabel("Iterations")
plt.ylabel("MSE Loss")

plt.title("Polynomial Regression - Gradient Descent")

plt.show()