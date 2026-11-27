import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.linear_regression import LinearRegression


# Generate sample dataset
np.random.seed(42)

X = 2 * np.random.rand(100, 1)
y = 4 + 3 * X[:, 0] + np.random.randn(100)

# Train model
model = LinearRegression(
    learning_rate=0.01,
    n_iterations=1000
)

model.fit(X, y)

# Predictions
predictions = model.predict(X)

# Results
print("Model Parameters:", model.get_params())
print("Mean Squared Error:", model.mse(y, predictions))
print("R2 Score:", model.score(X, y))

# Visualize regression
plt.scatter(X, y, label="Actual Data")
plt.plot(X, predictions, label="Regression Line")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("MLForge - Linear Regression")
plt.legend()
plt.show()

# Visualize loss
plt.plot(model.loss_history)

plt.xlabel("Iterations")
plt.ylabel("MSE Loss")
plt.title("Gradient Descent Convergence")
plt.show()