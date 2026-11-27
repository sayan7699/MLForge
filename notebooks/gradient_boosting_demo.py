import numpy as np
import matplotlib.pyplot as plt

from algorithms.ensemble.gradient_boosting import (
    GradientBoostingRegressor
)

from algorithms.supervised.decision_tree import (
    DecisionTreeRegressor
)


rng = np.random.default_rng(42)

# Generate nonlinear dataset

X = np.linspace(0, 10, 200).reshape(-1, 1)

y = (
    2 * X.ravel()
    + np.sin(2 * X.ravel())
    + rng.normal(0, 0.5, 200)
)

# Train a single Decision Tree

tree = DecisionTreeRegressor(max_depth=3)

tree.fit(X, y)

tree_predictions = tree.predict(X)

# Train Gradient Boosting

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3
)

model.fit(X, y)

boosting_predictions = model.predict(X)

# Print results

print("Gradient Boosting R2 Score:", model.score(X, y))

print("Number of estimators:", len(model.estimators_))

print("Initial prediction:", model.init_prediction_)

print("Final training MSE:", model.train_score_[-1])

# Compare predictions

plt.figure(figsize=(11, 6))

plt.scatter(
    X.ravel(),
    y,
    label="Actual Data",
    alpha=0.5
)

plt.plot(
    X.ravel(),
    tree_predictions,
    label="Single Decision Tree"
)

plt.plot(
    X.ravel(),
    boosting_predictions,
    label="Gradient Boosting"
)

plt.title("Decision Tree vs Gradient Boosting")

plt.xlabel("Feature")
plt.ylabel("Target")

plt.legend()
plt.grid(True)

plt.show()

# Training loss curve

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(model.train_score_) + 1),
    model.train_score_
)

plt.title("Gradient Boosting Training Loss")

plt.xlabel("Number of Estimators")
plt.ylabel("Mean Squared Error")

plt.grid(True)

plt.show()