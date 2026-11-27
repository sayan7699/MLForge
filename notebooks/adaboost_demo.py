import numpy as np
import matplotlib.pyplot as plt

from algorithms.ensemble.adaboost import AdaBoostClassifier


rng = np.random.default_rng(42)

# Generate dataset

X1 = rng.normal(
    loc=[2, 2],
    scale=0.8,
    size=(100, 2)
)

X2 = rng.normal(
    loc=[4, 4],
    scale=0.8,
    size=(100, 2)
)

X = np.vstack([X1, X2])

y = np.array([0] * 100 + [1] * 100)

# Train AdaBoost

model = AdaBoostClassifier(n_estimators=30)

model.fit(X, y)

predictions = model.predict(X)

print("Training Accuracy:", model.score(X, y))

print("Number of estimators:", len(model.estimators_))

# Decision boundary

xx, yy = np.meshgrid(
    np.linspace(0, 6, 200),
    np.linspace(0, 6, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = model.predict(grid).reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors="black"
)

plt.title("AdaBoost Classification Decision Boundary")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

# Training error curve

plt.figure(figsize=(8, 5))

plt.plot(
    range(1, len(model.training_error_) + 1),
    model.training_error_,
    marker="o"
)

plt.xlabel("Number of Weak Learners")
plt.ylabel("Training Error")

plt.title("AdaBoost Training Error")

plt.grid(True)

plt.show()