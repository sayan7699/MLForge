import numpy as np
import matplotlib.pyplot as plt

from algorithms.supervised.naive_bayes import (
    GaussianNB,
    MultinomialNB
)


# =====================================
# GAUSSIAN NAIVE BAYES
# =====================================

print("MLForge - Gaussian Naive Bayes")
print("--------------------------------")

np.random.seed(42)

class_0 = np.random.randn(80, 2) + [2, 2]
class_1 = np.random.randn(80, 2) + [5, 5]

X = np.vstack((class_0, class_1))

y = np.array([0] * 80 + [1] * 80)

model = GaussianNB(var_smoothing=1e-9)

model.fit(X, y)

predictions = model.predict(X)

print("Accuracy:", model.score(X, y))

# Decision boundary

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]

Z = model.predict(grid).reshape(xx.shape)

plt.figure(figsize=(8, 6))

plt.contourf(xx, yy, Z, alpha=0.3)

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    edgecolors="black"
)

plt.title("Gaussian Naive Bayes Classification")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()


# =====================================
# MULTINOMIAL NAIVE BAYES
# =====================================

print("\nMLForge - Multinomial Naive Bayes")
print("----------------------------------")

# Simulated word-frequency dataset
# Feature 1: Sports-related words
# Feature 2: Technology-related words

X_text = np.array([
    [8, 1],
    [7, 2],
    [9, 1],
    [6, 2],
    [1, 8],
    [2, 7],
    [1, 9],
    [2, 6]
])

y_text = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1
])

text_model = MultinomialNB(alpha=1.0)

text_model.fit(X_text, y_text)

text_predictions = text_model.predict(X_text)

print("Accuracy:", text_model.score(X_text, y_text))

plt.figure(figsize=(8, 6))

plt.scatter(
    X_text[:, 0],
    X_text[:, 1],
    c=y_text,
    s=100,
    edgecolors="black"
)

for i, label in enumerate(y_text):
    plt.annotate(
        f"Class {label}",
        (X_text[i, 0], X_text[i, 1])
    )

plt.title("Multinomial Naive Bayes - Word Frequency")
plt.xlabel("Sports Word Frequency")
plt.ylabel("Technology Word Frequency")
plt.show()