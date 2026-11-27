import numpy as np
import matplotlib.pyplot as plt

from algorithms.evaluation.roc_auc import (
    roc_curve,
    roc_auc_score
)


rng = np.random.default_rng(42)

# Generate actual labels

y_true = np.array(
    [0] * 100 + [1] * 100
)

# Generate prediction probabilities

negative_scores = rng.normal(
    loc=0.3,
    scale=0.15,
    size=100
)

positive_scores = rng.normal(
    loc=0.7,
    scale=0.15,
    size=100
)

y_score = np.concatenate([
    negative_scores,
    positive_scores
])

y_score = np.clip(y_score, 0, 1)

# Calculate ROC curve

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_score
)

# Calculate AUC

roc_auc = roc_auc_score(
    y_true,
    y_score
)

print("ROC AUC Score:", round(roc_auc, 4))

print("Number of thresholds:", len(thresholds))

# Plot ROC curve

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {roc_auc:.3f})"
)

# Random classifier reference

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.grid(True)

plt.show()