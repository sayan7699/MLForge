import numpy as np
import matplotlib.pyplot as plt

from algorithms.evaluation.classification_metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Actual and predicted labels

y_true = np.array([
    1, 0, 1, 1, 0, 1,
    0, 1, 0, 1, 1, 0
])

y_pred = np.array([
    1, 0, 0, 1, 0, 1,
    1, 1, 0, 1, 0, 0
])


# Calculate evaluation metrics

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(y_true, y_pred)

recall = recall_score(y_true, y_pred)

f1 = f1_score(y_true, y_pred)


print("CLASSIFICATION REPORT")
print("---------------------")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))


# Calculate confusion matrix

matrix = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(matrix)


# Visualize metrics

metric_names = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

metric_values = [
    accuracy,
    precision,
    recall,
    f1
]

plt.figure(figsize=(9, 5))

plt.bar(metric_names, metric_values)

plt.ylim(0, 1.1)

plt.ylabel("Score")
plt.title("Classification Evaluation Metrics")

plt.grid(axis="y")

plt.show()


# Visualize confusion matrix

plt.figure(figsize=(6, 5))

plt.imshow(matrix)

plt.colorbar()

plt.xticks([0, 1], ["Predicted 0", "Predicted 1"])
plt.yticks([0, 1], ["Actual 0", "Actual 1"])

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            str(matrix[i, j]),
            ha="center",
            va="center"
        )

plt.title("Confusion Matrix")

plt.show()