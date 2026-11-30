import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithms.data.data_preparation import DataPreparer


# ----------------------------------
# Generate sample classification data
# ----------------------------------

np.random.seed(42)

n_samples = 200

data = pd.DataFrame({
    "Age": np.random.randint(18, 60, n_samples),
    "Salary": np.random.randint(20000, 100000, n_samples),
    "Experience": np.random.randint(0, 20, n_samples),
    "Target": np.random.choice(
        [0, 1],
        size=n_samples,
        p=[0.75, 0.25]
    )
})

print("\nOriginal Dataset:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)


# ----------------------------------
# Train/Test Preparation
# ----------------------------------

preparer = DataPreparer(
    test_size=0.2,
    shuffle=True,
    random_state=42,
    stratify=True
)

X_train, X_test, y_train, y_test = preparer.split(
    data,
    target_column="Target"
)


# ----------------------------------
# Display Results
# ----------------------------------

print("\nTraining Features:")
print(X_train.head())

print("\nTesting Features:")
print(X_test.head())

print("\nTraining Target Distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting Target Distribution:")
print(y_test.value_counts(normalize=True))


# ----------------------------------
# Split Summary
# ----------------------------------

print("\nSplit Summary:")

summary = preparer.get_split_summary()

for key, value in summary.items():
    print(f"{key}: {value}")


# ----------------------------------
# Visualization
# ----------------------------------

labels = ["Training Set", "Testing Set"]

train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

classes = sorted(data["Target"].unique())

x = np.arange(len(classes))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width / 2,
    [train_counts.get(c, 0) for c in classes],
    width,
    label="Training"
)

plt.bar(
    x + width / 2,
    [test_counts.get(c, 0) for c in classes],
    width,
    label="Testing"
)

plt.xlabel("Target Classes")
plt.ylabel("Number of Samples")
plt.title("Train/Test Class Distribution")

plt.xticks(x, classes)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ----------------------------------
# Dataset Split Visualization
# ----------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    labels,
    [len(X_train), len(X_test)]
)

plt.title("Training vs Testing Dataset Size")
plt.ylabel("Number of Samples")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()