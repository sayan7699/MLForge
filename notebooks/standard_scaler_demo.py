import numpy as np
import matplotlib.pyplot as plt

from algorithms.preprocessing.standard_scaler import StandardScaler


# Generate sample dataset
np.random.seed(42)

height = np.random.normal(170, 10, 200)
weight = np.random.normal(70, 15, 200)
income = np.random.normal(50000, 12000, 200)

X = np.column_stack((height, weight, income))

feature_names = ["Height", "Weight", "Income"]


# Apply StandardScaler
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# Display statistics
print("Original Dataset Statistics")
print("--------------------------------")

print("Mean:", np.mean(X, axis=0))
print("Standard Deviation:", np.std(X, axis=0))


print("\nStandardized Dataset Statistics")
print("--------------------------------")

print("Mean:", np.mean(X_scaled, axis=0))
print("Standard Deviation:", np.std(X_scaled, axis=0))


# Visualization 1: Original dataset
plt.figure(figsize=(10, 5))

plt.boxplot(X, tick_labels=feature_names)

plt.title("Original Dataset")
plt.ylabel("Feature Values")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Visualization 2: Standardized dataset
plt.figure(figsize=(10, 5))

plt.boxplot(X_scaled, tick_labels=feature_names)

plt.title("Standardized Dataset")
plt.ylabel("Standardized Values")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Visualization 3: Distribution comparison
plt.figure(figsize=(10, 5))

for i, name in enumerate(feature_names):

    plt.hist(
        X_scaled[:, i],
        bins=20,
        alpha=0.5,
        label=name
    )

plt.title("Feature Distributions After Standardization")
plt.xlabel("Standardized Values")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()