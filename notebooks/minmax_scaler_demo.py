import numpy as np
import matplotlib.pyplot as plt

from algorithms.preprocessing.minmax_scaler import MinMaxScaler


# Generate sample dataset
np.random.seed(42)

height = np.random.normal(170, 10, 200)
weight = np.random.normal(70, 15, 200)
income = np.random.normal(50000, 12000, 200)

X = np.column_stack((height, weight, income))

feature_names = ["Height", "Weight", "Income"]


# Apply MinMaxScaler
scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)


# Display statistics
print("Original Dataset")
print("-------------------------")

print("Minimum:", np.min(X, axis=0))
print("Maximum:", np.max(X, axis=0))


print("\nScaled Dataset")
print("-------------------------")

print("Minimum:", np.min(X_scaled, axis=0))
print("Maximum:", np.max(X_scaled, axis=0))


# Original data visualization
plt.figure(figsize=(10, 5))

plt.boxplot(X, tick_labels=feature_names)

plt.title("Original Dataset")
plt.ylabel("Original Feature Values")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Scaled data visualization
plt.figure(figsize=(10, 5))

plt.boxplot(X_scaled, tick_labels=feature_names)

plt.title("MinMax Scaled Dataset")
plt.ylabel("Scaled Feature Values")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Distribution visualization
plt.figure(figsize=(10, 5))

for i, name in enumerate(feature_names):

    plt.hist(
        X_scaled[:, i],
        bins=20,
        alpha=0.5,
        label=name
    )

plt.title("Feature Distribution After MinMax Scaling")
plt.xlabel("Scaled Values")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()