import numpy as np
import matplotlib.pyplot as plt

from algorithms.preprocessing.onehot_encoder import OneHotEncoder


# Sample dataset
X = np.array([
    ["Mining", "Dhanbad"],
    ["Computer Science", "Kolkata"],
    ["Mechanical", "Delhi"],
    ["Mining", "Kolkata"],
    ["Electrical", "Dhanbad"],
    ["Computer Science", "Delhi"],
    ["Mechanical", "Kolkata"],
    ["Mining", "Dhanbad"]
])


# Initialize encoder
encoder = OneHotEncoder()

X_encoded = encoder.fit_transform(X)


# Display original dataset
print("Original Dataset")
print("-----------------------------")
print(X)


# Display discovered categories
print("\nDiscovered Categories")
print("-----------------------------")

for i, categories in enumerate(encoder.categories_):

    print(f"Feature {i}: {categories}")


# Display encoded dataset
feature_names = encoder.get_feature_names_out(
    ["Department", "Location"]
)

print("\nGenerated Feature Names")
print("-----------------------------")
print(feature_names)


print("\nEncoded Dataset")
print("-----------------------------")

print(X_encoded)


# Display reconstructed dataset
X_decoded = encoder.inverse_transform(X_encoded)

print("\nInverse Transformed Dataset")
print("-----------------------------")
print(X_decoded)


# Visualization 1: Encoded matrix
plt.figure(figsize=(12, 6))

plt.imshow(X_encoded, aspect="auto")

plt.colorbar(label="Encoded Value")

plt.xticks(
    range(len(feature_names)),
    feature_names,
    rotation=45,
    ha="right"
)

plt.yticks(range(len(X)), range(1, len(X) + 1))

plt.title("One-Hot Encoded Feature Matrix")
plt.xlabel("Encoded Features")
plt.ylabel("Sample Index")

plt.tight_layout()
plt.show()


# Visualization 2: Category frequency
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for i, ax in enumerate(axes):

    categories, counts = np.unique(
        X[:, i],
        return_counts=True
    )

    ax.bar(categories, counts)

    ax.set_title(
        ["Department Distribution", "Location Distribution"][i]
    )

    ax.set_ylabel("Frequency")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()