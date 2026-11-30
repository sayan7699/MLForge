import numpy as np
import matplotlib.pyplot as plt

from algorithms.preprocessing.label_encoder import LabelEncoder


# Sample categorical dataset
departments = np.array([
    "Mining",
    "Computer Science",
    "Mechanical",
    "Mining",
    "Electrical",
    "Computer Science",
    "Mechanical",
    "Mining",
    "Electrical"
])


# Initialize encoder
encoder = LabelEncoder()

encoded_departments = encoder.fit_transform(departments)


# Display results
print("Original Categories")
print("----------------------------")
print(departments)


print("\nUnique Classes")
print("----------------------------")
print(encoder.classes_)


print("\nCategory Mapping")
print("----------------------------")
print(encoder.get_mapping())


print("\nEncoded Categories")
print("----------------------------")
print(encoded_departments)


# Reverse transformation
decoded_departments = encoder.inverse_transform(
    encoded_departments
)

print("\nDecoded Categories")
print("----------------------------")
print(decoded_departments)


# Visualization 1: Category distribution
unique, counts = np.unique(
    departments,
    return_counts=True
)

plt.figure(figsize=(9, 5))

plt.bar(unique, counts)

plt.title("Original Categorical Distribution")
plt.xlabel("Department")
plt.ylabel("Frequency")
plt.xticks(rotation=20)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# Visualization 2: Encoded labels
plt.figure(figsize=(10, 5))

plt.scatter(
    np.arange(len(encoded_departments)),
    encoded_departments
)

plt.title("Label Encoded Representation")
plt.xlabel("Sample Index")
plt.ylabel("Encoded Category")

plt.yticks(
    range(encoder.n_classes_),
    encoder.classes_
)

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()