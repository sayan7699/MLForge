import numpy as np
import matplotlib.pyplot as plt

from algorithms.preprocessing.simple_imputer import SimpleImputer


# Generate sample dataset
X = np.array([
    [22, 25000, 1],
    [25, np.nan, 3],
    [np.nan, 40000, 5],
    [30, 50000, np.nan],
    [35, 60000, 10],
    [40, 65000, 12],
    [45, np.nan, 15],
    [50, 80000, 18]
])

feature_names = ["Age", "Salary", "Experience"]

print("Original Dataset")
print("---------------------------")
print(X)

print("\nMissing Values Per Feature")
print("---------------------------")
print(np.isnan(X).sum(axis=0))


# Mean imputation
mean_imputer = SimpleImputer(strategy="mean")
X_mean = mean_imputer.fit_transform(X)

print("\nMean Imputation")
print("---------------------------")
print(X_mean)


# Median imputation
median_imputer = SimpleImputer(strategy="median")
X_median = median_imputer.fit_transform(X)

print("\nMedian Imputation")
print("---------------------------")
print(X_median)


# Constant imputation
constant_imputer = SimpleImputer(
    strategy="constant",
    fill_value=0
)

X_constant = constant_imputer.fit_transform(X)

print("\nConstant Imputation")
print("---------------------------")
print(X_constant)


# Visualization 1: Missing values
plt.figure(figsize=(10, 5))

plt.bar(
    feature_names,
    np.isnan(X).sum(axis=0)
)

plt.title("Missing Values Per Feature")
plt.ylabel("Number of Missing Values")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# Visualization 2: Compare imputation strategies
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

datasets = [
    X_mean,
    X_median,
    X_constant
]

titles = [
    "Mean Imputation",
    "Median Imputation",
    "Constant Imputation"
]

for ax, dataset, title in zip(axes, datasets, titles):

    ax.boxplot(dataset, tick_labels=feature_names)

    ax.set_title(title)
    ax.set_ylabel("Feature Values")
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()