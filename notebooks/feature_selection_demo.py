import numpy as np
import matplotlib.pyplot as plt

from algorithms.feature_selection.feature_selection import (
    VarianceThreshold,
    CorrelationSelector,
    SelectKBest
)


# ==================================================
# 1. GENERATE DATASET
# ==================================================

np.random.seed(42)

n_samples = 200

X1 = np.random.normal(50, 15, n_samples)

X2 = np.random.normal(30, 10, n_samples)

X3 = X1 * 2 + np.random.normal(0, 0.5, n_samples)

X4 = np.ones(n_samples) * 5

X5 = np.random.normal(0, 0.01, n_samples)

X = np.column_stack([
    X1,
    X2,
    X3,
    X4,
    X5
])

feature_names = [
    "Feature_1",
    "Feature_2",
    "Feature_3",
    "Constant_Feature",
    "Low_Variance"
]

# Classification target
y_class = (X1 + X2 > 80).astype(int)

# Regression target
y_reg = 3 * X1 + 2 * X2 + np.random.normal(
    0, 5, n_samples
)


print("Original Dataset Shape:", X.shape)


# ==================================================
# 2. VARIANCE THRESHOLD
# ==================================================

variance_selector = VarianceThreshold(
    threshold=0.01
)

X_variance = variance_selector.fit_transform(X)

variance_indices = variance_selector.get_support(
    indices=True
)

print("\nVARIANCE THRESHOLD")
print("-----------------------------")

print("Feature Variances:", variance_selector.variances_)

print("Selected Features:", [
    feature_names[i] for i in variance_indices
])

print("Output Shape:", X_variance.shape)


# ==================================================
# 3. CORRELATION SELECTION
# ==================================================

correlation_selector = CorrelationSelector(
    threshold=0.95
)

X_correlation = correlation_selector.fit_transform(X)

correlation_indices = correlation_selector.get_support(
    indices=True
)

print("\nCORRELATION SELECTION")
print("-----------------------------")

print("Correlation Matrix:")
print(correlation_selector.correlation_matrix_)

print("Selected Features:", [
    feature_names[i] for i in correlation_indices
])

print("Output Shape:", X_correlation.shape)


# ==================================================
# 4. SELECT KBEST CLASSIFICATION
# ==================================================

class_selector = SelectKBest(
    k=2,
    score_func="f_classif"
)

X_class_selected = class_selector.fit_transform(
    X,
    y_class
)

class_indices = class_selector.get_support(
    indices=True
)

print("\nSELECT KBEST - CLASSIFICATION")
print("-----------------------------")

print("Scores:", class_selector.scores_)

print("Selected Features:", [
    feature_names[i] for i in class_indices
])

print("Output Shape:", X_class_selected.shape)


# ==================================================
# 5. SELECT KBEST REGRESSION
# ==================================================

reg_selector = SelectKBest(
    k=2,
    score_func="f_regression"
)

X_reg_selected = reg_selector.fit_transform(
    X,
    y_reg
)

reg_indices = reg_selector.get_support(
    indices=True
)

print("\nSELECT KBEST - REGRESSION")
print("-----------------------------")

print("Scores:", reg_selector.scores_)

print("Selected Features:", [
    feature_names[i] for i in reg_indices
])

print("Output Shape:", X_reg_selected.shape)


# ==================================================
# 6. VISUALIZE FEATURE VARIANCE
# ==================================================

plt.figure(figsize=(10, 5))

plt.bar(
    feature_names,
    variance_selector.variances_
)

plt.title("Feature Variance Analysis")
plt.xlabel("Features")
plt.ylabel("Variance")

plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ==================================================
# 7. CORRELATION HEATMAP
# ==================================================

plt.figure(figsize=(8, 6))

plt.imshow(
    correlation_selector.correlation_matrix_,
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(feature_names)),
    feature_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(feature_names)),
    feature_names
)

plt.title("Feature Correlation Matrix")

plt.tight_layout()
plt.show()


# ==================================================
# 8. CLASSIFICATION FEATURE SCORES
# ==================================================

plt.figure(figsize=(10, 5))

plt.bar(
    feature_names,
    class_selector.scores_
)

plt.title("ANOVA F-Statistics - Classification")
plt.xlabel("Features")
plt.ylabel("F-Score")

plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ==================================================
# 9. REGRESSION FEATURE SCORES
# ==================================================

plt.figure(figsize=(10, 5))

plt.bar(
    feature_names,
    reg_selector.scores_
)

plt.title("F-Statistics - Regression")
plt.xlabel("Features")
plt.ylabel("F-Score")

plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()