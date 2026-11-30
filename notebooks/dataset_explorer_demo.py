import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from algorithms.data.dataset_loader import DatasetLoader
from algorithms.data.dataset_explorer import DatasetExplorer


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

dataset_path = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "sample_students.csv"
)

loader = DatasetLoader()

df = loader.load_csv(dataset_path)

print("\nDATASET PREVIEW")
print("============================")

print(loader.preview(5))


# --------------------------------------------------
# 2. INITIALIZE DATASET EXPLORER
# --------------------------------------------------

explorer = DatasetExplorer(df)


# --------------------------------------------------
# 3. NUMERICAL ANALYSIS
# --------------------------------------------------

print("\nNUMERICAL STATISTICS")
print("============================")

print(explorer.describe_numeric())


# --------------------------------------------------
# 4. CATEGORICAL ANALYSIS
# --------------------------------------------------

print("\nCATEGORICAL STATISTICS")
print("============================")

categorical = explorer.categorical_summary()

for column, result in categorical.items():

    print(f"\nColumn: {column}")
    print(result)


# --------------------------------------------------
# 5. CORRELATION ANALYSIS
# --------------------------------------------------

correlation = explorer.correlation_matrix()

print("\nCORRELATION MATRIX")
print("============================")

print(correlation)


# --------------------------------------------------
# 6. MISSING VALUE ANALYSIS
# --------------------------------------------------

print("\nMISSING VALUE REPORT")
print("============================")

print(explorer.missing_value_report())


# --------------------------------------------------
# 7. DUPLICATE ANALYSIS
# --------------------------------------------------

print("\nDUPLICATE REPORT")
print("============================")

print(explorer.duplicate_report())


# --------------------------------------------------
# 8. OUTLIER ANALYSIS
# --------------------------------------------------

print("\nOUTLIER REPORT")
print("============================")

print(explorer.outlier_summary())


# --------------------------------------------------
# 9. QUALITY REPORT
# --------------------------------------------------

print("\nDATASET QUALITY REPORT")
print("============================")

for key, value in explorer.quality_report().items():

    print(f"{key}: {value}")


# --------------------------------------------------
# 10. NUMERICAL FEATURE DISTRIBUTIONS
# --------------------------------------------------

numeric_columns = explorer.get_numeric_columns()

for column in numeric_columns:

    plt.figure(figsize=(8, 5))

    plt.hist(
        df[column].dropna(),
        bins=20
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 11. BOXPLOT ANALYSIS
# --------------------------------------------------

for column in numeric_columns:

    plt.figure(figsize=(7, 4))

    plt.boxplot(
        df[column].dropna()
    )

    plt.title(f"Outlier Analysis: {column}")
    plt.ylabel(column)

    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 12. CORRELATION HEATMAP
# --------------------------------------------------

if not correlation.empty:

    plt.figure(figsize=(8, 6))

    plt.imshow(
        correlation,
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(
        label="Correlation Coefficient"
    )

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 13. CATEGORICAL FREQUENCY VISUALIZATION
# --------------------------------------------------

for column in explorer.get_categorical_columns():

    plt.figure(figsize=(9, 5))

    df[column].fillna("Missing").value_counts().plot(
        kind="bar"
    )

    plt.title(f"Category Distribution: {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.xticks(rotation=30, ha="right")

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()