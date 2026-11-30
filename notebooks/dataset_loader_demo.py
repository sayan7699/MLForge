import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from algorithms.data.dataset_loader import DatasetLoader


# --------------------------------------------------
# 1. GENERATE SAMPLE DATASET
# --------------------------------------------------

np.random.seed(42)

n_samples = 200

data = pd.DataFrame({

    "Age": np.random.randint(
        20, 50, n_samples
    ),

    "Salary": np.random.randint(
        20000, 100000, n_samples
    ),

    "Experience": np.random.randint(
        0, 20, n_samples
    ),

    "Department": np.random.choice(
        ["Mining", "Computer Science", "Mechanical", "Electrical"],
        n_samples
    ),

    "Selected": np.random.choice(
        [0, 1],
        n_samples
    )
})


# Introduce missing values
data.loc[5, "Salary"] = np.nan
data.loc[10, "Age"] = np.nan
data.loc[15, "Experience"] = np.nan


# Save CSV
dataset_path = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "sample_students.csv"
)

dataset_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

data.to_csv(
    dataset_path,
    index=False
)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

loader = DatasetLoader()

df = loader.load_csv(dataset_path)

print("\nDATASET LOADED")
print("============================")

print(df.head())


# --------------------------------------------------
# 3. DATASET INFORMATION
# --------------------------------------------------

summary = loader.get_summary()

print("\nDATASET SUMMARY")
print("============================")

for key, value in summary.items():

    print(f"{key}: {value}")


# --------------------------------------------------
# 4. NUMERICAL AND CATEGORICAL FEATURES
# --------------------------------------------------

print("\nNUMERICAL FEATURES")
print("============================")

print(loader.get_numeric_columns())


print("\nCATEGORICAL FEATURES")
print("============================")

print(loader.get_categorical_columns())


# --------------------------------------------------
# 5. MISSING VALUES
# --------------------------------------------------

print("\nMISSING VALUES")
print("============================")

print(loader.get_missing_values())


# --------------------------------------------------
# 6. FEATURE AND TARGET EXTRACTION
# --------------------------------------------------

X, y = loader.get_features_target(
    target_column="Selected"
)

print("\nFEATURE MATRIX")
print("============================")

print(X[:5])

print("Feature shape:", X.shape)


print("\nTARGET VECTOR")
print("============================")

print(y[:5])

print("Target shape:", y.shape)


# --------------------------------------------------
# 7. VISUALIZATION - MISSING VALUES
# --------------------------------------------------

missing = loader.get_missing_values()

plt.figure(figsize=(9, 5))

plt.bar(
    missing.keys(),
    missing.values()
)

plt.title("Missing Values Per Column")
plt.xlabel("Features")
plt.ylabel("Missing Values")

plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 8. VISUALIZATION - FEATURE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.hist(
    df["Age"].dropna(),
    bins=15
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# --------------------------------------------------
# 9. VISUALIZATION - CORRELATION
# --------------------------------------------------

numeric_data = df.select_dtypes(
    include=np.number
)

correlation = numeric_data.corr()

plt.figure(figsize=(8, 6))

plt.imshow(
    correlation,
    aspect="auto"
)

plt.colorbar(
    label="Correlation"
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

plt.title("Feature Correlation Matrix")

plt.tight_layout()
plt.show()