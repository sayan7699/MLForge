import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithms.preprocessing.pipeline import PreprocessingPipeline

from algorithms.preprocessing.simple_imputer import SimpleImputer
from algorithms.preprocessing.standard_scaler import StandardScaler
from algorithms.preprocessing.minmax_scaler import MinMaxScaler


# ==========================================
# 1. Generate Sample Dataset
# ==========================================

np.random.seed(42)

data = pd.DataFrame({
    "Age": [22, 25, 28, np.nan, 35, 40, 45, 50],
    "Salary": [
        25000, 30000, 35000, 40000,
        np.nan, 55000, 60000, 70000
    ],
    "Experience": [1, 2, 3, 4, 5, 8, 10, 12]
})

print("\nOriginal Dataset:")
print(data)


# ==========================================
# 2. Create Preprocessing Pipeline
# ==========================================

pipeline = PreprocessingPipeline([
    (
        "imputer",
        SimpleImputer(strategy="mean")
    ),
    (
        "standard_scaler",
        StandardScaler()
    ),
    (
        "minmax_scaler",
        MinMaxScaler(feature_range=(0, 1))
    )
])


# ==========================================
# 3. Fit and Transform
# ==========================================

processed_data = pipeline.fit_transform(data)

processed_df = pd.DataFrame(
    processed_data,
    columns=data.columns
)

print("\nProcessed Dataset:")
print(processed_df)


# ==========================================
# 4. Pipeline Information
# ==========================================

print("\nPipeline:")
print(pipeline)

print("\nPipeline Steps:")

for name, transformer in pipeline.named_steps.items():
    print(f"{name}: {transformer.__class__.__name__}")


# ==========================================
# 5. Pipeline Parameters
# ==========================================

print("\nPipeline Parameters:")

for key, value in pipeline.get_params().items():
    print(f"{key}: {value}")


# ==========================================
# 6. Visualization
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Original data
axes[0].boxplot(
    data.fillna(data.mean()).values,
    tick_labels=data.columns
)

axes[0].set_title("Original Dataset")
axes[0].set_ylabel("Feature Values")
axes[0].grid(axis="y", alpha=0.3)

# Processed data
axes[1].boxplot(
    processed_df.values,
    tick_labels=processed_df.columns
)

axes[1].set_title("Processed Dataset")
axes[1].set_ylabel("Scaled Values")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()


# ==========================================
# 7. Transform New Data
# ==========================================

new_data = pd.DataFrame({
    "Age": [27, 38],
    "Salary": [32000, 48000],
    "Experience": [3, 7]
})

new_processed_data = pipeline.transform(new_data)

print("\nNew Data:")
print(new_data)

print("\nTransformed New Data:")
print(pd.DataFrame(
    new_processed_data,
    columns=new_data.columns
))