import numpy as np
import matplotlib.pyplot as plt

from algorithms.evaluation.regression_metrics import (
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    regression_report
)


rng = np.random.default_rng(42)

# Generate actual values

y_true = np.linspace(10, 100, 100)

# Generate predictions

y_pred = y_true + rng.normal(
    loc=0,
    scale=5,
    size=100
)

# Calculate evaluation metrics

report = regression_report(y_true, y_pred)

print("\nREGRESSION EVALUATION REPORT")
print("============================")

for metric, value in report.items():

    print(f"{metric}: {value:.4f}")


# Calculate individual metrics

mse = mean_squared_error(y_true, y_pred)

rmse = root_mean_squared_error(y_true, y_pred)

mae = mean_absolute_error(y_true, y_pred)

r2 = r2_score(y_true, y_pred)


# Actual vs predicted visualization

plt.figure(figsize=(9, 6))

plt.scatter(
    y_true,
    y_pred,
    label="Predictions"
)

plt.plot(
    [y_true.min(), y_true.max()],
    [y_true.min(), y_true.max()],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Values")

plt.ylabel("Predicted Values")

plt.title("Actual vs Predicted Values")

plt.legend()

plt.grid(True)

plt.show()


# Error visualization

errors = y_true - y_pred

plt.figure(figsize=(9, 5))

plt.hist(errors, bins=20)

plt.xlabel("Prediction Error")

plt.ylabel("Frequency")

plt.title("Distribution of Prediction Errors")

plt.grid(True)

plt.show()


# Metrics visualization

metric_names = ["MSE", "RMSE", "MAE"]

metric_values = [mse, rmse, mae]

plt.figure(figsize=(8, 5))

plt.bar(metric_names, metric_values)

plt.ylabel("Error Value")

plt.title("Regression Error Metrics")

plt.grid(axis="y")

plt.show()


print("\nR2 Score:", round(r2, 4))