import numpy as np
import pandas as pd


class DatasetExplorer:
    """
    Exploratory Data Analysis engine.

    Features:
        - Numerical descriptive statistics
        - Categorical frequency analysis
        - Correlation analysis
        - Missing-value analysis
        - Duplicate detection
        - IQR-based outlier detection
        - Dataset quality report
    """

    def __init__(self, data):

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if data.empty:
            raise ValueError("Dataset cannot be empty.")

        if len(data.columns) == 0:
            raise ValueError("Dataset must contain columns.")

        if data.columns.has_duplicates:
            raise ValueError("Duplicate column names are not supported.")

        self.data = data.copy(deep=True)

    # --------------------------------------------------
    # NUMERICAL COLUMNS
    # --------------------------------------------------

    def get_numeric_columns(self):

        return self.data.select_dtypes(
            include=np.number
        ).columns.tolist()

    # --------------------------------------------------
    # CATEGORICAL COLUMNS
    # --------------------------------------------------

    def get_categorical_columns(self):

        return self.data.select_dtypes(
            exclude=np.number
        ).columns.tolist()

    # --------------------------------------------------
    # NUMERICAL DESCRIPTIVE STATISTICS
    # --------------------------------------------------

    def describe_numeric(self):

        numeric_data = self.data[
            self.get_numeric_columns()
        ]

        if numeric_data.empty:
            return pd.DataFrame()

        return numeric_data.describe().T

    # --------------------------------------------------
    # CATEGORICAL FREQUENCY ANALYSIS
    # --------------------------------------------------

    def categorical_summary(self):

        categorical_columns = self.get_categorical_columns()

        summary = {}

        for column in categorical_columns:

            counts = self.data[column].value_counts(
                dropna=False
            )

            percentages = self.data[column].value_counts(
                normalize=True,
                dropna=False
            ) * 100

            result = pd.DataFrame({
                "count": counts,
                "percentage": percentages
            })

            summary[column] = result

        return summary

    # --------------------------------------------------
    # CORRELATION MATRIX
    # --------------------------------------------------

    def correlation_matrix(self, method="pearson"):

        valid_methods = {
            "pearson",
            "kendall",
            "spearman"
        }

        if method not in valid_methods:
            raise ValueError(
                "Method must be pearson, kendall or spearman."
            )

        numeric_data = self.data[
            self.get_numeric_columns()
        ]

        if numeric_data.shape[1] == 0:
            return pd.DataFrame()

        return numeric_data.corr(method=method)

    # --------------------------------------------------
    # MISSING VALUE ANALYSIS
    # --------------------------------------------------

    def missing_value_report(self):

        missing_count = self.data.isnull().sum()

        missing_percentage = (
            missing_count / len(self.data)
        ) * 100

        report = pd.DataFrame({
            "missing_count": missing_count,
            "missing_percentage": missing_percentage
        })

        return report

    # --------------------------------------------------
    # DUPLICATE ANALYSIS
    # --------------------------------------------------

    def duplicate_report(self):

        duplicate_count = int(
            self.data.duplicated().sum()
        )

        total_rows = len(self.data)

        duplicate_percentage = (
            duplicate_count / total_rows
        ) * 100

        return {
            "duplicate_count": duplicate_count,
            "duplicate_percentage": duplicate_percentage,
            "unique_rows": total_rows - duplicate_count
        }

    # --------------------------------------------------
    # OUTLIER DETECTION USING IQR
    # --------------------------------------------------

    def outlier_summary(self):

        numeric_data = self.data[
            self.get_numeric_columns()
        ]

        summary = {}

        for column in numeric_data.columns:

            values = numeric_data[column].dropna()

            if values.empty:
                summary[column] = {
                    "lower_bound": np.nan,
                    "upper_bound": np.nan,
                    "outlier_count": 0,
                    "outlier_percentage": 0.0
                }

                continue

            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outliers = values[
                (values < lower_bound) |
                (values > upper_bound)
            ]

            outlier_count = len(outliers)

            outlier_percentage = (
                outlier_count / len(values)
            ) * 100

            summary[column] = {
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "outlier_count": int(outlier_count),
                "outlier_percentage": float(outlier_percentage)
            }

        return summary

    # --------------------------------------------------
    # DATASET QUALITY REPORT
    # --------------------------------------------------

    def quality_report(self):

        missing_count = int(
            self.data.isnull().sum().sum()
        )

        total_cells = self.data.size

        missing_percentage = (
            missing_count / total_cells
        ) * 100

        duplicate_count = int(
            self.data.duplicated().sum()
        )

        duplicate_percentage = (
            duplicate_count / len(self.data)
        ) * 100

        numeric_columns = self.get_numeric_columns()
        categorical_columns = self.get_categorical_columns()

        return {
            "total_rows": len(self.data),
            "total_columns": len(self.data.columns),
            "total_cells": total_cells,
            "numeric_columns": len(numeric_columns),
            "categorical_columns": len(categorical_columns),
            "missing_cells": missing_count,
            "missing_percentage": missing_percentage,
            "duplicate_rows": duplicate_count,
            "duplicate_percentage": duplicate_percentage,
            "memory_usage_bytes": int(
                self.data.memory_usage(deep=True).sum()
            )
        }

    # --------------------------------------------------
    # COMPLETE ANALYSIS
    # --------------------------------------------------

    def analyze(self):

        return {
            "numerical_statistics": self.describe_numeric(),
            "categorical_statistics": self.categorical_summary(),
            "correlation_matrix": self.correlation_matrix(),
            "missing_values": self.missing_value_report(),
            "duplicates": self.duplicate_report(),
            "outliers": self.outlier_summary(),
            "quality_report": self.quality_report()
        }

    # --------------------------------------------------
    # GET DATA
    # --------------------------------------------------

    def get_dataframe(self):

        return self.data.copy(deep=True)