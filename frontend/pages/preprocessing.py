import streamlit as st
import pandas as pd

from utils.dataset_context import get_active_dataset
from utils.api_client import (
    get_preprocessing_preview,
    apply_preprocessing,
    get_preprocessing_history,
)


def render_preprocessing():

    st.title("Preprocessing Studio")
    st.caption(
        "Clean, transform, encode and prepare your datasets "
        "for machine learning."
    )

    # ==================================================
    # 1. GLOBAL DATASET CONTEXT
    # ==================================================

    active_dataset = get_active_dataset()

    if not active_dataset:
        st.warning("Please upload or select a dataset first.")
        return

    dataset_id = active_dataset.get("dataset_id")
    filename = active_dataset.get("filename", "Dataset")

    if not dataset_id:
        st.warning("No active dataset selected.")
        return

    st.info(f"Active Dataset: **{filename}**")

    # ==================================================
    # 2. FETCH DATASET PREVIEW
    # ==================================================

    preview = get_preprocessing_preview(dataset_id)

    if not isinstance(preview, dict):
        st.error("Invalid response received from preprocessing API.")
        return

    if "error" in preview:
        st.error(preview["error"])
        return

    # Get column names separately from column count.
    columns = preview.get("column_names", [])

    if not isinstance(columns, list):
        columns = []

    # Read preview records.
    rows = preview.get("preview", [])

    if not rows:
        rows = preview.get("data", [])

    if isinstance(rows, dict):
        rows = rows.get("records", [])

    if not isinstance(rows, list):
        rows = []

    dataframe = pd.DataFrame(rows)

    # Infer column names from preview records if necessary.
    if not columns and not dataframe.empty:
        columns = dataframe.columns.tolist()

    # Backend may return columns as an integer.
    total_columns = preview.get("total_columns")

    if total_columns is None:
        total_columns = preview.get("columns", 0)

    if isinstance(total_columns, list):
        total_columns = len(total_columns)

    if not isinstance(total_columns, (int, float)):
        total_columns = len(columns)

    if total_columns == 0 and columns:
        total_columns = len(columns)

    # ==================================================
    # 3. DATASET OVERVIEW
    # ==================================================

    st.subheader("Dataset Overview")

    total_rows = preview.get(
        "total_rows",
        preview.get("rows", 0)
    )

    missing_values = preview.get("missing_values", 0)

    if isinstance(missing_values, dict):
        total_missing_values = sum(
            value for value in missing_values.values()
            if isinstance(value, (int, float))
        )
    else:
        total_missing_values = missing_values

    duplicate_rows = preview.get("duplicate_rows", 0)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Rows", total_rows)
    col2.metric("Columns", total_columns)
    col3.metric("Missing Values", total_missing_values)
    col4.metric("Duplicate Rows", duplicate_rows)

    # ==================================================
    # 4. DATA PREVIEW
    # ==================================================

    st.divider()
    st.subheader("Dataset Preview")

    with st.expander("View Dataset Preview", expanded=True):

        if not dataframe.empty:

            display_dataframe = dataframe.copy()

            # Handle mixed-type columns for Streamlit Arrow.
            for column in display_dataframe.columns:

                if pd.api.types.is_object_dtype(
                    display_dataframe[column]
                ):
                    display_dataframe[column] = (
                        display_dataframe[column].astype("string")
                    )

            st.dataframe(
                display_dataframe,
                width="stretch"
            )

        else:
            st.info("Preview data is not available.")

    # ==================================================
    # 5. PREPROCESSING CONFIGURATION
    # ==================================================

    st.divider()
    st.subheader("Configure Preprocessing")

    with st.form("preprocessing_form"):

        # ----------------------------------------------
        # MISSING VALUE IMPUTATION
        # ----------------------------------------------

        st.markdown("### 1. Missing Value Handling")

        imputation_strategy = st.selectbox(
            "Imputation Strategy",
            [
                "none",
                "mean",
                "median",
                "most_frequent",
                "constant"
            ],
            format_func=lambda x: {
                "none": "No Imputation",
                "mean": "Mean",
                "median": "Median",
                "most_frequent": "Most Frequent",
                "constant": "Constant"
            }[x]
        )

        fill_value = st.text_input(
            "Constant Fill Value",
            value="0"
        )

        # ----------------------------------------------
        # CATEGORICAL ENCODING
        # ----------------------------------------------

        st.markdown("### 2. Categorical Encoding")

        encoding_method = st.selectbox(
            "Encoding Method",
            ["none", "label", "onehot"],
            format_func=lambda x: {
                "none": "No Encoding",
                "label": "Label Encoding",
                "onehot": "One-Hot Encoding"
            }[x]
        )

        encoding_columns = []

        if encoding_method != "none":

            encoding_columns = st.multiselect(
                "Select Categorical Columns",
                columns,
                key="preprocessing_encoding_columns"
            )

        # ----------------------------------------------
        # FEATURE SCALING
        # ----------------------------------------------

        st.markdown("### 3. Feature Scaling")

        scaling_method = st.selectbox(
            "Scaling Method",
            ["none", "standard", "minmax"],
            format_func=lambda x: {
                "none": "No Scaling",
                "standard": "Standard Scaling",
                "minmax": "Min-Max Scaling"
            }[x]
        )

        scaling_columns = []

        if scaling_method != "none":

            scaling_columns = st.multiselect(
                "Select Numerical Columns",
                columns,
                key="preprocessing_scaling_columns"
            )

        # ----------------------------------------------
        # FEATURE SELECTION
        # ----------------------------------------------

        st.markdown("### 4. Feature Selection")

        feature_selection_method = st.selectbox(
            "Feature Selection Method",
            [
                "none",
                "variance",
                "correlation",
                "select_k_best"
            ],
            format_func=lambda x: {
                "none": "No Feature Selection",
                "variance": "Variance Threshold",
                "correlation": "Correlation Selection",
                "select_k_best": "Select K Best"
            }[x]
        )

        selection_columns = []

        if feature_selection_method != "none":

            selection_columns = st.multiselect(
                "Select Candidate Features",
                columns,
                key="preprocessing_selection_columns"
            )

        selection_threshold = 0.0
        correlation_threshold = 0.95
        k = 5
        score_function = "f_classif"
        target_column = None

        if feature_selection_method == "variance":

            selection_threshold = st.number_input(
                "Variance Threshold",
                min_value=0.0,
                value=0.0,
                step=0.1
            )

        elif feature_selection_method == "correlation":

            correlation_threshold = st.slider(
                "Correlation Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.95
            )

        elif feature_selection_method == "select_k_best":

            if not selection_columns:

                st.warning(
                    "Select candidate features before configuring K."
                )

            k = st.number_input(
                "Number of Features (K)",
                min_value=1,
                max_value=max(1, len(selection_columns)),
                value=min(5, max(1, len(selection_columns))),
                step=1
            )

            target_column = st.selectbox(
                "Target Column",
                columns
            )

            score_function = st.selectbox(
                "Scoring Function",
                ["f_classif", "f_regression"]
            )

        # ----------------------------------------------
        # DATA CLEANING
        # ----------------------------------------------

        st.markdown("### 5. Data Cleaning")

        remove_duplicates = st.checkbox(
            "Remove Duplicate Rows",
            value=False
        )

        replace_infinity = st.checkbox(
            "Replace Infinite Values with Missing Values",
            value=True
        )

        # ----------------------------------------------
        # SUBMIT
        # ----------------------------------------------

        submitted = st.form_submit_button(
            "Apply Preprocessing",
            type="primary",
            width="stretch"
        )

    # ==================================================
    # 6. APPLY PREPROCESSING
    # ==================================================

    if submitted:

        if feature_selection_method == "select_k_best":
            if not selection_columns:
                st.error(
                    "Select at least one candidate feature."
                )
                return

            if target_column in selection_columns:
                st.error(
                    "Target column cannot be included among "
                    "the candidate features."
                )
                return

        try:
            parsed_fill_value = float(fill_value)
        except ValueError:
            parsed_fill_value = fill_value

        config = {
            "dataset_id": dataset_id,
            "imputation_strategy": imputation_strategy,
            "fill_value": parsed_fill_value,
            "encoding_method": encoding_method,
            "encoding_columns": encoding_columns,
            "scaling_method": scaling_method,
            "scaling_columns": scaling_columns,
            "remove_duplicates": remove_duplicates,
            "replace_infinity": replace_infinity,
            "feature_selection_method": feature_selection_method,
            "selection_columns": selection_columns,
            "selection_threshold": selection_threshold,
            "correlation_threshold": correlation_threshold,
            "k": int(k),
            "score_function": score_function,
            "target_column": target_column
        }

        with st.spinner("Processing dataset..."):

            result = apply_preprocessing(config)

        if not isinstance(result, dict):

            st.error("Invalid response received from preprocessing API.")

        elif "error" in result:

            st.error(result["error"])

        else:

            st.session_state["preprocessing_result"] = result

            processed_dataset = result.get("processed_dataset", {})
            processed_dataset_id = processed_dataset.get("dataset_id")

            if processed_dataset_id:

                st.session_state["pending_active_dataset_id"] = (
                    processed_dataset_id
                )

            st.success("Preprocessing completed successfully!")

            st.rerun()

    # ==================================================
    # 7. PREPROCESSING RESULTS
    # ==================================================

    result = st.session_state.get("preprocessing_result")

    if result:

        processed_id = result.get(
            "processed_dataset", {}
        ).get("dataset_id")

        source_id = result.get("source_dataset_id")

        # Keep results visible for source and processed datasets.
        if dataset_id in (source_id, processed_id):

            st.divider()
            st.subheader("Preprocessing Results")

            original_shape = result.get("original_shape", [0, 0])
            processed_shape = result.get("processed_shape", [0, 0])

            original_rows, original_columns = original_shape
            processed_rows, processed_columns = processed_shape

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Original Rows",
                original_rows
            )

            col2.metric(
                "Processed Rows",
                processed_rows,
                delta=processed_rows - original_rows
            )

            col3.metric(
                "Processed Columns",
                processed_columns,
                delta=processed_columns - original_columns
            )

            st.metric(
                "Remaining Missing Values",
                result.get("remaining_missing_values", 0)
            )

            processed_metadata = result.get("processed_dataset", {})

            st.success(
                f"Processed dataset created: "
                f"{processed_metadata.get('filename', 'Unnamed Dataset')}"
            )

            st.write(
                "Processed Dataset ID:",
                processed_metadata.get("dataset_id", "Unavailable")
            )

            history = result.get("history", {})

            with st.expander("View Transformation History"):

                st.json(history)

            st.caption(
                "The processed dataset is saved in the backend. "
                "You can access it through the global dataset selector."
            )

    # ==================================================
    # 8. PREVIOUS TRANSFORMATION HISTORY
    # ==================================================

    st.divider()
    st.subheader("Previous Transformation History")

    history_data = get_preprocessing_history(dataset_id)

    if not isinstance(history_data, dict):

        st.info("Unable to retrieve preprocessing history.")

    elif "error" in history_data:

        st.caption(
            "No preprocessing history available for this dataset."
        )

    elif history_data.get("history"):

        st.json(history_data["history"])

    else:

        st.info("No previous preprocessing history found.")