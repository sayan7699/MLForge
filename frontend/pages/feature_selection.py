import pandas as pd
import plotly.express as px
import streamlit as st

from utils.api_client import apply_feature_selection, get_dataset_preview
from utils.dataset_context import get_active_dataset


def render_feature_selection():
    st.title("Feature Selection Studio")
    st.caption(
        "Select relevant features and remove redundant or low-information "
        "columns from your dataset."
    )

    active_dataset = get_active_dataset()
    if not active_dataset:
        st.warning("Please select a dataset from the global sidebar.")
        return

    dataset_id = active_dataset.get("dataset_id")
    filename = active_dataset.get("filename", "Dataset")
    if not dataset_id:
        st.warning("No active dataset found.")
        return

    st.info(f"Active Dataset: **{filename}**")

    with st.spinner("Loading dataset preview..."):
        preview = get_dataset_preview(dataset_id, offset=0, limit=1000)

    if not isinstance(preview, dict):
        st.error("The dataset API returned an invalid response.")
        return
    if preview.get("error"):
        st.error(preview["error"])
        return

    records = preview.get("preview", [])
    if not records:
        st.warning("The selected dataset has no preview data.")
        return

    dataframe = pd.DataFrame(records)
    if dataframe.empty:
        st.warning("The selected dataset is empty.")
        return

    numeric_columns = [
        column
        for column in dataframe.select_dtypes(include=["number"]).columns
        if not pd.api.types.is_bool_dtype(dataframe[column])
    ]
    if not numeric_columns:
        st.error(
            "No numerical feature columns were found. "
            "Encode or convert suitable columns before feature selection."
        )
        return

    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Preview Rows", len(dataframe))
    col2.metric("Total Columns", preview.get("columns", len(dataframe.columns)))
    col3.metric("Numerical Columns", len(numeric_columns))

    st.divider()
    st.subheader("Configure Feature Selection")

    method_labels = {
        "Variance Threshold": "variance",
        "Correlation Selection": "correlation",
        "Select K Best": "select_k_best",
    }
    selected_label = st.selectbox(
        "Feature Selection Method",
        options=list(method_labels),
        key="fs_method",
    )
    method = method_labels[selected_label]

    target_column = None
    threshold = 0.0
    correlation_threshold = 0.95
    k = 5
    score_function = "f_classif"

    if method == "select_k_best":
        score_function = st.selectbox(
            "Scoring Function",
            options=["f_classif", "f_regression"],
            format_func=lambda value: (
                "ANOVA F-test (Classification)"
                if value == "f_classif"
                else "F-test (Regression)"
            ),
            key="fs_scoring_function",
        )

        target_options = (
            dataframe.columns.tolist()
            if score_function == "f_classif"
            else numeric_columns
        )
        if not target_options:
            st.error("No compatible target column is available.")
            return

        target_column = st.selectbox(
            "Target Column",
            options=target_options,
            key="fs_target",
        )

    available_features = [
        column for column in numeric_columns if column != target_column
    ]
    feature_columns = st.multiselect(
        "Numerical Feature Columns",
        options=available_features,
        default=available_features,
        key="fs_features",
    )

    if not feature_columns:
        st.warning("Select at least one numerical feature.")
        return

    if method == "variance":
        threshold = st.number_input(
            "Minimum Variance",
            min_value=0.0,
            value=0.0,
            step=0.1,
            help="Features with variance less than or equal to this value are removed.",
            key="fs_variance_threshold",
        )
    elif method == "correlation":
        correlation_threshold = st.slider(
            "Maximum Allowed Correlation",
            min_value=0.0,
            max_value=1.0,
            value=0.95,
            step=0.01,
            help="One feature from each highly correlated pair may be removed.",
            key="fs_correlation_threshold",
        )
    elif method == "select_k_best":
        k = st.number_input(
            "Number of Features to Select (K)",
            min_value=1,
            max_value=len(feature_columns),
            value=min(5, len(feature_columns)),
            step=1,
            key="fs_k",
        )

    with st.expander("Preview Selected Features"):
        display_df = dataframe[feature_columns].head(10).copy()
        for column in display_df.columns:
            if pd.api.types.is_object_dtype(display_df[column]):
                display_df[column] = display_df[column].astype("string")
        st.dataframe(display_df, width="stretch")

    st.divider()
    if st.button(
        "Run Feature Selection",
        type="primary",
        width="stretch",
        key="run_feature_selection",
    ):
        selection_config = {
            "dataset_id": dataset_id,
            "method": method,
            "feature_columns": feature_columns,
            "target_column": target_column,
            "threshold": float(threshold),
            "correlation_threshold": float(correlation_threshold),
            "k": int(k),
            "score_function": score_function,
        }

        with st.spinner("Running feature selection..."):
            result = apply_feature_selection(selection_config)

        if not isinstance(result, dict):
            st.error("The feature-selection API returned an invalid response.")
        elif result.get("error"):
            st.error(str(result["error"]))
        else:
            st.session_state["feature_selection_result"] = result
            processed_id = result.get("selected_dataset", {}).get("dataset_id")
            if processed_id:
                st.session_state["pending_active_dataset_id"] = processed_id
            st.success("Feature selection completed successfully.")
            st.rerun()

    result = st.session_state.get("feature_selection_result")
    if not isinstance(result, dict):
        return
    if result.get("source_dataset", {}).get("dataset_id") != dataset_id:
        return

    selected_dataset = result.get("selected_dataset", {})
    st.divider()
    st.header("Feature Selection Results")

    col1, col2, col3, col4 = st.columns(4)
    original_count = result.get("original_features", 0)
    selected_count = result.get("total_selected", 0)
    removed_count = result.get("total_removed", 0)
    reduction = (
        (original_count - selected_count) / original_count * 100
        if original_count else 0.0
    )
    col1.metric("Original Features", original_count)
    col2.metric("Selected Features", selected_count)
    col3.metric("Removed Features", removed_count)
    col4.metric("Feature Reduction", f"{reduction:.2f}%")

    st.subheader("Selected Features")
    selected_features = result.get("selected_features", [])
    st.success(", ".join(selected_features) if selected_features else "No features selected.")

    st.subheader("Removed Features")
    removed_features = result.get("removed_features", [])
    if removed_features:
        st.warning(", ".join(removed_features))
    else:
        st.info("No features were removed.")

    feature_scores = result.get("feature_scores", [])
    if feature_scores:
        scores_df = pd.DataFrame(feature_scores)
        if {"feature", "score"}.issubset(scores_df.columns):
            scores_df["score"] = pd.to_numeric(scores_df["score"], errors="coerce")
            chart_df = scores_df.dropna(subset=["score"])
            if not chart_df.empty:
                figure = px.bar(
                    chart_df.sort_values("score", ascending=False),
                    x="feature",
                    y="score",
                    title="Feature Selection Scores",
                    labels={"feature": "Feature", "score": "Score"},
                )
                st.plotly_chart(figure, width="stretch")
            st.dataframe(scores_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Processed Dataset")
    st.write(f"**Dataset:** {selected_dataset.get('filename', 'N/A')}")
    st.write(f"**Dataset ID:** {selected_dataset.get('dataset_id', 'N/A')}")
    st.write(f"**Rows:** {selected_dataset.get('rows', 'N/A')}")
    st.write(f"**Columns:** {selected_dataset.get('columns', 'N/A')}")
    st.info(
        "The processed dataset is saved separately. Your original dataset "
        "remains unchanged, and the global dataset selector switches to "
        "the processed dataset."
    )
