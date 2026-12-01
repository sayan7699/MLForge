import pandas as pd
import plotly.express as px
import streamlit as st
from utils.dataset_context import get_active_dataset

from utils.api_client import (
    upload_dataset,
    get_dataset_preview,
    get_dataset_info,
    get_dataset_analysis
)

def make_dataframe_display_compatible(df):
    """
    Convert object columns to pandas string dtype for Streamlit display.
    The original DataFrame remains unchanged.
    """
    display_df = df.copy()

    for column in display_df.columns:
        if pd.api.types.is_object_dtype(display_df[column]):
            display_df[column] = display_df[column].astype("string")

    return display_df

def render_dataset_explorer():

    st.title("Dataset Explorer")

    st.caption(
        "Upload, inspect and analyze your machine learning datasets."
    )

    st.divider()

    # ======================================
    # CSV UPLOAD
    # ======================================

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Maximum supported file size: 50 MB."
    )

    if uploaded_file is not None:

        if st.button("Upload Dataset", type="primary"):

            with st.spinner("Uploading and processing dataset..."):

                result = upload_dataset(
                    uploaded_file.name,
                    uploaded_file.getvalue()
                )

            if "error" in result:

                st.error(result["error"])

            else:

                st.session_state["active_dataset_id"] = result["dataset_id"]

                st.session_state["active_dataset"] = {
                    "dataset_id": result["dataset_id"],
                    "filename": result["filename"],
                    "total_rows": result.get("total_rows", 0),
                    "total_columns": result.get("total_columns", 0)
                }

                st.success(
                    f"Successfully uploaded {result['filename']}."
                )

                st.rerun()

    st.divider()

    # ======================================
    # GLOBAL ACTIVE DATASET
    # ======================================

    st.subheader("Active Dataset")

    active_dataset = get_active_dataset()

    if not active_dataset:
        st.info(
            "No active dataset selected. "
            "Please upload and select a dataset from the sidebar."
        )
        return

    dataset_id = active_dataset["dataset_id"]
    selected_filename = active_dataset["filename"]

    st.success(f"Currently exploring: {selected_filename}")
    # ======================================
    # DATASET INFORMATION
    # ======================================

    info = get_dataset_info(dataset_id)

    if "error" in info:

        st.error(info["error"])
        return

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Rows", f"{info['total_rows']:,}")
    col2.metric("Total Columns", info["total_columns"])
    col3.metric("Numerical Features", len(info["numerical_columns"]))
    col4.metric("Categorical Features", len(info["categorical_columns"]))

    # ======================================
    # DATA PREVIEW WITH PAGINATION
    # ======================================

    st.divider()
    st.subheader("Dataset Preview")

    total_rows = info["total_rows"]

    # Reset pagination when a different dataset is selected
    if st.session_state.get("preview_dataset_id") != dataset_id:
        st.session_state.preview_dataset_id = dataset_id
        st.session_state.dataset_current_page = 1

    # Rows per page
    rows_per_page = st.selectbox(
        "Rows per page",
        [10, 25, 50, 100],
        index=1,
        key="preview_rows_per_page"
    )

    # Reset page when page size changes
    if st.session_state.get("previous_rows_per_page") != rows_per_page:
        st.session_state.dataset_current_page = 1
        st.session_state.previous_rows_per_page = rows_per_page

    # Calculate total pages
    total_pages = max(
        1,
        (total_rows + rows_per_page - 1) // rows_per_page
    )

    # Initialize and validate current page
    if "dataset_current_page" not in st.session_state:
        st.session_state.dataset_current_page = 1

    current_page = min(
        max(1, st.session_state.dataset_current_page),
        total_pages
    )

    st.session_state.dataset_current_page = current_page

    # Pagination controls
    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        if st.button(
            "Previous",
            disabled=current_page <= 1,
            width="stretch"
        ):
            st.session_state.dataset_current_page -= 1
            st.rerun()

    with col2:
        st.markdown(
            f"<div style='text-align:center; padding:8px;'>"
            f"<b>Page {current_page} of {total_pages}</b>"
            f"</div>",
            unsafe_allow_html=True
        )

    with col3:
        if st.button(
            "Next",
            disabled=current_page >= total_pages,
            width="stretch"
        ):
            st.session_state.dataset_current_page += 1
            st.rerun()

    # Calculate backend pagination parameters
    offset = (current_page - 1) * rows_per_page

    # Fetch ONLY the required page
    with st.spinner("Loading dataset records..."):

        preview = get_dataset_preview(
            dataset_id,
            offset=offset,
            limit=rows_per_page
        )

    if "error" in preview:
        st.error(preview["error"])
        return

    # Convert returned records into DataFrame
    page_dataframe = pd.DataFrame(preview["preview"])

    # Display row range
    if len(page_dataframe) > 0:

        start_row = offset + 1
        end_row = offset + len(page_dataframe)

        st.caption(
            f"Showing rows {start_row:,}–{end_row:,} "
            f"of {total_rows:,}"
        )

        st.dataframe(
            make_dataframe_display_compatible(page_dataframe),
            height=450,
            width="stretch",
            hide_index=True
        )

    else:
        st.info("No records available on this page.")

    # ======================================
    # COLUMN INFORMATION
    # ======================================

    st.divider()

    st.subheader("Column Information")

    column_data = []

    for column, dtype in info["data_types"].items():

        column_data.append({
            "Column": column,
            "Data Type": dtype,
            "Category": (
                "Numerical"
                if column in info["numerical_columns"]
                else "Categorical"
                if column in info["categorical_columns"]
                else "Other"
            )
        })

    st.dataframe(
        make_dataframe_display_compatible(
            pd.DataFrame(column_data)
        ),
        width="stretch",
        hide_index=True
    )

    # ======================================
    # DATA QUALITY ANALYSIS
    # ======================================

    analysis = get_dataset_analysis(dataset_id)

    if "error" in analysis:

        st.error(analysis["error"])
        return

    st.divider()

    st.subheader("Data Quality Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Missing Values",
        analysis["total_missing_values"]
    )

    col2.metric(
        "Duplicate Rows",
        analysis["duplicate_rows"]
    )

    col3.metric(
        "Unique Columns",
        len(analysis["unique_values"])
    )

    missing_df = pd.DataFrame({
        "Column": list(analysis["missing_values"].keys()),
        "Missing Values": list(analysis["missing_values"].values()),
        "Missing Percentage": list(
            analysis["missing_percentage"].values()
        )
    })

    st.markdown("#### Missing Value Report")

    st.dataframe(
        make_dataframe_display_compatible(missing_df),
        width="stretch",
        hide_index=True
    )

    if analysis["total_missing_values"] > 0:

        missing_chart = px.bar(
            missing_df,
            x="Column",
            y="Missing Values",
            title="Missing Values by Column"
        )

        st.plotly_chart(
            missing_chart,
            width="stretch"
        )

    # ======================================
    # STATISTICAL SUMMARY
    # ======================================

    st.divider()

    st.subheader("Statistical Summary")

    summary = analysis["statistical_summary"]

    summary_df = pd.DataFrame(summary)

    st.dataframe(
        make_dataframe_display_compatible(summary_df),
        width="stretch"
    )

    # ======================================
    # CORRELATION MATRIX
    # ======================================

    correlation = analysis["correlation"]

    if correlation:

        correlation_df = pd.DataFrame(correlation)

        st.divider()

        st.subheader("Feature Correlation")

        if correlation_df.shape[1] >= 2:

            correlation_fig = px.imshow(
                correlation_df,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Matrix"
            )

            st.plotly_chart(
                correlation_fig,
                width="stretch"
            )

        else:

            st.info(
                "At least two numerical columns are required "
                "for a correlation matrix."
            )