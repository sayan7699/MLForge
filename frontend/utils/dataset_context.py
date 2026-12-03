import streamlit as st

from utils.api_client import get_all_datasets, get_dataset_info


def get_active_dataset():
    return st.session_state.get("active_dataset")


def render_global_dataset_selector():
    st.markdown("### ACTIVE DATASET")

    result = get_all_datasets()

    if not isinstance(result, dict):
        st.error("The dataset service returned an invalid response.")
        return None

    if "error" in result:
        st.warning(f"Dataset service unavailable: {result['error']}")
        return None

    datasets = result.get("datasets", [])
    if not isinstance(datasets, list):
        st.error("The dataset service returned an invalid dataset list.")
        return None

    if not datasets:
        st.info("Upload a dataset to get started.")
        st.session_state.pop("active_dataset", None)
        st.session_state.pop("active_dataset_id", None)
        st.session_state.pop("active_dataset_selector", None)
        st.session_state.pop("pending_active_dataset_id", None)
        return None

    dataset_lookup = {
        item["dataset_id"]: item
        for item in datasets
        if isinstance(item, dict)
        and item.get("dataset_id")
        and item.get("filename")
    }
    dataset_ids = list(dataset_lookup.keys())

    if not dataset_ids:
        st.error("No valid dataset entries were returned by the backend.")
        return None

    # Process pending dataset selection before creating the widget.
    pending_id = st.session_state.pop(
        "pending_active_dataset_id",
        None
    )

    if pending_id in dataset_lookup:
        st.session_state["active_dataset_selector"] = pending_id
        st.session_state["active_dataset_id"] = pending_id

    current_id = st.session_state.get("active_dataset_id")

    if current_id not in dataset_lookup:
        current_id = dataset_ids[0]

    if (
        "active_dataset_selector" not in st.session_state
        or st.session_state["active_dataset_selector"] not in dataset_lookup
    ):
        st.session_state["active_dataset_selector"] = current_id

    selected_id = st.selectbox(
        "Choose Active Dataset",
        options=dataset_ids,
        format_func=lambda dataset_id: dataset_lookup[dataset_id].get(
            "filename", "Unnamed Dataset"
        ),
        key="active_dataset_selector",
        label_visibility="collapsed"
    )

    selected = dataset_lookup[selected_id]

    # Fetch actual dataset dimensions.
    info = get_dataset_info(selected_id)

    if "error" in info:
        st.warning(f"Could not load dataset information: {info['error']}")
        return None

    active_dataset = {
        "dataset_id": selected_id,
        "filename": selected.get("filename", "Unnamed Dataset"),
        "total_rows": info.get("total_rows", 0),
        "total_columns": info.get("total_columns", 0)
    }

    st.session_state["active_dataset_id"] = selected_id
    st.session_state["active_dataset"] = active_dataset

    st.caption(f"Currently selected: {active_dataset['filename']}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", f"{active_dataset['total_rows']:,}")

    with col2:
        st.metric("Columns", active_dataset["total_columns"])

    return active_dataset
