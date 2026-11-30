import streamlit as st

from utils.api_client import (
    get_all_algorithms,
    get_algorithm_details,
    get_all_datasets,
    get_dataset_info
)


def render_algorithm_playground():

    st.title("Algorithm Playground")

    st.caption(
        "Explore machine learning algorithms, "
        "configure hyperparameters and prepare experiments."
    )

    st.divider()

    # ======================================
    # FETCH ALGORITHM REGISTRY
    # ======================================

    with st.spinner("Loading algorithm registry..."):

        registry = get_all_algorithms()

    if "error" in registry:
        st.error(registry["error"])
        return

    algorithms = registry["algorithms"]
    categories = registry["categories"]

    if not algorithms:
        st.info("No algorithms are currently registered.")
        return

    # ======================================
    # ALGORITHM CATEGORY
    # ======================================

    st.subheader("1. Select Algorithm Category")

    category = st.selectbox(
        "Learning Category",
        categories,
        key="playground_category"
    )

    filtered_result = get_all_algorithms(category)

    if "error" in filtered_result:
        st.error(filtered_result["error"])
        return

    filtered_algorithms = filtered_result["algorithms"]

    # ======================================
    # ALGORITHM SELECTION
    # ======================================

    st.divider()

    st.subheader("2. Select Algorithm")

    algorithm_options = {
        item["name"]: item["id"]
        for item in filtered_algorithms
    }

    selected_name = st.selectbox(
        "Available Algorithms",
        list(algorithm_options.keys()),
        key="playground_algorithm"
    )

    algorithm_id = algorithm_options[selected_name]

    algorithm = get_algorithm_details(algorithm_id)

    if "error" in algorithm:
        st.error(algorithm["error"])
        return

    # ======================================
    # ALGORITHM INFORMATION
    # ======================================

    st.divider()

    st.subheader("3. Algorithm Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {algorithm['name']}")
        st.write(algorithm["description"])

    with col2:
        st.metric(
            "Learning Category",
            algorithm["category"]
        )

        st.metric(
            "Task Type",
            algorithm["task_type"].replace("_", " ").title()
        )

    # ======================================
    # HYPERPARAMETER CONFIGURATION
    # ======================================

    st.divider()

    st.subheader("4. Hyperparameter Configuration")

    parameters = algorithm["parameters"]

    configured_parameters = {}

    if not parameters:

        st.info(
            "This algorithm does not currently expose "
            "configurable hyperparameters in the registry."
        )

    else:

        columns = st.columns(2)

        for index, parameter in enumerate(parameters):

            with columns[index % 2]:

                name = parameter["name"]
                parameter_type = parameter["type"]
                default = parameter["default"]

                if parameter.get("options"):

                    value = st.selectbox(
                        name.replace("_", " ").title(),
                        parameter["options"],
                        index=parameter["options"].index(default),
                        key=f"parameter_{algorithm_id}_{name}"
                    )

                elif parameter_type == "integer":

                    value = st.number_input(
                        name.replace("_", " ").title(),
                        value=int(default),
                        step=1,
                        key=f"parameter_{algorithm_id}_{name}"
                    )

                elif parameter_type == "float":

                    value = st.number_input(
                        name.replace("_", " ").title(),
                        value=float(default),
                        step=0.01,
                        format="%.4f",
                        key=f"parameter_{algorithm_id}_{name}"
                    )

                else:

                    value = st.text_input(
                        name.replace("_", " ").title(),
                        value=str(default),
                        key=f"parameter_{algorithm_id}_{name}"
                    )

                st.caption(parameter["description"])

                configured_parameters[name] = value

    # ======================================
    # DATASET SELECTION
    # ======================================

    st.divider()

    st.subheader("5. Select Dataset")

    datasets_result = get_all_datasets()

    if "error" in datasets_result:
        st.error(datasets_result["error"])
        return

    datasets = datasets_result["datasets"]

    if not datasets:

        st.warning(
            "No datasets available. Upload a CSV through Dataset Explorer."
        )
        return

    dataset_options = {
        item["filename"]: item["dataset_id"]
        for item in datasets
    }

    selected_filename = st.selectbox(
        "Choose Training Dataset",
        list(dataset_options.keys()),
        key="playground_dataset"
    )

    dataset_id = dataset_options[selected_filename]

    info = get_dataset_info(dataset_id)

    if "error" in info:
        st.error(info["error"])
        return

    st.success(
        f"Selected: {selected_filename} "
        f"({info['total_rows']:,} rows, "
        f"{info['total_columns']} columns)"
    )

    # ======================================
    # FEATURE AND TARGET SELECTION
    # ======================================

    st.divider()

    st.subheader("6. Feature Configuration")

    all_columns = list(info["data_types"].keys())

    task_type = algorithm["task_type"]

    if task_type in ["regression", "classification"]:

        target_column = st.selectbox(
            "Select Target Column",
            all_columns,
            key=f"target_{algorithm_id}_{dataset_id}"
        )

        available_features = [
            column
            for column in all_columns
            if column != target_column
        ]

    else:

        target_column = None
        available_features = all_columns

        st.info(
            "This algorithm does not require a target column."
        )

    selected_features = st.multiselect(
        "Select Input Features",
        available_features,
        default=available_features,
        key=f"features_{algorithm_id}_{dataset_id}"
    )

    if not selected_features:
        st.warning("Select at least one input feature.")

    # ======================================
    # TRAINING CONFIGURATION SUMMARY
    # ======================================

    st.divider()

    st.subheader("7. Configuration Summary")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Selected Algorithm**")
        st.write(algorithm["name"])

        st.write("**Dataset**")
        st.write(selected_filename)

        st.write("**Task Type**")
        st.write(task_type)

    with col2:

        st.write("**Target Column**")
        st.write(target_column if target_column else "Not required")

        st.write("**Input Features**")
        st.write(len(selected_features))

    with st.expander("View Hyperparameter Configuration"):

        st.json(configured_parameters)

    # ======================================
    # PREPARE TRAINING CONFIGURATION
    # ======================================

    valid_configuration = (
        len(selected_features) > 0
        and (
            task_type not in ["regression", "classification"]
            or target_column is not None
        )
    )

    if st.button(
        "Prepare Model Configuration",
        type="primary",
        width="stretch",
        disabled=not valid_configuration
    ):

        st.session_state.model_configuration = {
            "algorithm_id": algorithm_id,
            "algorithm_name": algorithm["name"],
            "dataset_id": dataset_id,
            "dataset_filename": selected_filename,
            "task_type": task_type,
            "target_column": target_column,
            "features": selected_features,
            "hyperparameters": configured_parameters
        }

        st.success(
            "Model configuration prepared successfully!"
        )

        st.json(st.session_state.model_configuration)

    st.info(
        "Model training will be enabled after integration "
        "with the MLForge Training Engine."
    )