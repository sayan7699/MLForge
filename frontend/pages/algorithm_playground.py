import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.api_client import (
    get_all_algorithms,
    get_algorithm_details,
    get_all_datasets,
    get_dataset_info,
    train_model
)


def render_algorithm_playground():

    st.title("Algorithm Playground")

    st.caption(
        "Explore machine learning algorithms, configure "
        "hyperparameters, train models and evaluate experiments."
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
        st.metric("Learning Category", algorithm["category"])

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
        st.info("No configurable hyperparameters are registered.")

    else:
        columns = st.columns(2)

        for index, parameter in enumerate(parameters):

            with columns[index % 2]:

                name = parameter["name"]
                parameter_type = parameter["type"]
                default = parameter["default"]

                if parameter.get("options"):

                    options = parameter["options"]

                    value = st.selectbox(
                        name.replace("_", " ").title(),
                        options,
                        index=(
                            options.index(default)
                            if default in options else 0
                        ),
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
            column for column in all_columns
            if column != target_column
        ]

    else:

        target_column = None
        available_features = all_columns

        st.info("This algorithm does not require a target column.")

    selected_features = st.multiselect(
        "Select Input Features",
        available_features,
        default=available_features,
        key=f"features_{algorithm_id}_{dataset_id}"
    )

    if not selected_features:
        st.warning("Select at least one input feature.")

    # ======================================
    # TRAINING SETTINGS
    # ======================================

    st.divider()
    st.subheader("7. Training Settings")

    col1, col2 = st.columns(2)

    with col1:
        test_size = st.slider(
            "Testing Data Proportion",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Percentage of the dataset reserved for testing."
        )

    with col2:
        random_state = st.number_input(
            "Random State",
            min_value=0,
            value=42,
            step=1
        )

    # ======================================
    # CONFIGURATION SUMMARY
    # ======================================

    st.divider()
    st.subheader("8. Configuration Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Algorithm:**", algorithm["name"])
        st.write("**Dataset:**", selected_filename)
        st.write("**Task Type:**", task_type)

    with col2:
        st.write(
            "**Target:**",
            target_column if target_column else "Not required"
        )
        st.write("**Input Features:**", len(selected_features))
        st.write("**Test Size:**", f"{test_size:.0%}")

    with st.expander("View Hyperparameter Configuration"):
        st.json(configured_parameters)

    # ======================================
    # TRAINING CONFIGURATION
    # ======================================

    valid_configuration = (
        len(selected_features) > 0
        and target_column is not None
        and task_type == "regression"
    )

    training_supported = algorithm_id == "linear_regression"

    if not training_supported:
        st.info(
            "Training integration is currently available for "
            "Linear Regression only. Additional algorithms "
            "will be enabled as their training services are implemented."
        )

    # ======================================
    # TRAIN MODEL
    # ======================================

    st.divider()
    st.subheader("9. Model Training")

    if st.button(
        "Train Model",
        type="primary",
        width="stretch",
        disabled=not (valid_configuration and training_supported)
    ):

        training_config = {
            "dataset_id": dataset_id,
            "algorithm_id": algorithm_id,
            "target_column": target_column,
            "features": selected_features,
            "hyperparameters": configured_parameters,
            "test_size": float(test_size),
            "random_state": int(random_state)
        }

        with st.spinner("Training your machine learning model..."):

            result = train_model(training_config)

        if "error" in result:

            st.error(f"Training failed: {result['error']}")

        else:

            st.session_state.training_result = result

            st.success("Model trained successfully!")

    # ======================================
    # TRAINING RESULTS
    # ======================================

    result = st.session_state.get("training_result")

    if not result:
        st.info(
            "Configure your model and click Train Model "
            "to generate training results."
        )
        return

    # Prevent showing results for a different configuration.
    if (
        result["dataset_id"] != dataset_id
        or result["algorithm_id"] != algorithm_id
        or result["features"] != selected_features
        or result["target_column"] != target_column
    ):
        st.info(
            "The displayed results belong to a previous configuration. "
            "Train the current configuration to update them."
        )
        return

    st.divider()
    st.header("Training Results")

    # ======================================
    # EXPERIMENT INFORMATION
    # ======================================

    st.caption(f"Experiment ID: {result['experiment_id']}")

    col1, col2 = st.columns(2)

    col1.metric(
        "Training Samples",
        result["training_samples"]
    )

    col2.metric(
        "Testing Samples",
        result["testing_samples"]
    )

    # ======================================
    # EVALUATION METRICS
    # ======================================

    st.subheader("10. Model Evaluation Metrics")

    metrics = result["metrics"]

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "MSE",
        f"{metrics['MSE']:.6f}"
    )

    metric_columns[1].metric(
        "RMSE",
        f"{metrics['RMSE']:.6f}"
    )

    metric_columns[2].metric(
        "MAE",
        f"{metrics['MAE']:.6f}"
    )

    metric_columns[3].metric(
        "R² Score",
        f"{metrics['R2 Score']:.4f}"
    )

    # ======================================
    # ACTUAL VS PREDICTED
    # ======================================

    st.divider()
    st.subheader("11. Actual vs. Predicted Values")

    comparison_df = pd.DataFrame({
        "Actual": result["actual_values"],
        "Predicted": result["predictions"]
    })

    fig = px.scatter(
        comparison_df,
        x="Actual",
        y="Predicted",
        title="Actual vs. Predicted Values",
        opacity=0.75
    )

    minimum = min(
        comparison_df["Actual"].min(),
        comparison_df["Predicted"].min()
    )

    maximum = max(
        comparison_df["Actual"].max(),
        comparison_df["Predicted"].max()
    )

    fig.add_trace(
        go.Scatter(
            x=[minimum, maximum],
            y=[minimum, maximum],
            mode="lines",
            name="Perfect Prediction"
        )
    )

    fig.update_layout(
        xaxis_title="Actual Values",
        yaxis_title="Predicted Values",
        height=500
    )

    st.plotly_chart(fig, width="stretch")

    # ======================================
    # PREDICTION COMPARISON TABLE
    # ======================================

    with st.expander("View Prediction Details"):

        comparison_df["Residual"] = (
            comparison_df["Actual"]
            - comparison_df["Predicted"]
        )

        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True
        )

    # ======================================
    # TRAINING LOSS CURVE
    # ======================================

    st.divider()
    st.subheader("12. Training Loss Curve")

    loss_values = result["training_loss"]

    if loss_values:

        loss_df = pd.DataFrame({
            "Iteration": range(1, len(loss_values) + 1),
            "Training Loss": loss_values
        })

        loss_fig = px.line(
            loss_df,
            x="Iteration",
            y="Training Loss",
            title="Mean Squared Error During Training"
        )

        loss_fig.update_layout(height=450)

        st.plotly_chart(loss_fig, width="stretch")

    # ======================================
    # MODEL PARAMETERS
    # ======================================

    st.divider()
    st.subheader("13. Model Parameters")

    model_parameters = result["model_parameters"]

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model Bias",
            f"{model_parameters['bias']:.6f}"
        )

    with col2:
        st.metric(
            "Learning Rate",
            model_parameters["learning_rate"]
        )

    weights_df = pd.DataFrame({
        "Feature": result["features"],
        "Weight": model_parameters["weights"]
    })

    st.write("**Feature Weights**")

    st.dataframe(
        weights_df,
        width="stretch",
        hide_index=True
    )

    # ======================================
    # SCALER PARAMETERS
    # ======================================

    with st.expander("View StandardScaler Parameters"):

        st.json(result["scaler_parameters"])

    # ======================================
    # EXPORT RESULTS
    # ======================================

    st.divider()
    st.subheader("14. Export Results")

    csv_data = comparison_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Predictions CSV",
        data=csv_data,
        file_name=f"mlforge_{result['experiment_id']}.csv",
        mime="text/csv",
        width="stretch"
    )