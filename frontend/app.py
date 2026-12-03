import streamlit as st
import plotly.graph_objects as go

from utils.api_client import check_backend_health
from utils.dataset_context import render_global_dataset_selector


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MLForge | Machine Learning Studio",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0b1120;
}

[data-testid="stAppViewContainer"] {
    background-color: #0b1120;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263244;
}

[data-testid="stHeader"] {
    background-color: rgba(11, 17, 32, 0.9);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #f8fafc;
}

p, label {
    color: #cbd5e1;
}

.metric-card {
    background: linear-gradient(
        135deg,
        #172554,
        #111827
    );
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #334155;
    min-height: 130px;
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 700;
    margin-top: 10px;
}

.metric-description {
    color: #38bdf8;
    font-size: 12px;
    margin-top: 6px;
}

.section-card {
    background-color: #111827;
    border: 1px solid #263244;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 15px;
}

.status-online {
    color: #4ade80;
    font-weight: 700;
}

.status-offline {
    color: #f87171;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 8px;
    border: 1px solid #334155;
    background-color: #1d4ed8;
    color: white;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #2563eb;
    border-color: #60a5fa;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE
# ==========================================

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Dashboard"


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 22px 0;">
            <h1 style="color:#38bdf8; margin-bottom:0;">
                MLForge
            </h1>
            <p style="color:#94a3b8; font-size:13px;">
                Machine Learning Studio
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### WORKSPACE")

    pages = [
        "Dashboard",
        "Dataset Explorer",
        "Preprocessing",
        "Feature Selection",
        "Algorithm Playground",
        "Model Training",
        "Model Evaluation",
        "Prediction",
        "Experiment History"
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        key="selected_page",
        label_visibility="collapsed"
    )

    st.divider()

    # ==========================================
    # GLOBAL DATASET SELECTOR
    # ==========================================

    render_global_dataset_selector()

    st.divider()

    st.markdown("### SYSTEM")

    if st.button("Check Backend Status", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.markdown(
        """
        <div style="padding-top:20px;">
            <p style="color:#64748b; font-size:12px;">
                MLForge v1.0.0
            </p>
            <p style="color:#64748b; font-size:11px;">
                Built with Python
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# HEADER
# ==========================================

st.markdown(
    """
    <div style="margin-bottom:25px;">
        <h1 style="font-size:34px;">
            Machine Learning Workspace
        </h1>
        <p style="color:#94a3b8;">
            Build, train, evaluate and experiment
            with machine learning algorithms.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# BACKEND CONNECTION
# ==========================================

@st.cache_data(ttl=10)
def get_health():
    return check_backend_health()


health = get_health()


# ==========================================
# DASHBOARD
# ==========================================

def show_dashboard():

    # Backend status
    st.markdown("### System Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">ML Algorithms</div>
                <div class="metric-value">Python</div>
                <div class="metric-description">
                    NumPy-based engine
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Backend</div>
                <div class="metric-value">FastAPI</div>
                <div class="metric-description">
                    REST API architecture
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Frontend</div>
                <div class="metric-value">Streamlit</div>
                <div class="metric-description">
                    Python web interface
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col4:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-title">Visualization</div>
                <div class="metric-value">Plotly</div>
                <div class="metric-description">
                    Interactive analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    # Backend status
    st.markdown("### Backend Connectivity")

    if health["connected"]:

        backend_data = health["data"]

        st.success(
            f"Backend connected: "
            f"{backend_data.get('application', 'MLForge')} "
            f"v{backend_data.get('version', 'Unknown')}"
        )

        with st.expander("View backend information"):
            st.json(backend_data)

    else:

        st.error("Backend is currently unavailable.")

        st.caption(
            "Start the FastAPI server in another terminal "
            "to establish the connection."
        )

        with st.expander("Connection details"):
            st.code(health["error"])

    st.write("")

    # Project modules
    st.markdown("### MLForge Modules")

    module_data = [
        (
            "Supervised Learning",
            "Regression, classification and prediction."
        ),
        (
            "Unsupervised Learning",
            "Clustering and dimensionality reduction."
        ),
        (
            "Ensemble Learning",
            "Bagging, boosting and random forests."
        ),
        (
            "Data Management",
            "CSV loading, exploration and preparation."
        ),
        (
            "Preprocessing",
            "Scaling, encoding, imputation and pipelines."
        ),
        (
            "Model Evaluation",
            "Metrics, validation and performance analysis."
        )
    ]

    module_columns = st.columns(3)

    for index, (title, description) in enumerate(module_data):

        with module_columns[index % 3]:

            st.markdown(
                f"""
                <div class="section-card">
                    <h4 style="color:#38bdf8;">
                        {title}
                    </h4>
                    <p style="font-size:13px;">
                        {description}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    # Roadmap
    st.markdown("### Development Roadmap")

    roadmap = [
        "Machine Learning Algorithms",
        "Dataset Management",
        "Preprocessing Engine",
        "FastAPI Backend",
        "Streamlit Frontend",
        "Database Integration",
        "Model Training Interface",
        "Experiment Management"
    ]

    for index, item in enumerate(roadmap):

        st.markdown(
            f"""
            <div style="
                padding:10px;
                border-bottom:1px solid #263244;
                color:#cbd5e1;
            ">
                <span style="color:#38bdf8;">
                    {index + 1:02d}
                </span>
                &nbsp;&nbsp; {item}
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# PLACEHOLDER PAGES
# ==========================================

def show_placeholder(page_name):

    st.markdown(
        f"# {page_name}"
    )

    st.info(
        f"The {page_name} module is planned for an upcoming "
        "development phase."
    )

    st.markdown(
        """
        This workspace will be connected to the MLForge
        machine learning engine and FastAPI backend.
        """
    )

# ==========================================
# PAGE ROUTING
# ==========================================

if selected_page == "Dashboard":
    show_dashboard()

elif selected_page == "Dataset Explorer":
    from pages.dataset_explorer import render_dataset_explorer
    render_dataset_explorer()

elif selected_page == "Preprocessing":
    from pages.preprocessing import render_preprocessing
    render_preprocessing()

elif selected_page == "Algorithm Playground":
    from pages.algorithm_playground import render_algorithm_playground
    render_algorithm_playground()

elif selected_page == "Feature Selection":
    from pages.feature_selection import render_feature_selection
    render_feature_selection()

else:
    show_placeholder(selected_page)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748b;
        font-size:12px;
        padding:15px;
    ">
        MLForge | Machine Learning Studio |
        Powered by Python
    </div>
    """,
    unsafe_allow_html=True
)