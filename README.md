# MLForge

**MLForge** is a Python-based machine learning playground that brings together machine learning algorithms implemented from scratch, dataset exploration, preprocessing, feature selection, model training, and evaluation in one application.

The project combines a **Streamlit frontend**, a **FastAPI backend**, and a NumPy-based machine learning library. Its goal is to make machine learning workflows easier to explore while keeping the core algorithm implementations understandable and testable.

> **Project status:** MLForge is actively under development. The algorithm library and core dataset, preprocessing, feature-selection, and training workflows are implemented. The current backend training service supports Linear Regression; additional registered algorithms can be integrated into training in future updates.

---

## Contents

- [Features](#features)
- [Technology Stack](#technology-stack)
- [Machine Learning Algorithms](#machine-learning-algorithms)
- [Project Structure](#project-structure)
- [Application Architecture](#application-architecture)
- [Getting Started](#getting-started)
- [Running MLForge](#running-mlforge)
- [API Endpoints](#api-endpoints)
- [Running Tests](#running-tests)
- [Development Workflow](#development-workflow)
- [Roadmap](#roadmap)

---

## Features

### Dataset Management
- Upload CSV datasets through the Streamlit interface.
- Browse available datasets using a shared dataset selector.
- Preview dataset rows and inspect dataset information.
- Explore numerical and categorical columns and basic dataset statistics.
- Load dataset previews in pages rather than loading the entire dataset into the table view.

### Preprocessing Studio
- Handle missing values using supported imputation strategies.
- Encode categorical columns using Label Encoding and One-Hot Encoding.
- Scale numerical features using StandardScaler and MinMaxScaler.
- Remove duplicate rows.
- Replace infinite values during preprocessing.
- Save processed data as a new dataset and retain preprocessing history.

### Feature Selection Studio
- **Variance Threshold:** remove features with low variance.
- **Correlation Selection:** identify and remove highly correlated features.
- **SelectKBest:** rank features using ANOVA F-test scoring for classification or regression.
- Inspect selected and removed features and their scores.
- Save the selected-feature dataset separately from the source dataset.

### Algorithm Playground
- Browse algorithms by learning category.
- Inspect algorithm descriptions and supported parameters.
- Configure available hyperparameters.
- Select a dataset, target column, and input features.
- Submit supported configurations to the backend training service.

### Model Training and Evaluation
- Train a Linear Regression model through the current API training workflow.
- Split data into training and testing sets.
- Scale features using parameters learned from the training split.
- View regression metrics, predictions, actual values, and training-loss information.
- Inspect model and scaler parameters.
- Export prediction results.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Numerical computing | NumPy |
| Data handling | Pandas |
| Frontend | Streamlit |
| Backend/API | FastAPI |
| API schemas and validation | Pydantic |
| HTTP communication | HTTPX |
| Visualization | Plotly, Matplotlib |
| Testing | Pytest |
| Development environment | Python virtual environment |

---

## Machine Learning Algorithms

The algorithm library contains implementations organized by learning task.

### Supervised Learning

| Algorithm | Module |
|---|---|
| Linear Regression | `algorithms/supervised/linear_regression.py` |
| Logistic Regression | `algorithms/supervised/logistic_regression.py` |
| Polynomial Regression | `algorithms/supervised/polynomial_regression.py` |
| K-Nearest Neighbors (KNN) | `algorithms/supervised/knn.py` |
| Decision Tree | `algorithms/supervised/decision_tree.py` |
| Naive Bayes | `algorithms/supervised/naive_bayes.py` |
| Support Vector Machine (SVM) | `algorithms/supervised/svm.py` |

### Ensemble Learning

| Algorithm | Module |
|---|---|
| Random Forest | `algorithms/ensemble/random_forest.py` |
| Bagging | `algorithms/ensemble/bagging.py` |
| AdaBoost | `algorithms/ensemble/adaboost.py` |
| Gradient Boosting | `algorithms/ensemble/gradient_boosting.py` |

### Unsupervised Learning

| Algorithm | Module |
|---|---|
| K-Means | `algorithms/unsupervised/kmeans.py` |
| Hierarchical Clustering | `algorithms/unsupervised/hierarchical_clustering.py` |
| DBSCAN | `algorithms/unsupervised/dbscan.py` |
| Principal Component Analysis (PCA) | `algorithms/unsupervised/pca.py` |

### Evaluation

The evaluation package includes:

- Train-test splitting
- K-fold cross-validation
- Classification metrics
- Regression metrics
- ROC curve and AUC utilities

### Preprocessing

The preprocessing package includes:

- Simple Imputer
- Label Encoder
- One-Hot Encoder
- Standard Scaler
- Min-Max Scaler
- Preprocessing Pipeline

### Feature Selection

The feature-selection package includes:

- Variance Threshold
- Correlation Selector
- SelectKBest
- `f_classif`
- `f_regression`

---

## Project Structure

```text
MLForge/
│
├── algorithms/                         # Core ML algorithms and utilities
│   ├── supervised/                     # Regression and classification
│   │   ├── linear_regression.py
│   │   ├── logistic_regression.py
│   │   ├── polynomial_regression.py
│   │   ├── knn.py
│   │   ├── decision_tree.py
│   │   ├── naive_bayes.py
│   │   └── svm.py
│   │
│   ├── unsupervised/                   # Clustering and dimensionality reduction
│   │   ├── kmeans.py
│   │   ├── hierarchical_clustering.py
│   │   ├── dbscan.py
│   │   └── pca.py
│   │
│   ├── ensemble/                       # Ensemble learning methods
│   │   ├── random_forest.py
│   │   ├── bagging.py
│   │   ├── adaboost.py
│   │   └── gradient_boosting.py
│   │
│   ├── evaluation/                     # Metrics and validation utilities
│   │   ├── classification_metrics.py
│   │   ├── regression_metrics.py
│   │   ├── roc_auc.py
│   │   ├── train_test_split.py
│   │   └── cross_validation.py
│   │
│   ├── preprocessing/                  # Data transformation tools
│   │   ├── simple_imputer.py
│   │   ├── label_encoder.py
│   │   ├── onehot_encoder.py
│   │   ├── standard_scaler.py
│   │   ├── minmax_scaler.py
│   │   └── pipeline.py
│   │
│   ├── feature_selection/
│   │   └── feature_selection.py
│   │
│   └── data/                            # Dataset loading and preparation
│       ├── dataset_loader.py
│       ├── dataset_explorer.py
│       └── data_preparation.py
│
├── backend/                             # FastAPI application
│   ├── app/
│   │   ├── main.py                      # FastAPI application entry point
│   │   ├── config.py                    # Backend configuration
│   │   ├── api/
│   │   │   ├── router.py                # API router registration
│   │   │   └── routes/
│   │   │       ├── health.py
│   │   │       ├── datasets.py
│   │   │       ├── algorithms.py
│   │   │       ├── training.py
│   │   │       ├── preprocessing.py
│   │   │       └── feature_selection.py
│   │   ├── schemas/                     # Pydantic request/response schemas
│   │   └── services/                    # Application business logic
│   │       ├── dataset_service.py
│   │       ├── algorithm_registry.py
│   │       ├── training_service.py
│   │       ├── preprocessing_service.py
│   │       └── feature_selection_service.py
│   │
│   └── tests/                           # Backend and API tests
│
├── frontend/                            # Streamlit application
│   ├── app.py                            # Frontend entry point
│   ├── pages/
│   │   ├── dataset_explorer.py
│   │   ├── algorithm_playground.py
│   │   ├── preprocessing.py
│   │   └── feature_selection.py
│   ├── components/                       # Reusable UI components
│   └── utils/
│       ├── api_client.py                 # Frontend-to-backend HTTP client
│       └── dataset_context.py            # Shared active-dataset state
│
├── datasets/                             # Local dataset storage
├── notebooks/                            # Experiments and demonstrations
├── tests/                                # Tests for the algorithm library
├── requirements.txt                      # Python dependencies
├── pyproject.toml                        # Python package/build configuration
└── README.md
```

---

## Application Architecture

MLForge is separated into three main layers:

```text
┌────────────────────────────────────────────┐
│             Streamlit Frontend             │
│                                            │
│  Dataset Explorer | Algorithm Playground  │
│  Preprocessing Studio | Feature Selection │
└──────────────────────┬─────────────────────┘
                       │ HTTP / JSON
                       ▼
┌────────────────────────────────────────────┐
│                FastAPI Backend             │
│                                            │
│  API Routes → Pydantic Schemas → Services  │
└──────────────────────┬─────────────────────┘
                       │
                       ▼
┌────────────────────────────────────────────┐
│             ML Algorithms Library          │
│                                            │
│  NumPy Algorithms | Data | Preprocessing   │
│  Feature Selection | Evaluation            │
└────────────────────────────────────────────┘
```

The Streamlit frontend communicates with FastAPI through the API client in `frontend/utils/api_client.py`. The backend routes requests to application services, while the reusable machine learning implementations live in the `algorithms/` package.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/sayan7699/MLForge.git
cd MLForge
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can use Command Prompt or configure your PowerShell execution policy for your user account.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running MLForge

Run the backend and frontend in **two separate terminals**.

### Terminal 1: Start the FastAPI backend

Activate the virtual environment, then run:

```powershell
python -m uvicorn backend.app.main:app --reload
```

Backend base URL:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Terminal 2: Start the Streamlit frontend

Activate the virtual environment, then run:

```powershell
python -m streamlit run frontend/app.py
```

Open the local frontend address displayed in the terminal. The default Streamlit address is:

```text
http://localhost:8501
```

Keep the backend running while using the frontend.

---

## API Endpoints

The current API prefix is `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Check backend health |
| POST | `/api/v1/datasets/upload` | Upload a CSV dataset |
| GET | `/api/v1/datasets/` | List available datasets |
| GET | `/api/v1/datasets/{dataset_id}/preview` | Get a paginated dataset preview |
| GET | `/api/v1/datasets/{dataset_id}/info` | Get dataset information |
| GET | `/api/v1/datasets/{dataset_id}/analysis` | Get dataset analysis |
| GET | `/api/v1/algorithms/` | List registered algorithms |
| GET | `/api/v1/algorithms/{algorithm_id}` | Get algorithm details |
| POST | `/api/v1/training/train` | Train a supported model |
| GET | `/api/v1/preprocessing/preview/{dataset_id}` | Preview preprocessing information |
| POST | `/api/v1/preprocessing/apply` | Apply preprocessing |
| GET | `/api/v1/preprocessing/history/{dataset_id}` | Retrieve preprocessing history |
| POST | `/api/v1/feature-selection/apply` | Apply feature selection |

API schemas and validation are implemented with Pydantic. For request and response details, use the interactive Swagger documentation at `/docs` while the backend is running.

---

## Running Tests

Run the complete test suite from the project root:

```powershell
python -m pytest -v
```

Run algorithm-library tests:

```powershell
python -m pytest tests/ -v
```

Run backend tests:

```powershell
python -m pytest backend/tests/ -v
```

Run a specific test module:

```powershell
python -m pytest tests/test_linear_regression.py -v
```

---

## Development Workflow

A typical local development cycle:

```powershell
# Get the latest version
git pull origin main

# Make and test your changes
python -m pytest

# Stage changes
git add .

# Commit changes
git commit -m "feat: Describe your changes"

# Push changes to GitHub
git push
```

Avoid committing virtual environments, secrets, generated caches, or private uploaded datasets. Keep local configuration and credentials out of version control.

---

## Roadmap

Planned areas for continued development include:

- Expand backend model training support beyond Linear Regression.
- Integrate preprocessing and feature selection into a leakage-safe training pipeline.
- Add experiment tracking and persistence.
- Add a database-backed experiment history.
- Expand model evaluation visualizations.
- Improve reusable frontend components and user experience.
- Add continuous integration with GitHub Actions.
- Deploy the frontend and backend as a live application.

---

## Contributing

Contributions, suggestions, and bug reports are welcome. For substantial changes, consider opening an issue first to discuss the proposed improvement.

When contributing:
1. Keep algorithm implementations modular.
2. Add or update tests for changed behavior.
3. Run the test suite before submitting changes.
4. Use clear commit messages.

---

## License

This repository's license should be specified in the root-level `LICENSE` file. Check the repository for the selected license before reusing or distributing this project.

---

**Built with Python, NumPy, FastAPI, and Streamlit.**
