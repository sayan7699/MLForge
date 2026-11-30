ALGORITHM_REGISTRY = [
    {
        "id": "linear_regression",
        "name": "Linear Regression",
        "category": "Supervised Learning",
        "task_type": "regression",
        "description": "Predicts continuous values using a linear relationship between features and target.",
        "parameters": [
            {
                "name": "learning_rate",
                "type": "float",
                "default": 0.01,
                "description": "Step size used during gradient descent."
            },
            {
                "name": "n_iterations",
                "type": "integer",
                "default": 1000,
                "description": "Number of training iterations."
            }
        ]
    },
    {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "category": "Supervised Learning",
        "task_type": "classification",
        "description": "Classification algorithm that estimates class probabilities.",
        "parameters": [
            {
                "name": "learning_rate",
                "type": "float",
                "default": 0.01,
                "description": "Gradient descent learning rate."
            },
            {
                "name": "n_iterations",
                "type": "integer",
                "default": 1000,
                "description": "Number of training iterations."
            }
        ]
    },
    {
        "id": "polynomial_regression",
        "name": "Polynomial Regression",
        "category": "Supervised Learning",
        "task_type": "regression",
        "description": "Models nonlinear relationships using polynomial features.",
        "parameters": [
            {
                "name": "degree",
                "type": "integer",
                "default": 2,
                "description": "Polynomial degree."
            }
        ]
    },
    {
        "id": "knn",
        "name": "K-Nearest Neighbors",
        "category": "Supervised Learning",
        "task_type": "classification",
        "description": "Predicts classes based on the nearest training samples.",
        "parameters": [
            {
                "name": "n_neighbors",
                "type": "integer",
                "default": 5,
                "description": "Number of neighboring samples."
            }
        ]
    },
    {
        "id": "decision_tree",
        "name": "Decision Tree",
        "category": "Supervised Learning",
        "task_type": "classification",
        "description": "Uses a tree structure to make predictions.",
        "parameters": [
            {
                "name": "max_depth",
                "type": "integer",
                "default": 5,
                "description": "Maximum tree depth."
            }
        ]
    },
    {
        "id": "naive_bayes",
        "name": "Naive Bayes",
        "category": "Supervised Learning",
        "task_type": "classification",
        "description": "Probabilistic classifier based on Bayes' theorem.",
        "parameters": []
    },
    {
        "id": "svm",
        "name": "Support Vector Machine",
        "category": "Supervised Learning",
        "task_type": "classification",
        "description": "Finds decision boundaries that maximize class separation.",
        "parameters": [
            {
                "name": "C",
                "type": "float",
                "default": 1.0,
                "description": "Regularization parameter."
            },
            {
                "name": "kernel",
                "type": "string",
                "default": "rbf",
                "options": ["linear", "poly", "rbf"],
                "description": "Kernel function."
            }
        ]
    },
    {
        "id": "random_forest",
        "name": "Random Forest",
        "category": "Ensemble Learning",
        "task_type": "classification",
        "description": "Combines multiple decision trees to improve predictive performance.",
        "parameters": [
            {
                "name": "n_estimators",
                "type": "integer",
                "default": 100,
                "description": "Number of trees."
            },
            {
                "name": "max_depth",
                "type": "integer",
                "default": 5,
                "description": "Maximum depth of each tree."
            }
        ]
    },
    {
        "id": "bagging",
        "name": "Bagging",
        "category": "Ensemble Learning",
        "task_type": "classification",
        "description": "Combines models trained on bootstrap samples.",
        "parameters": [
            {
                "name": "n_estimators",
                "type": "integer",
                "default": 10,
                "description": "Number of base estimators."
            }
        ]
    },
    {
        "id": "adaboost",
        "name": "AdaBoost",
        "category": "Ensemble Learning",
        "task_type": "classification",
        "description": "Sequentially combines weak learners by emphasizing misclassified samples.",
        "parameters": [
            {
                "name": "n_estimators",
                "type": "integer",
                "default": 50,
                "description": "Number of boosting estimators."
            }
        ]
    },
    {
        "id": "gradient_boosting",
        "name": "Gradient Boosting",
        "category": "Ensemble Learning",
        "task_type": "regression",
        "description": "Builds an additive predictive model by optimizing residual errors.",
        "parameters": [
            {
                "name": "n_estimators",
                "type": "integer",
                "default": 100,
                "description": "Number of boosting stages."
            },
            {
                "name": "learning_rate",
                "type": "float",
                "default": 0.1,
                "description": "Contribution of each estimator."
            }
        ]
    },
    {
        "id": "kmeans",
        "name": "K-Means",
        "category": "Unsupervised Learning",
        "task_type": "clustering",
        "description": "Partitions observations into K clusters.",
        "parameters": [
            {
                "name": "n_clusters",
                "type": "integer",
                "default": 3,
                "description": "Number of clusters."
            }
        ]
    },
    {
        "id": "hierarchical_clustering",
        "name": "Hierarchical Clustering",
        "category": "Unsupervised Learning",
        "task_type": "clustering",
        "description": "Creates a hierarchy of clusters based on sample similarity.",
        "parameters": []
    },
    {
        "id": "dbscan",
        "name": "DBSCAN",
        "category": "Unsupervised Learning",
        "task_type": "clustering",
        "description": "Density-based clustering that identifies clusters and noise.",
        "parameters": [
            {
                "name": "eps",
                "type": "float",
                "default": 0.5,
                "description": "Neighborhood radius."
            },
            {
                "name": "min_samples",
                "type": "integer",
                "default": 5,
                "description": "Minimum samples required to form a dense region."
            }
        ]
    },
    {
        "id": "pca",
        "name": "Principal Component Analysis",
        "category": "Unsupervised Learning",
        "task_type": "dimensionality_reduction",
        "description": "Reduces feature dimensions while retaining important variance.",
        "parameters": [
            {
                "name": "n_components",
                "type": "integer",
                "default": 2,
                "description": "Number of principal components."
            }
        ]
    }
]


class AlgorithmRegistry:

    @staticmethod
    def get_all_algorithms():
        return ALGORITHM_REGISTRY

    @staticmethod
    def get_algorithm(algorithm_id):
        for algorithm in ALGORITHM_REGISTRY:
            if algorithm["id"] == algorithm_id:
                return algorithm

        return None

    @staticmethod
    def get_by_category(category):
        return [
            algorithm
            for algorithm in ALGORITHM_REGISTRY
            if algorithm["category"].lower() == category.lower()
        ]

    @staticmethod
    def get_categories():
        return sorted({
            algorithm["category"]
            for algorithm in ALGORITHM_REGISTRY
        })