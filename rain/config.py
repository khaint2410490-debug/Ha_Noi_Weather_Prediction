"""Tham số riêng của phần dự đoán mưa (người A)."""
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
TARGET = "rain_label"

TRAIN_VARIANTS = {
    "v1": {
        "pearson_feature_count": 10,
        "knn_neighbors": (3, 5, 9, 15),
        "perceptron_max_iter": (100, 500, 1000),
        "perceptron_tolerance": 1e-3,
        "svm_kernels": ("linear", "rbf"),
        "svm_c_values": (0.1, 1.0, 10.0),
        "tree_max_depths": (3, 5, 8, None),
        "forest_estimators": (100, 300),
        "forest_max_depths": (5, 10, None),
    },
    "v2": {
        "pearson_feature_count": 8,
        "knn_neighbors": (5, 7, 11),
        "perceptron_max_iter": (200, 800),
        "perceptron_tolerance": 1e-4,
        "svm_kernels": ("linear", "rbf"),
        "svm_c_values": (0.5, 2.0),
        "tree_max_depths": (4, 6, 10),
        "forest_estimators": (200, 400),
        "forest_max_depths": (8, 12),
    },
    "v3": {
        "pearson_feature_count": 12,
        "knn_neighbors": (3, 9, 15, 21),
        "perceptron_max_iter": (300, 1000),
        "perceptron_tolerance": 1e-3,
        "svm_kernels": ("linear", "rbf"),
        "svm_c_values": (0.01, 0.1, 1.0),
        "tree_max_depths": (3, 5, 8, 12, None),
        "forest_estimators": (300, 500),
        "forest_max_depths": (6, 10, 14, None),
    },
}
