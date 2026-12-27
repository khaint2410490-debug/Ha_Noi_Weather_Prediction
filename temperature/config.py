"""Tham số riêng của phần dự đoán nhiệt độ (người B)."""
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
TARGET = "max_tomorrow"
MODEL_PATH = Path(__file__).parent / "temp_models.joblib"

# Các giá trị thử, chọn theo MAE thấp nhất trên val
TREE_MAX_DEPTHS = (3, 5, 8, None)
FOREST_ESTIMATORS = (100, 300)
FOREST_MAX_DEPTHS = (5, 10, None)
