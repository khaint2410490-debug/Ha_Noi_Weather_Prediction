"""Tham số dùng chung. Muốn sửa thì hai người thống nhất trước."""
from pathlib import Path

ROOT = Path(__file__).parent
RAW_DATA = ROOT / "data" / "hanoi_weather.csv"
READY_DATA = ROOT / "data" / "data_ready.csv"

TRAIN_END = "2017-12-31"   # train: 2009 -> 2017
VAL_END = "2019-12-31"     # val: 2018 -> 2019, test: 2020 -> hết
RAIN_THRESHOLD_MM = 1.0    # mưa trên ngưỡng này mới tính là "có mưa"
RANDOM_STATE = 42

FEATURES = [
    "max", "min", "temp_range", "wind", "wind_sin", "wind_cos",
    "rain", "rain_3d", "rain_7d", "humidi", "cloud",
    "pressure", "pressure_change", "month",
]
