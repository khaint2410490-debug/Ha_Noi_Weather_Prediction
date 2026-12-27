"""Demo: dự đoán nhiệt độ cao nhất ngày mai bằng model đã lưu.

Chạy: python -m temperature.demo 2020-03-10
"""
import sys

import joblib
import pandas as pd

import config
from temperature import config as temp_config


def run(date):
    saved = joblib.load(temp_config.MODEL_PATH)
    model = saved["models"]["random_forest"]

    df = pd.read_csv(config.READY_DATA)
    row = df[df["date"] == date]
    if row.empty:
        sys.exit(f"Không có ngày {date} trong dữ liệu ({df['date'].min()} đến {df['date'].max()})")

    pred = model.predict(row[saved["features"]])[0]
    actual = row[temp_config.TARGET].iloc[0]
    print(f"Ngày {date}: cao nhất hôm nay {row['max'].iloc[0]}°C")
    print(f"Dự đoán cao nhất ngày mai: {pred:.1f}°C")
    print(f"Thực tế: {actual}°C (lệch {abs(actual - pred):.1f}°C)")
    if row["split"].iloc[0] == "train":
        print("Lưu ý: ngày này nằm trong tập train, model đã thấy khi học.")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "2020-03-10")
