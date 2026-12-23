"""Đọc dữ liệu gốc -> tạo đặc trưng, gắn nhãn, chia tập -> data_ready.csv."""
import numpy as np
import pandas as pd
from pandas import DatetimeIndex

import config

WIND_DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                   "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def run():
    df = pd.read_csv(config.RAW_DATA, parse_dates=["date"], index_col="date")

    unknown = set(df["wind_d"]) - set(WIND_DIRECTIONS)
    assert not unknown, f"Hướng gió lạ: {unknown}"

    # Thêm lại các ngày bị thiếu (dòng trống), để "hôm qua" và "ngày mai"
    # luôn đúng là ngày liền kề.
    df = df.asfreq("D")
    df.index = DatetimeIndex(df.index)

    # Hướng gió là vòng tròn (NNW nằm cạnh N) nên đổi sang sin/cos.
    angle = df["wind_d"].map({d: i * 22.5 for i, d in enumerate(WIND_DIRECTIONS)})
    df["wind_sin"] = np.sin(np.radians(angle))
    df["wind_cos"] = np.cos(np.radians(angle))

    # Đặc trưng chỉ dùng dữ liệu từ hôm nay trở về trước.
    df["temp_range"] = df["max"] - df["min"]
    df["pressure_change"] = df["pressure"].diff()
    df["rain_3d"] = df["rain"].rolling(3).sum()
    df["rain_7d"] = df["rain"].rolling(7).sum()
    df["month"] = np.array([str(date)[5:7] for date in df.index], dtype=int)

    # Đáp án: chuyện xảy ra ngày mai.
    rain_tomorrow = df["rain"].shift(-1)
    df["max_tomorrow"] = df["max"].shift(-1)
    df["rain_label"] = (rain_tomorrow > config.RAIN_THRESHOLD_MM).astype(int)

    # Bỏ dòng thiếu đặc trưng hoặc không biết ngày mai.
    df = df.dropna(subset=config.FEATURES + ["max_tomorrow"])

    df["split"] = "test"
    df.loc[df.index <= config.VAL_END, "split"] = "val"
    df.loc[df.index <= config.TRAIN_END, "split"] = "train"

    columns = config.FEATURES + ["rain_label", "max_tomorrow", "split"]
    df[columns].to_csv(config.READY_DATA, float_format="%.4f")

    print(f"Đã ghi {len(df)} dòng vào {config.READY_DATA.name}")
    print(df.groupby("split", sort=False)["rain_label"].agg(["size", "mean"]).round(3))
