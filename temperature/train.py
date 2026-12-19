"""Dự đoán nhiệt độ cao nhất ngày mai (người B)."""
import pandas as pd

import config
from temperature import config as temp_config


def run():
    df = pd.read_csv(config.READY_DATA)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))

    X_train, y_train = train[config.FEATURES], train[temp_config.TARGET]
    X_val, y_val = val[config.FEATURES], val[temp_config.TARGET]
    X_test, y_test = test[config.FEATURES], test[temp_config.TARGET]

    print(f"[temp] train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
    # TODO: baseline, Linear Regression, Decision Tree, Random Forest
