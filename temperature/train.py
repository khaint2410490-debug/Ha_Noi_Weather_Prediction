"""Dự đoán nhiệt độ cao nhất ngày mai (người B)."""
import time

import joblib
import matplotlib
matplotlib.use("Agg")  # chỉ lưu file, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import config
from temperature import config as temp_config


def score(name, y_true, y_pred, train_time, predict_time):
    """Một dòng kết quả: MAE, RMSE (°C) và thời gian."""
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "train_s": train_time,
        "predict_s": predict_time,
    }


def run():
    df = pd.read_csv(config.READY_DATA)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))

    X_train, y_train = train[config.FEATURES], train[temp_config.TARGET]
    X_val, y_val = val[config.FEATURES], val[temp_config.TARGET]
    X_test, y_test = test[config.FEATURES], test[temp_config.TARGET]

    print(f"[temp] train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
    started_at = time.perf_counter()
    rows = []
    fitted = {}  # model đã train, để lưu ra file

    # 1. Baseline: mai bằng hôm nay (không học gì nên không có thời gian train)
    rows.append(score("baseline", y_test, X_test["max"], 0.0, 0.0))

    # 2. Linear Regression: cần chuẩn hoá, scaler học từ train rồi áp cho val/test
    model = make_pipeline(StandardScaler(), LinearRegression())
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    rows.append(score("linear_regression", y_test, pred, train_time, predict_time))
    fitted["linear_regression"] = model

    # 3. Decision Tree: chọn max_depth có MAE thấp nhất trên val
    best_depth, best_mae = None, float("inf")
    for depth in temp_config.TREE_MAX_DEPTHS:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=config.RANDOM_STATE)
        tree.fit(X_train, y_train)
        mae = mean_absolute_error(y_val, tree.predict(X_val))
        print(f"[temp] tree max_depth={depth}: val MAE {mae:.3f}")
        if mae < best_mae:
            best_depth, best_mae = depth, mae

    # Chọn xong mới chấm trên test, một lần duy nhất
    model = DecisionTreeRegressor(max_depth=best_depth, random_state=config.RANDOM_STATE)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    rows.append(score(f"decision_tree(depth={best_depth})", y_test, pred, train_time, predict_time))
    fitted["decision_tree"] = model

    # 4. Random Forest: chọn (n_estimators, max_depth) có MAE thấp nhất trên val
    best_params, best_mae = None, float("inf")
    for n in temp_config.FOREST_ESTIMATORS:
        for depth in temp_config.FOREST_MAX_DEPTHS:
            forest = RandomForestRegressor(
                n_estimators=n, max_depth=depth, random_state=config.RANDOM_STATE, n_jobs=-1
            )
            forest.fit(X_train, y_train)
            mae = mean_absolute_error(y_val, forest.predict(X_val))
            print(f"[temp] forest n_estimators={n}, max_depth={depth}: val MAE {mae:.3f}")
            if mae < best_mae:
                best_params, best_mae = (n, depth), mae

    assert best_params is not None
    n, depth = best_params
    model = RandomForestRegressor(
        n_estimators=n, max_depth=depth, random_state=config.RANDOM_STATE, n_jobs=-1
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_time = time.perf_counter() - t0
    rows.append(score(f"random_forest(n={n},depth={depth})", y_test, pred, train_time, predict_time))
    fitted["random_forest"] = model
    temp_config.RESULTS.mkdir(exist_ok=True)

    # Biểu đồ cho Random Forest (model cuối vòng trên, cũng là model tốt nhất)
    # 1. Dự đoán so với thực tế theo thời gian
    fig, ax = plt.subplots(figsize=(12, 4))
    dates = pd.to_datetime(test["date"])
    ax.plot(dates.to_numpy(), y_test.to_numpy(dtype=float), label="Thực tế", linewidth=1)
    ax.plot(dates.to_numpy(), pred, label="Dự đoán", linewidth=1)
    ax.set_ylabel("Nhiệt độ cao nhất ngày mai (°C)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(temp_config.RESULTS / "pred_vs_actual.png", dpi=150)
    plt.close(fig)

    # 2. Phân bố sai số (thực tế - dự đoán)
    residuals = y_test.to_numpy(dtype=float) - pred
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(residuals, bins=30)
    ax.axvline(0, color="red", linewidth=1)
    ax.set_xlabel("Sai số = thực tế - dự đoán (°C)")
    ax.set_ylabel("Số ngày")
    fig.tight_layout()
    fig.savefig(temp_config.RESULTS / "residuals.png", dpi=150)
    plt.close(fig)

    # 3. Feature nào quan trọng nhất
    importance = pd.Series(model.feature_importances_, index=config.FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(importance.index.tolist(), importance.to_numpy(dtype=float))
    ax.set_xlabel("Độ quan trọng")
    fig.tight_layout()
    fig.savefig(temp_config.RESULTS / "feature_importance.png", dpi=150)
    plt.close(fig)
    print(importance.sort_values(ascending=False).head(5).round(3).to_string())

    # Ghi bảng sau cùng để tổng thời gian gồm cả chọn tham số và vẽ biểu đồ (như phần mưa)
    results = pd.DataFrame(rows)
    results["total_runtime_s"] = time.perf_counter() - started_at
    results.to_csv(temp_config.RESULTS / "metrics.csv", index=False)
    print(results.round(3).to_string(index=False))

    joblib.dump({"features": config.FEATURES, "models": fitted}, temp_config.MODEL_PATH, compress=3)
    print(f"[temp] đã lưu model vào {temp_config.MODEL_PATH}")
