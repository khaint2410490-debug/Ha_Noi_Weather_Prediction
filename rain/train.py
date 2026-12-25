"""Dự đoán ngày mai có mưa không bằng phân loại nhị phân."""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from rain import config as rain_config
from rain import evaluation


def run():
    df = pd.read_csv(config.READY_DATA)
    train, val, test = (
        df[df["split"] == split]
        for split in ("train", "val", "test")
    )
    X_train_all = train[config.FEATURES]
    y_train = train[rain_config.TARGET]
    X_val_all = val[config.FEATURES]
    y_val = val[rain_config.TARGET]
    X_test_all = test[config.FEATURES]
    y_test = test[rain_config.TARGET]

    print(
        f"[rain] train {X_train_all.shape}, "
        f"val {X_val_all.shape}, test {X_test_all.shape}"
    )

    for variant_name, parameters in rain_config.TRAIN_VARIANTS.items():
        variant_started_at = time.perf_counter()
        print(f"\n[rain] === {variant_name} ===")

        correlation = X_train_all.corrwith(y_train).abs().sort_values(
            ascending=False
        )
        feature_count = parameters["pearson_feature_count"]
        features = correlation.head(feature_count).index.tolist()
        X_train = X_train_all[features]
        X_val = X_val_all[features]
        X_test = X_test_all[features]

        print(f"[rain] Pearson top-{feature_count}:")
        print(correlation.head(feature_count).round(3).to_string())

        rows = []
        fitted_models = {}

        baseline = DummyClassifier(strategy="most_frequent")
        t0 = time.perf_counter()
        baseline.fit(X_train, y_train)
        baseline_train_time = time.perf_counter() - t0
        pred = baseline.predict(X_test)
        fitted_models["baseline"] = baseline
        rows.append(
            evaluation.score(
                "baseline",
                y_test,
                pred,
                baseline_train_time,
                0.0,
                evaluation.predict_scores(baseline, X_test),
            )
        )

        # Baseline thứ hai: mai giống hôm nay (cùng kiểu mốc với phần nhiệt độ), không cần train
        pred = (X_test_all["rain"] > config.RAIN_THRESHOLD_MM).astype(int)
        rows.append(
            evaluation.score("baseline_persistence", y_test, pred, 0.0, 0.0, pred)
        )

        best_knn = None
        best_knn_name = None
        best_knn_f1 = -1.0
        best_knn_train_time = 0.0
        for k in parameters["knn_neighbors"]:
            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=k),
            )
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            val_pred = model.predict(X_val)
            val_f1 = f1_score(y_val, val_pred, zero_division=0)
            print(f"[rain] k-NN k={k}: val F1 {val_f1:.3f}")
            if val_f1 > best_knn_f1:
                best_knn = model
                best_knn_name = f"k-NN(k={k})"
                best_knn_f1 = val_f1
                best_knn_train_time = train_time

        assert best_knn is not None
        assert best_knn_name is not None
        t0 = time.perf_counter()
        pred = best_knn.predict(X_test)
        predict_time = time.perf_counter() - t0
        fitted_models[best_knn_name] = best_knn
        rows.append(
            evaluation.score(
                best_knn_name,
                y_test,
                pred,
                best_knn_train_time,
                predict_time,
                evaluation.predict_scores(best_knn, X_test),
            )
        )

        best_perceptron = None
        best_perceptron_name = None
        best_perceptron_f1 = -1.0
        best_perceptron_train_time = 0.0
        for epoch in parameters["perceptron_max_iter"]:
            model = make_pipeline(
                StandardScaler(),
                Perceptron(
                    max_iter=epoch,
                    tol=parameters["perceptron_tolerance"],
                    random_state=config.RANDOM_STATE,
                ),
            )
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            val_pred = model.predict(X_val)
            val_f1 = f1_score(y_val, val_pred, zero_division=0)
            print(f"[rain] Perceptron max_iter={epoch}: val F1 {val_f1:.3f}")
            if val_f1 > best_perceptron_f1:
                best_perceptron = model
                best_perceptron_name = f"perceptron(max_iter={epoch})"
                best_perceptron_f1 = val_f1
                best_perceptron_train_time = train_time

        assert best_perceptron is not None
        assert best_perceptron_name is not None
        t0 = time.perf_counter()
        pred = best_perceptron.predict(X_test)
        predict_time = time.perf_counter() - t0
        fitted_models[best_perceptron_name] = best_perceptron
        rows.append(
            evaluation.score(
                best_perceptron_name,
                y_test,
                pred,
                best_perceptron_train_time,
                predict_time,
                evaluation.predict_scores(best_perceptron, X_test),
            )
        )

        best_svm = None
        best_svm_name = None
        best_svm_f1 = -1.0
        best_svm_train_time = 0.0
        for kernel in parameters["svm_kernels"]:
            for c_value in parameters["svm_c_values"]:
                model = make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=c_value,
                        kernel=kernel,
                        random_state=config.RANDOM_STATE,
                    ),
                )
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                train_time = time.perf_counter() - t0
                val_pred = model.predict(X_val)
                val_f1 = f1_score(y_val, val_pred, zero_division=0)
                print(
                    f"[rain] SVM {kernel}, C={c_value}: "
                    f"val F1 {val_f1:.3f}"
                )
                if val_f1 > best_svm_f1:
                    best_svm = model
                    best_svm_name = f"SVM({kernel},C={c_value})"
                    best_svm_f1 = val_f1
                    best_svm_train_time = train_time

        assert best_svm is not None
        assert best_svm_name is not None
        t0 = time.perf_counter()
        pred = best_svm.predict(X_test)
        predict_time = time.perf_counter() - t0
        fitted_models[best_svm_name] = best_svm
        rows.append(
            evaluation.score(
                best_svm_name,
                y_test,
                pred,
                best_svm_train_time,
                predict_time,
                evaluation.predict_scores(best_svm, X_test),
            )
        )

        best_tree = None
        best_tree_name = None
        best_tree_f1 = -1.0
        best_tree_train_time = 0.0
        for depth in parameters["tree_max_depths"]:
            model = DecisionTreeClassifier(
                max_depth=depth,
                random_state=config.RANDOM_STATE,
                class_weight="balanced",
            )
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t0
            val_pred = model.predict(X_val)
            val_f1 = f1_score(y_val, val_pred, zero_division=0)
            print(
                f"[rain] Decision Tree max_depth={depth}: "
                f"val F1 {val_f1:.3f}"
            )
            if val_f1 > best_tree_f1:
                best_tree = model
                best_tree_name = f"decision_tree(depth={depth})"
                best_tree_f1 = val_f1
                best_tree_train_time = train_time

        assert best_tree is not None
        assert best_tree_name is not None
        t0 = time.perf_counter()
        pred = best_tree.predict(X_test)
        predict_time = time.perf_counter() - t0
        fitted_models[best_tree_name] = best_tree
        rows.append(
            evaluation.score(
                best_tree_name,
                y_test,
                pred,
                best_tree_train_time,
                predict_time,
                evaluation.predict_scores(best_tree, X_test),
            )
        )

        best_forest = None
        best_forest_name = None
        best_forest_f1 = -1.0
        best_forest_train_time = 0.0
        for n_estimators in parameters["forest_estimators"]:
            for depth in parameters["forest_max_depths"]:
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=depth,
                    random_state=config.RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                )
                t0 = time.perf_counter()
                model.fit(X_train, y_train)
                train_time = time.perf_counter() - t0
                val_pred = model.predict(X_val)
                val_f1 = f1_score(y_val, val_pred, zero_division=0)
                print(
                    f"[rain] Random Forest n={n_estimators}, "
                    f"depth={depth}: val F1 {val_f1:.3f}"
                )
                if val_f1 > best_forest_f1:
                    best_forest = model
                    best_forest_name = (
                        f"random_forest(n={n_estimators},depth={depth})"
                    )
                    best_forest_f1 = val_f1
                    best_forest_train_time = train_time

        assert best_forest is not None
        assert best_forest_name is not None
        t0 = time.perf_counter()
        pred = best_forest.predict(X_test)
        predict_time = time.perf_counter() - t0
        fitted_models[best_forest_name] = best_forest
        rows.append(
            evaluation.score(
                best_forest_name,
                y_test,
                pred,
                best_forest_train_time,
                predict_time,
                evaluation.predict_scores(best_forest, X_test),
            )
        )

        model_path = Path(__file__).parent / f"rain_{variant_name}_models.joblib"
        joblib.dump(
            {
                "variant": variant_name,
                "features": features,
                "models": fitted_models,
            },
            model_path,
        )
        print(f"[rain] Saved models: {model_path}")

        result_dir = rain_config.RESULTS.parent / f"results-{variant_name}"
        evaluation.evaluate(
            rows,
            fitted_models,
            best_forest,
            X_test,
            y_test,
            features,
            result_dir,
            variant_started_at,
        )
