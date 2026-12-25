"""Đánh giá mô hình và tạo biểu đồ cho bài toán dự đoán mưa."""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def predict_scores(model, features):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    return None


def score(name, y_true, y_pred, train_time, predict_time, y_score=None):
    result = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "train_s": train_time,
        "predict_s": predict_time,
    }
    result["roc_auc"] = (
        roc_auc_score(y_true, y_score)
        if y_score is not None
        else np.nan
    )
    return result


def evaluate(
    rows,
    fitted_models,
    best_forest,
    X_test,
    y_test,
    features,
    result_dir,
    variant_started_at,
):
    results = pd.DataFrame(rows)
    result_dir.mkdir(exist_ok=True)

    # Chỉ chọn trong các model đã fit (baseline persistence không có model)
    trained = results[results["model"].isin(fitted_models)]
    best_name = str(trained.sort_values("f1", ascending=False).iloc[0]["model"])
    best_model = fitted_models[best_name]
    assert best_model is not None
    best_pred = best_model.predict(X_test)
    best_score = predict_scores(best_model, X_test)

    cm = confusion_matrix(y_test, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Không mưa", "Có mưa"])
    ax.set_yticks([0, 1], ["Không mưa", "Có mưa"])
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(f"Confusion Matrix - {best_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(result_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if best_score is not None:
        false_positive, true_positive, _ = roc_curve(y_test, best_score)
        roc_auc = auc(false_positive, true_positive)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(false_positive, true_positive, label=f"AUC = {roc_auc:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve - {best_name}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(result_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    assert isinstance(best_forest, RandomForestClassifier)
    importance = pd.Series(
        best_forest.feature_importances_,
        index=features,
    ).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(importance.index.tolist(), importance.to_numpy(dtype=float))
    ax.set_xlabel("Độ quan trọng")
    ax.set_title("Random Forest Feature Importance")
    fig.tight_layout()
    fig.savefig(result_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    print("[rain] Random Forest feature importance:")
    print(
        importance
        .sort_values(ascending=False)
        .head(len(features))
        .round(3)
        .to_string()
    )

    results["variant_runtime_s"] = time.perf_counter() - variant_started_at
    results.to_csv(result_dir / "metrics.csv", index=False)
    print(results.round(3).to_string(index=False))
