from pathlib import Path

import pandas as pd

from ml_project.models import build_models as build_shared_models

from sklearn.datasets import load_digits
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


def load_data():
    digits = load_digits()
    return digits.data, digits.target


def build_models(k=20):
    models = build_shared_models(k)
    return {
        "Baseline": models["baseline"],
        "PCA": models[f"pca{k}"],
        "SelectKBest": models[f"selectkbest{k}"],
    }


def compare_models(models, X_train, y_train):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            error_score="raise"
        )

        results.append({
            "model": name,
            "cv_f1_mean": scores.mean(),
            "cv_f1_std": scores.std()
        })

    return (
        pd.DataFrame(results)
        .sort_values("cv_f1_mean", ascending=False)
        .reset_index(drop=True)
    )


def main():
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    models = build_models(k=20)

    # So sánh chỉ trên tập train
    results = compare_models(models, X_train, y_train)

    print("===== CROSS-VALIDATION =====")
    print(results.round(4).to_string(index=False))

    # Chọn mô hình có CV F1-macro tốt nhất
    best_name = results.iloc[0]["model"]
    best_model = models[best_name]

    best_model.fit(X_train, y_train)

    # Đánh giá cuối cùng trên test
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print("\n===== BEST MODEL =====")
    print("Model:", best_name)
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test F1-macro: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Ghi lại kết quả thí nghiệm
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "cv_results.csv",
        index=False
    )

    summary = pd.DataFrame([{
        "best_model": best_name,
        "test_accuracy": accuracy,
        "test_f1_macro": f1
    }])

    summary.to_csv(
        output_dir / "test_summary.csv",
        index=False
    )

    print("\nĐã lưu kết quả vào thư mục output")


if __name__ == "__main__":
    main()
