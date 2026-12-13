import json
from pathlib import Path

import joblib

from sklearn.datasets import load_digits
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split
)

from ml_project.models import build_models


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main():
    # 1. Đọc dữ liệu
    X, y = load_digits(return_X_y=True)

    # 2. Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # 3. Tạo CV và các mô hình
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = build_models()
    results = {}

    # 4. Đánh giá trên train bằng CV
    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            error_score="raise"
        )

        results[name] = {
            "cv_f1_mean": float(scores.mean()),
            "cv_f1_std": float(scores.std())
        }

        print(
            f"{name}: CV F1-macro = "
            f"{scores.mean():.4f}"
        )

    # 5. Chọn mô hình tốt nhất theo CV
    best_name = max(
        results,
        key=lambda name: results[name]["cv_f1_mean"]
    )

    best_model = models[best_name]

    # 6. Huấn luyện lại trên toàn bộ train
    best_model.fit(X_train, y_train)

    # 7. Đánh giá một lần trên test
    y_pred = best_model.predict(X_test)

    metrics = {
        "best_model": best_name,
        "candidates": results,
        "test_accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "test_f1_macro": float(
            f1_score(y_test, y_pred, average="macro")
        ),
        "train_samples": len(X_train),
        "test_samples": len(X_test)
    }

    # 8. Lưu mô hình và metrics
    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        ARTIFACTS / "digits_pipeline.joblib"
    )

    with (ARTIFACTS / "metrics.json").open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nBest model:", best_name)
    print("Test Accuracy:", f"{metrics['test_accuracy']:.4f}")
    print(
        "Test F1-macro:",
        f"{metrics['test_f1_macro']:.4f}"
    )

    print(classification_report(y_test, y_pred))
    print("Saved files in:", ARTIFACTS)


if __name__ == "__main__":
    main()
