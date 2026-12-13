
from pathlib import Path

import joblib
from sklearn.datasets import load_digits


ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "artifacts" / "digits_pipeline.joblib"
)


def predict_one(features):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Chạy 'python train.py' trước."
        )

    # Chỉ nạp model từ nguồn đáng tin cậy
    model = joblib.load(MODEL_PATH)

    prediction = model.predict([features])

    return int(prediction[0])


def main():
    X, y = load_digits(return_X_y=True)

    sample_index = 0

    prediction = predict_one(X[sample_index])

    print("Prediction:", prediction)
    print("Reference label:", int(y[sample_index]))


if __name__ == "__main__":
    main()
