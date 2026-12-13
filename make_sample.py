
import json
from pathlib import Path

from sklearn.datasets import load_digits


def main():
    X, y = load_digits(return_X_y=True)

    sample_index = 0

    sample = X[sample_index].tolist()
    true_label = int(y[sample_index])

    request_data = {
        "pixels": sample
    }

    output_path = (
        Path(__file__).resolve().parent
        / "sample_request.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            request_data,
            f,
            indent=2
        )

    print("Created:", output_path)
    print("Number of pixels:", len(sample))
    print("Reference label:", true_label)


if __name__ == "__main__":
    main()

