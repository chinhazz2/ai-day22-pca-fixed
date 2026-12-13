
import unittest

from sklearn.datasets import load_digits

from ml_project.models import build_models


class TestModels(unittest.TestCase):

    def test_three_models_available(self):
        self.assertEqual(
            set(build_models()),
            {"baseline", "pca20", "selectkbest20"}
        )

    def test_models_fit_and_predict(self):
        X, y = load_digits(return_X_y=True)

        for name, model in build_models().items():
            with self.subTest(model=name):
                model.fit(X[:200], y[:200])

                predictions = model.predict(
                    X[200:205]
                )

                self.assertEqual(
                    predictions.shape,
                    (5,)
                )

                self.assertTrue(
                    set(predictions).issubset(set(y))
                )


if __name__ == "__main__":
    unittest.main()
