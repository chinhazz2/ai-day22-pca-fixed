
import unittest

from fastapi.testclient import TestClient
from sklearn.datasets import load_digits

from api import app


class TestAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Khởi động app và chạy lifespan
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(
            None, None, None
        )

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(
            response.status_code,
            200
        )

        self.assertTrue(
            response.json()["model_loaded"]
        )

    def test_predict_valid_input(self):
        X, _ = load_digits(return_X_y=True)

        pixels = X[0].tolist()

        response = self.client.post(
            "/predict",
            json={"pixels": pixels}
        )

        self.assertEqual(
            response.status_code,
            200
        )

        prediction = response.json()["prediction"]

        self.assertTrue(
            0 <= prediction <= 9
        )

    def test_invalid_length(self):
        response = self.client.post(
            "/predict",
            json={"pixels": [0] * 63}
        )

        self.assertEqual(
            response.status_code,
            422
        )

    def test_invalid_pixel_value(self):
        pixels = [0] * 63 + [20]

        response = self.client.post(
            "/predict",
            json={"pixels": pixels}
        )

        self.assertEqual(
            response.status_code,
            422
        )


if __name__ == "__main__":
    unittest.main()
