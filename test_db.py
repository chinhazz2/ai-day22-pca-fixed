
import unittest
import tempfile

from pathlib import Path
from unittest.mock import patch

import db


class TestDatabase(unittest.TestCase):

    def setUp(self):
        # Mỗi test dùng một database tạm riêng
        self.temp_dir = tempfile.TemporaryDirectory()

        temp_path = (
            Path(self.temp_dir.name)
            / "predictions.db"
        )

        self.db_patch = patch.object(
            db,
            "DB_PATH",
            temp_path
        )

        self.db_patch.start()
        db.init_db()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def test_insert_and_select(self):
        record_id = db.save_prediction(8)

        record = db.get_prediction(record_id)

        self.assertEqual(
            record["predicted_digit"],
            8
        )

        self.assertIsNone(
            record["reviewed_label"]
        )

    def test_update(self):
        record_id = db.save_prediction(9)

        updated = db.review_prediction(
            record_id,
            4
        )

        self.assertTrue(updated)

        record = db.get_prediction(record_id)

        self.assertEqual(
            record["predicted_digit"],
            9
        )

        self.assertEqual(
            record["reviewed_label"],
            4
        )

    def test_delete(self):
        record_id = db.save_prediction(3)

        deleted = db.delete_prediction(record_id)

        self.assertTrue(deleted)

        record = db.get_prediction(record_id)

        self.assertIsNone(record)


if __name__ == "__main__":
    unittest.main()
