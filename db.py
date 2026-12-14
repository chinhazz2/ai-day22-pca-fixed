
import sqlite3

from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parent

DB_PATH = ROOT / "data" / "predictions.db"


# ==================================
# 1. KẾT NỐI DATABASE
# ==================================

@contextmanager
def db_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)

    # Cho phép truy cập bằng tên cột
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# ==================================
# 2. TẠO BẢNG
# ==================================

def init_db():
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                predicted_digit INTEGER NOT NULL
                    CHECK (predicted_digit BETWEEN 0 AND 9),

                reviewed_label INTEGER
                    CHECK (reviewed_label BETWEEN 0 AND 9),

                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)


# ==================================
# 3. CREATE - LƯU DỰ ĐOÁN
# ==================================

def save_prediction(predicted_digit: int) -> int:
    with db_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (predicted_digit)
            VALUES (?)
            """,
            (predicted_digit,)
        )

        return cursor.lastrowid


# ==================================
# 4. READ - XEM LỊCH SỬ
# ==================================

def get_history(limit: int = 10):
    with db_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                predicted_digit,
                reviewed_label,
                created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

        return [dict(row) for row in rows]


def get_prediction(record_id: int):
    with db_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE id = ?
            """,
            (record_id,)
        ).fetchone()

        return dict(row) if row else None


# ==================================
# 5. UPDATE - LƯU NHÃN XÁC NHẬN
# ==================================

def review_prediction(
    record_id: int,
    reviewed_label: int
) -> bool:

    with db_connection() as conn:
        cursor = conn.execute(
            """
            UPDATE predictions
            SET reviewed_label = ?
            WHERE id = ?
            """,
            (reviewed_label, record_id)
        )

        return cursor.rowcount > 0


# ==================================
# 6. DELETE - XÓA BẢN GHI
# ==================================

def delete_prediction(record_id: int) -> bool:
    with db_connection() as conn:
        cursor = conn.execute(
            """
            DELETE FROM predictions
            WHERE id = ?
            """,
            (record_id,)
        )

        return cursor.rowcount > 0


if __name__ == "__main__":
    init_db()
    print("Database initialized:", DB_PATH)
