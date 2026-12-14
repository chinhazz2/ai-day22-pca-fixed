
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response
)

from pydantic import BaseModel, ConfigDict, Field

from db import (
    init_db,
    save_prediction,
    get_history,
    get_prediction,
    review_prediction,
    delete_prediction
)


ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "artifacts" / "digits_pipeline.joblib"
)


# ==================================
# 1. STARTUP / SHUTDOWN
# ==================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            "Chạy 'python train.py' trước để tạo model."
        )

    # Chỉ nạp model từ nguồn đáng tin cậy
    app.state.model = joblib.load(MODEL_PATH)

    if app.state.model.n_features_in_ != 64:
        raise RuntimeError(
            "Model phải nhận 64 đặc trưng."
        )

    init_db()

    print("Model and database ready!")

    yield

    del app.state.model


app = FastAPI(
    title="Digits ML API",
    version="0.2.0",
    lifespan=lifespan
)


# ==================================
# 2. PYDANTIC SCHEMAS
# ==================================

Pixel = Annotated[
    float,
    Field(ge=0, le=16)
]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pixels: list[Pixel] = Field(
        min_length=64,
        max_length=64
    )


class PredictResponse(BaseModel):
    record_id: int
    prediction: int


class HistoryItem(BaseModel):
    id: int
    predicted_digit: int
    reviewed_label: int | None
    created_at: str


class ReviewRequest(BaseModel):
    reviewed_label: int = Field(ge=0, le=9)


# ==================================
# 3. HEALTH
# ==================================

@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": hasattr(
            request.app.state,
            "model"
        )
    }


# ==================================
# 4. PREDICT + INSERT
# ==================================

@app.post(
    "/predict",
    response_model=PredictResponse
)
def predict(data: PredictRequest, request: Request):

    model = request.app.state.model

    features = np.asarray(
        [data.pixels],
        dtype=np.float64
    )

    prediction = int(model.predict(features)[0])

    # Lưu kết quả vào SQLite
    record_id = save_prediction(prediction)

    return {
        "record_id": record_id,
        "prediction": prediction
    }


# ==================================
# 5. GET HISTORY
# ==================================

@app.get(
    "/history",
    response_model=list[HistoryItem]
)
def history(
    limit: int = Query(default=10, ge=1, le=100)
):
    return get_history(limit)


# ==================================
# 6. GET ONE RECORD
# ==================================

@app.get(
    "/history/{record_id}",
    response_model=HistoryItem
)
def history_detail(record_id: int):

    record = get_prediction(record_id)

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found"
        )

    return record


# ==================================
# 7. REVIEW A PREDICTION
# ==================================

@app.patch(
    "/history/{record_id}/review",
    response_model=HistoryItem
)
def review(record_id: int, data: ReviewRequest):

    updated = review_prediction(
        record_id,
        data.reviewed_label
    )

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found"
        )

    return get_prediction(record_id)


# ==================================
# 8. DELETE ONE RECORD
# ==================================

@app.delete(
    "/history/{record_id}",
    status_code=204
)
def remove_prediction(record_id: int):

    deleted = delete_prediction(record_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found"
        )

    return Response(status_code=204)
