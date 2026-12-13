
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import numpy as np

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


# ==========================================
# 1. MODEL PATH
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    ROOT / "artifacts" / "digits_pipeline.joblib"
)


# ==========================================
# 2. LOAD MODEL AT STARTUP
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.is_file():
        raise RuntimeError(
            "Chưa có model. Chạy 'python train.py' trước."
        )

    # Chỉ nạp file joblib đáng tin cậy
    app.state.model = joblib.load(MODEL_PATH)

    if app.state.model.n_features_in_ != 64:
        raise RuntimeError(
            "Model phải nhận 64 đặc trưng pixel."
        )

    print("Model loaded successfully!")

    yield

    # Dọn tham chiếu khi ứng dụng dừng
    del app.state.model


# ==========================================
# 3. CREATE FASTAPI APP
# ==========================================

app = FastAPI(
    title="Handwritten Digits API",
    description="Predict digits 0-9 using scikit-learn",
    version="0.1.0",
    lifespan=lifespan
)


# ==========================================
# 4. REQUEST / RESPONSE SCHEMAS
# ==========================================

Pixel = Annotated[
    float,
    Field(ge=0, le=16)
]


class PredictRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    pixels: list[Pixel] = Field(
        min_length=64,
        max_length=64,
        description="64 pixel values in the range 0-16"
    )


class PredictResponse(BaseModel):
    prediction: int


# ==========================================
# 5. HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health(request: Request):

    return {
        "status": "ok",
        "model_loaded": hasattr(
            request.app.state,
            "model"
        )
    }


# ==========================================
# 6. PREDICTION ENDPOINT
# ==========================================

@app.post(
    "/predict",
    response_model=PredictResponse
)
def predict(
    data: PredictRequest,
    request: Request
):

    model = request.app.state.model

    # (64,) -> (1, 64)
    features = np.asarray(
        [data.pixels],
        dtype=np.float64
    )

    # Model inference
    output = model.predict(features)

    prediction = int(output[0])

    return PredictResponse(
        prediction=prediction
    )
