"""
CropWise / BeejRakshak - Disease Detection Inference Router
------------------------------------------------------------
FastAPI router exposing photo-based crop disease prediction.
Mount this into AIML/main.py the same way mandi + schemes are mounted.

    from disease_detection.predict import router as disease_router
    app.include_router(disease_router, prefix="/disease")

Endpoints:
    GET  /disease/health          -> quick status check
    POST /disease/predict         -> multipart image upload -> prediction
"""

import io
import json
import os

import numpy as np
import tensorflow as tf
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

router = APIRouter()

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "disease_model.keras")
CLASS_INDEX_PATH = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = 224

_model = None
_class_names = None


def _load_model():
    """Lazy-load model + class map once, on first request."""
    global _model, _class_names
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"Model not found at {MODEL_PATH}. Run train.py first and "
                f"copy models/disease_model.keras + models/class_indices.json here."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_INDEX_PATH) as f:
            class_indices = json.load(f)
        # keys are stored as strings ("0", "1", ...) -> sort numerically
        _class_names = [class_indices[str(i)] for i in range(len(class_indices))]
    return _model, _class_names


class PredictionItem(BaseModel):
    label: str
    confidence: float
    crop: str
    condition: str


class PredictionResponse(BaseModel):
    top_prediction: PredictionItem
    all_predictions: list[PredictionItem]
    advice: str


def _parse_label(raw_label: str):
    """
    PlantVillage-style labels look like 'Tomato___Late_blight' or
    'Potato___healthy'. Split into (crop, condition) for a friendlier response.
    """
    if "___" in raw_label:
        crop, condition = raw_label.split("___", 1)
    else:
        crop, condition = raw_label, "unknown"
    return crop.replace("_", " "), condition.replace("_", " ")


def _basic_advice(condition: str) -> str:
    condition_lower = condition.lower()
    if "healthy" in condition_lower:
        return "No disease detected. Continue routine monitoring and good field hygiene."
    return (
        f"Signs consistent with {condition} detected. Isolate affected plants if possible, "
        f"remove heavily infected leaves, and consult your local Krishi Vigyan Kendra or "
        f"agricultural officer for a targeted treatment/fungicide recommendation."
    )


@router.get("/health")
def health():
    model_ready = os.path.exists(MODEL_PATH)
    return {"status": "ok", "model_loaded": model_ready}


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    allowed_extensions = (".jpg", ".jpeg", ".png", ".webp")
    filename = (file.filename or "").lower()
    content_type_ok = file.content_type in (
        "image/jpeg", "image/png", "image/jpg", "image/webp"
    )
    extension_ok = filename.endswith(allowed_extensions)

    if not (content_type_ok or extension_ok):
        raise HTTPException(status_code=400, detail="Please upload a JPEG, PNG, or WEBP image.")

    try:
        model, class_names = _load_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(image, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process the uploaded image.")

    preds = model.predict(arr, verbose=0)[0]
    top_indices = preds.argsort()[::-1][:3]  # top-3

    results = []
    for idx in top_indices:
        raw_label = class_names[idx]
        crop, condition = _parse_label(raw_label)
        results.append(
            PredictionItem(
                label=raw_label,
                confidence=round(float(preds[idx]) * 100, 2),
                crop=crop,
                condition=condition,
            )
        )

    top = results[0]
    return PredictionResponse(
        top_prediction=top,
        all_predictions=results,
        advice=_basic_advice(top.condition),
    )
