import json
import tensorflow as tf
import numpy as np
import logging

from io import BytesIO
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile

# Configuration
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

IMG_SIZE = (128, 128)
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

# Load model and class mapping
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(
        f"Class mapping not found: {CLASS_NAMES_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

if len(class_names) != 15:
    raise ValueError(
        f"Expected 15 classes, but found {len(class_names)}."
    )

logger = logging.getLogger(__name__)

# FastAPI application
app = FastAPI(
    title="Plant Disease Detection API",
    description=(
        "An image-classification API that predicts "
        "plant diseases from leaf images."
    ),
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Plant Disease Detection API is running."
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "number_of_classes": len(class_names)
    }

# Image prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Check file type
    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, PNG, or WEBP image."
        )

    # Read uploaded image
    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty."
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    try:
        image = Image.open(BytesIO(contents))
        image = image.convert("RGB")
        image = image.resize(IMG_SIZE)

    except Exception:
        logger.exception("An error occurred during plant disease prediction.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again later."
        )

    # Prepare image for the CNN
    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Make prediction
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index])

    # Return the three highest probabilities
    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = [
        {
            "class_name": class_names[int(index)],
            "confidence": float(predictions[index])
        }
        for index in top_indices
    ]

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top_predictions": top_predictions
    }