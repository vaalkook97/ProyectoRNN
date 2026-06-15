# -*- coding: utf-8 -*-
"""Servidor FastAPI para predicción de emociones."""

import pickle
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN = 100
EMOTIONS = ["anger", "fear", "joy", "love", "sadness", "surprise"]
EMOJI_MAP = {
    "joy": "😊",
    "anger": "😠",
    "sadness": "😢",
    "fear": "😨",
    "love": "😍",
    "surprise": "😲",
}

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.h5"
TOKENIZER_PATH = BASE_DIR / "tokenizer.pkl"

app = FastAPI(
    title="Analizador de Emociones",
    description="API FastAPI para predecir emociones con un modelo LSTM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None


class PredictRequest(BaseModel):
    """Esquema de entrada para la predicción."""

    text: str = Field(..., min_length=1, description="Texto a analizar")


class PredictResponse(BaseModel):
    """Esquema de salida de la predicción."""

    emotion: str
    confidence: float
    all_scores: Dict[str, float]
    emoji: str


class HealthResponse(BaseModel):
    """Respuesta del estado del servicio."""

    status: str
    model_loaded: bool
    tokenizer_loaded: bool
    classes: List[str]


def load_artifacts() -> None:
    """Carga el modelo y el tokenizador al iniciar la aplicación."""
    global model, tokenizer

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {MODEL_PATH}. Ejecuta primero train.py."
        )
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el tokenizador en {TOKENIZER_PATH}. Ejecuta primero train.py."
        )

    model = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as tokenizer_file:
        tokenizer = pickle.load(tokenizer_file)


@app.on_event("startup")
def startup_event() -> None:
    """Inicializa los artefactos del modelo cuando arranca el servidor."""
    load_artifacts()


@app.get("/health")
def health():
    """Devuelve el estado actual del modelo."""
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "classes": EMOTIONS,
    }


@app.post(
    "/predict",
    responses={
        400: {"description": "El texto no puede estar vacío."},
        503: {"description": "El modelo no está cargado."},
    },
)
def predict(payload: PredictRequest) -> PredictResponse:
    """Predice la emoción de un texto dado."""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado.")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=MAX_LEN, padding="post", truncating="post")
    predictions = model.predict(padded, verbose=0)[0]

    all_scores = {
        emotion: float(score)
        for emotion, score in zip(EMOTIONS, predictions)
    }
    emotion = max(all_scores, key=all_scores.get)
    confidence = float(all_scores[emotion])

    return {
        "emotion": emotion,
        "confidence": confidence,
        "all_scores": all_scores,
        "emoji": EMOJI_MAP.get(emotion, ""),
    }


@app.get("/")
def root():
    """Mensaje básico de bienvenida."""
    return {"message": "API de análisis de emociones activa"}
