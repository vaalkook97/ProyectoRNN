# -*- coding: utf-8 -*-
"""Entrenamiento del modelo LSTM para análisis de emociones."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM, Bidirectional, GlobalMaxPooling1D
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
import tensorflow as tf

# Semilla para reproducibilidad
tf.random.set_seed(42)
np.random.seed(42)

MAX_WORDS  = 20000
MAX_LEN    = 80
EMBED_DIM  = 64
BATCH_SIZE = 128
EPOCHS     = 30
VAL_SPLIT  = 0.2

# Etiquetas EXACTAS del dataset
EMOTIONS = ["anger", "fear", "joy", "love", "sad", "suprise"]


def clean_text(text: str) -> str:
    import re
    text = text.lower().strip()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "sentence" in df.columns:
        df = df.rename(columns={"sentence": "text", "emotion": "label"})

    df = df[["text", "label"]].dropna()
    df["text"]  = df["text"].astype(str).apply(clean_text)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.len() > 2]
    df = df[df["label"].isin(EMOTIONS)]

    print(f"✓ Dataset: {len(df)} registros")
    print(df["label"].value_counts().to_string())
    return df.reset_index(drop=True)


def build_model(vocab_size: int, num_classes: int) -> Sequential:
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",        default="data/combined_emotion_small.csv")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    base_dir   = Path(__file__).resolve().parent
    csv_path   = (base_dir / args.csv).resolve()
    output_dir = (base_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCargando: {csv_path}")
    data = load_dataset(csv_path)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        data["text"].tolist(), data["label"].tolist(),
        test_size=VAL_SPLIT, random_state=42, stratify=data["label"],
    )

    print(f"\nEntrenamiento: {len(train_texts)} | Validación: {len(val_texts)}")

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    print(f"Vocabulario: {vocab_size} palabras")

    x_train = pad_sequences(tokenizer.texts_to_sequences(train_texts), maxlen=MAX_LEN, padding="post", truncating="post")
    x_val   = pad_sequences(tokenizer.texts_to_sequences(val_texts),   maxlen=MAX_LEN, padding="post", truncating="post")

    le = LabelEncoder()
    le.fit(EMOTIONS)
    y_train = to_categorical(le.transform(train_labels), num_classes=len(EMOTIONS))
    y_val   = to_categorical(le.transform(val_labels),   num_classes=len(EMOTIONS))

    model = build_model(vocab_size, len(EMOTIONS))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True, verbose=1),
        ModelCheckpoint(str(output_dir / "best_model.h5"), monitor="val_accuracy", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]

    print("\nEntrenando...\n")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(output_dir / "model.h5")
    with open(output_dir / "tokenizer.pkl",     "wb") as f: pickle.dump(tokenizer, f)
    with open(output_dir / "label_encoder.pkl", "wb") as f: pickle.dump(le, f)

    # Gráfica
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history.history["accuracy"],     label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Val")
    axes[0].set_title("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history.history["loss"],     label="Train")
    axes[1].plot(history.history["val_loss"], label="Val")
    axes[1].set_title("Loss"); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.savefig(output_dir / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close()

    best_val = float(max(history.history["val_accuracy"]))
    metrics  = {"val_accuracy": best_val, "train_accuracy": float(max(history.history["accuracy"])), "emociones": EMOTIONS}
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n✓ Accuracy de validación: {best_val:.4f} ({best_val*100:.1f}%)")


if __name__ == "__main__":
    main()
