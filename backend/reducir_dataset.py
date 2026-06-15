# -*- coding: utf-8 -*-
"""Entrenamiento del modelo LSTM para análisis de emociones."""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

MAX_WORDS = 10000
MAX_LEN = 100
EMBEDDING_DIM = 128
LSTM_UNITS = 128
BATCH_SIZE = 64
EPOCHS = 20
VALIDATION_SPLIT = 0.2
RANDOM_STATE = 42

# Etiquetas EXACTAS del dataset (suprise sin 'r' es el typo original)
EMOTIONS = ["anger", "fear", "joy", "love", "sad", "suprise"]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el dataset en: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "sentence" in df.columns:
        df = df.rename(columns={"sentence": "text", "emotion": "label"})

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Columnas encontradas: {list(df.columns)}")

    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"] != ""]
    df = df[df["label"].isin(EMOTIONS)]

    if df.empty:
        raise ValueError("Dataset vacío después de filtrar. Revisa las etiquetas.")

    print(f"Dataset cargado: {len(df)} registros")
    print(f"Distribución:\n{df['label'].value_counts()}\n")
    return df.reset_index(drop=True)


def build_model(num_classes: int) -> Sequential:
    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
        LSTM(LSTM_UNITS, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


def plot_history(history, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(history.history["accuracy"], label="Entrenamiento")
    axes[0].plot(history.history["val_accuracy"], label="Validación")
    axes[0].set_title("Accuracy"); axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Precisión"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[1].plot(history.history["loss"], label="Entrenamiento")
    axes[1].plot(history.history["val_loss"], label="Validación")
    axes[1].set_title("Loss"); axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Pérdida"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="data/combined_emotion_small.csv")
    parser.add_argument("--output-dir", type=str, default=".")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    csv_path = (base_dir / args.csv).resolve()
    output_dir = (base_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cargando dataset desde: {csv_path}")
    data = load_dataset(csv_path)

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        data["text"].tolist(), data["label"].tolist(),
        test_size=VALIDATION_SPLIT, random_state=RANDOM_STATE, stratify=data["label"],
    )

    print("Tokenizando texto...")
    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    x_train = pad_sequences(tokenizer.texts_to_sequences(train_texts), maxlen=MAX_LEN, padding="post", truncating="post")
    x_val   = pad_sequences(tokenizer.texts_to_sequences(val_texts),   maxlen=MAX_LEN, padding="post", truncating="post")

    label_encoder = LabelEncoder()
    label_encoder.fit(EMOTIONS)
    y_train = to_categorical(label_encoder.transform(train_labels), num_classes=len(EMOTIONS))
    y_val   = to_categorical(label_encoder.transform(val_labels),   num_classes=len(EMOTIONS))

    print("Construyendo modelo...")
    model = build_model(num_classes=len(EMOTIONS))
    model.summary()

    checkpoint_path = output_dir / "best_model.h5"
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=str(checkpoint_path), monitor="val_accuracy",
                        save_best_only=True, verbose=1),
    ]

    print("Entrenando...")
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=callbacks, verbose=1,
    )

    print("Guardando artefactos...")
    model.save(output_dir / "model.h5")

    with open(output_dir / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)
    with open(output_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)

    plot_history(history, output_dir / "training_history.png")

    metrics = {
        "train_accuracy": float(max(history.history.get("accuracy", [0]))),
        "val_accuracy":   float(max(history.history.get("val_accuracy", [0]))),
        "emociones": EMOTIONS,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n✓ Listo. Accuracy de validación: {metrics['val_accuracy']:.4f}")
    print(f"  Emociones: {EMOTIONS}")


if __name__ == "__main__":
    main()