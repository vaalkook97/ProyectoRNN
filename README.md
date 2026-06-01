# 🧠 Analizador de Emociones — RNN (BiLSTM)

> Aplicación web full-stack que detecta emociones en texto usando una Red Neuronal Recurrente Bidireccional (BiLSTM), expuesta mediante una API REST con FastAPI y visualizada con React + Vite.

---

## 🏗️ Arquitectura

```
Usuario
  │
  ▼
┌─────────────────────┐
│   Frontend (React)  │  puerto 5173
│   Vite + Recharts   │
└────────┬────────────┘
         │ HTTP POST /predict
         ▼
┌─────────────────────┐
│  Backend (FastAPI)  │  puerto 8000
│  Python + Uvicorn   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Modelo BiLSTM      │
│  TensorFlow/Keras   │
│  model.h5           │
└─────────────────────┘
```

### Arquitectura del modelo RNN

| Capa             | Parámetros                        |
|------------------|-----------------------------------|
| Embedding        | vocab=20,000 · dim=64 · len=80    |
| Bidirectional LSTM | units=64                        |
| Dropout          | rate=0.4                          |
| Dense            | units=64 · activation=relu        |
| Dropout          | rate=0.3                          |
| Dense (salida)   | units=6 · activation=softmax      |

**Accuracy de validación alcanzada: 89.5%**

---

## 🛠️ Tecnologías y Herramientas

| Área | Tecnología | Versión |
|------|-----------|---------|
| Modelo RNN | TensorFlow / Keras | 2.x |
| Backend API | FastAPI | 0.11x |
| Servidor ASGI | Uvicorn | 0.3x |
| Frontend | React + Vite | 18 / 5 |
| Gráficas | Recharts | 2.x |
| Data science | Pandas, NumPy, Scikit-learn | — |
| Contenedores | Docker + Docker Compose | — |
| Control de versiones | Git + GitHub | — |
| Dataset | Kaggle — Sentiment & Emotion Analysis | 422,746 registros |

---

## 📁 Estructura del Proyecto

```
ProyectoRNN/
├── backend/
│   ├── data/
│   │   ├── combined_emotion.csv          # Dataset original
│   │   └── combined_emotion_small.csv    # Dataset reducido (30k registros)
│   ├── main.py                           # Servidor FastAPI
│   ├── train.py                          # Script de entrenamiento BiLSTM
│   ├── reducir_dataset.py                # Utilidad para balancear dataset
│   ├── model.h5                          # Modelo entrenado
│   ├── tokenizer.pkl                     # Tokenizador serializado
│   ├── label_encoder.pkl                 # Codificador de etiquetas
│   ├── training_history.png              # Curvas de entrenamiento
│   ├── training_metrics.json             # Métricas finales
│   └── requirements.txt                  # Dependencias Python
├── frontend/
│   ├── src/
│   │   ├── App.jsx                       # Componente principal
│   │   └── components/
│   │       └── EmotionResult.jsx         # Componente de resultado
│   ├── package.json
│   └── vite.config.js
├── docker-compose.yml
└── README.md
```

---

## 🚀 Instalación y Ejecución

### Requisitos previos
- Python 3.11+
- Node.js 18+
- Git

### 1. Clonar el repositorio

```bash
git clone https://github.com/vaalkook97/ProyectoRNN.git
cd ProyectoRNN
```

### 2. Configurar el Backend

```bash
cd backend
pip install -r requirements.txt
```

### 3. Descargar el Dataset

Descargar desde Kaggle:
https://www.kaggle.com/datasets/kushagra3204/sentiment-and-emotion-analysis-dataset

Colocar `combined_emotion.csv` en `backend/data/`

### 4. Preparar dataset reducido

```bash
python reducir_dataset.py
```

### 5. Entrenar el modelo

```bash
python train.py --csv data/combined_emotion_small.csv
```

Esto genera: `model.h5`, `tokenizer.pkl`, `label_encoder.pkl`

### 6. Levantar el Backend

```bash
python -m uvicorn main:app --reload --port 8000
```

Verificar en: http://localhost:8000/health

### 7. Levantar el Frontend

```bash
cd ../frontend
npm install
npm run dev
```

Abrir en: http://localhost:5173

---

## 🐳 Ejecución con Docker

```bash
docker-compose up --build
```

---

## 🔌 API Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| GET | `/health` | Estado del servidor y modelo |
| POST | `/predict` | Analiza una oración y devuelve la emoción |

### Ejemplo de uso

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am so happy today"}'
```

```json
{
  "emotion": "joy",
  "confidence": 0.97,
  "all_scores": {
    "anger": 0.001,
    "fear": 0.002,
    "joy": 0.970,
    "love": 0.015,
    "sad": 0.008,
    "suprise": 0.004
  }
}
```

---

## 🎭 Emociones Detectadas

| Emoción | Emoji | Ejemplo |
|---------|-------|---------|
| joy | 😊 | "I am so happy today, everything is perfect" |
| anger | 😠 | "I am furious, this is completely unacceptable" |
| sad | 😢 | "I feel so lonely and empty inside" |
| fear | 😨 | "I am terrified of what might happen" |
| love | 😍 | "I love you with all my heart" |
| suprise | 😲 | "I can't believe it, this is so unexpected" |

---

## 📊 Métricas del Modelo

| Métrica | Valor |
|---------|-------|
| Accuracy de entrenamiento | ~91% |
| Accuracy de validación | **89.5%** |
| Dataset de entrenamiento | 24,000 registros |
| Dataset de validación | 6,000 registros |
| Épocas entrenadas | ~15 (EarlyStopping) |
| Tiempo de entrenamiento | ~15 min (CPU) |

---

## 👩‍💻 Autora

**Valeria** — [@vaalkook97](https://github.com/vaalkook97)

---

## 📄 Licencia

MIT License
