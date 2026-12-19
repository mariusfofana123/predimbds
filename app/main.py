import os
from pathlib import Path

import joblib
from fastapi import FastAPI
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
APP_VERSION = os.getenv("APP_VERSION", "dev")
CLASSES = ["setosa", "versicolor", "virginica"]

app = FastAPI(title="PrediMBDS", version=APP_VERSION)
model = joblib.load(MODEL_PATH)

# Métriques Prometheus (chapitre 6)
PREDICTIONS = Counter(
    "predimbds_predictions_total", "Nombre de prédictions", ["classe"]
)
LATENCE = Histogram("predimbds_prediction_seconds", "Durée de calcul d'une prédiction")
app.mount("/metrics", make_asgi_app())


class Fleur(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION}


@app.post("/predict")
def predict(fleur: Fleur):
    x = [[fleur.sepal_length, fleur.sepal_width, fleur.petal_length, fleur.petal_width]]
    with LATENCE.time():
        idx = int(model.predict(x)[0])
    PREDICTIONS.labels(classe=CLASSES[idx]).inc()
    return {"classe": CLASSES[idx], "version": APP_VERSION}
