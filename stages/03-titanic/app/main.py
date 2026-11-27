from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_VERSION = "v3.0"
VARIANT = "titanic"
MODEL_PATH = Path(__file__).parent / "model.joblib"

app = FastAPI(title="Titanic Inference API", version=MODEL_VERSION)

model = None

@app.on_event("startup")
def load_model():
    global model
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)

class Passenger(BaseModel):
    pclass: int
    sex: str
    age: float
    sibsp: int = 0
    parch: int = 0
    fare: float = 32.0

@app.get("/health")
def health() -> dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model_version": MODEL_VERSION}

@app.post("/infer")
def infer(passenger: Passenger) -> dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    df = pd.DataFrame([passenger.model_dump()])
    prediction = bool(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "survival_probability": round(probability, 4),
        "survived": prediction,
    }