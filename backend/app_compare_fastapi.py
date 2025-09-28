from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import Dict
import joblib
from transformers import pipeline

# Load models
transformer_pipeline = pipeline("sentiment-analysis")
vectorizer = joblib.load("vectorizer.pkl")
baseline_model = joblib.load("baseline_model.pkl")
pri_map_inv = {0: "low", 1: "medium", 2: "high", 3: "urgent"}

# FastAPI app
app = FastAPI(title="Hybrid Feedback Classifier", version="1.0")

class FeedbackIn(BaseModel):
    text: str

class PredictionOut(BaseModel):
    text: str
    sentiment: Dict[str, float]
    priority: Dict[str, float]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOut)
def predict(payload: FeedbackIn, model: str = Query("transformer", enum=["transformer", "baseline"])):
    text = payload.text
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text must not be empty")

# Sentiment
    if model == "transformer":
        sent_result = transformer_pipeline(text)[0]
    else:
        X_vec = vectorizer.transform([text])
        label = baseline_model.predict(X_vec)[0]
        probs = baseline_model.predict_proba(X_vec)[0]
        sent_result = {"label": label, "score": float(max(probs))}

    # Priority (baseline)
    X_vec = vectorizer.transform([text])
    pri_probs = baseline_model.predict_proba(X_vec)[0]
    pri_idx = int(baseline_model.predict(X_vec)[0])
    pri_label = pri_map_inv.get(pri_idx, str(pri_idx))
    priority_result = {"label": pri_label, "confidence": float(max(pri_probs))}

    return {"text": text, "sentiment": sent_result, "priority": priority_result}
