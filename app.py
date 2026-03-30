"""
FastAPI REST API for Sentiment Classification.

Endpoints:
    GET  /           — Health check
    POST /predict    — Classify sentiment (classical or transformer)
    POST /compare    — Compare predictions across all models
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(
    title="NLP Sentiment Classifier API",
    description="Compare classical ML vs transformer-based sentiment analysis.",
    version="1.0.0",
)

# lazy load predictor
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        from src.inference import SentimentPredictor
        predictor = SentimentPredictor()
    return predictor


class PredictRequest(BaseModel):
    text: str = Field(..., description="Text to classify", min_length=1)
    model: str = Field(default="classical", description="Model to use: 'classical' or 'transformer'")


class CompareRequest(BaseModel):
    text: str = Field(..., description="Text to classify with all models", min_length=1)


@app.get("/")
def health_check():
    return {"status": "healthy", "api_version": "1.0.0"}


@app.post("/predict")
def predict(request: PredictRequest):
    pred = get_predictor()
    result = pred.predict(request.text, model=request.model)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return result


@app.post("/compare")
def compare(request: CompareRequest):
    pred = get_predictor()
    results = {}

    classical = pred.predict(request.text, model="classical")
    results["classical"] = classical

    transformer = pred.predict(request.text, model="transformer")
    if "error" not in transformer:
        results["transformer"] = transformer

    return {"text": request.text, "predictions": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
