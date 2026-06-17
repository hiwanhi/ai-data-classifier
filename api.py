"""FastAPI service: exposes classification as an HTTP API for easy integration
into existing systems.

Run:
    uvicorn api:app --reload
Endpoints:
    GET  /health             health check
    POST /classify {text}    classify a single text, returns a structured result
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="AI Data Classifier API",
    description="Automatically classify emails/tickets/leads and extract structured fields.",
    version="0.1.0",
)

_classifier = None


def get_classifier():
    global _classifier
    if _classifier is None:
        from src.classifier import Classifier

        _classifier = Classifier()
    return _classifier


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="text to classify")


class ClassifyResponse(BaseModel):
    category: str
    priority: str
    sentiment: str
    needs_human: bool
    summary: str
    suggested_action: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    try:
        result = get_classifier().classify(req.text)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err)) from err
    return ClassifyResponse(**result.as_dict())
