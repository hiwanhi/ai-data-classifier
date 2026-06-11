"""FastAPI 服务：把分类能力暴露成 HTTP API，方便接入客户已有系统。

启动：
    uvicorn api:app --reload
接口：
    GET  /health             健康检查
    POST /classify {text}    对单条文本分类，返回结构化结果
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="AI Data Classifier API",
    description="把邮件/工单/线索等文本自动分类、抽取结构化字段。",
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
    text: str = Field(..., min_length=1, description="待分类文本")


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
