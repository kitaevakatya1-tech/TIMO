from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

app = FastAPI(
    title="🎀 Movie Recommender API",
    description="Розовый API для рекомендаций фильмов",
    version="1.0"
)

artifact = joblib.load("models/model_v1.joblib")
prep = artifact["preprocessor"]
model = artifact["model"]
version = artifact["metadata"]["version"]

history = pd.read_csv("data/raw/train_initial.csv")
movies = pd.read_csv("data/raw/movies.csv")

class RecommendRequest(BaseModel):
    userId: int = Field(gt=0, description="Идентификатор пользователя")
    k: int = Field(default=10, ge=1, le=50, description="Размер топ-выдачи")

@app.post("/recommend", summary="Получить рекомендации")
def recommend(req: RecommendRequest):
    """Возвращает топ-K фильмов для пользователя"""
    seen = set(history[history.userId == req.userId].movieId.tolist())
    candidates = movies[~movies.movieId.isin(seen)].copy()
    
    if candidates.empty:
        raise HTTPException(404, "Нет фильмов для рекомендации")
    
    pairs = pd.DataFrame({
        "userId": req.userId,
        "movieId": candidates.movieId,
        "rating": 4.0,
        "timestamp": history.timestamp.max(),
    })
    from src.features import clean_and_build
    X = prep.transform(clean_and_build(pairs, history, movies))
    
    pairs["pred"] = np.clip(model.predict(X), 0.5, 5.0)
    top = pairs.nlargest(req.k, "pred")[["movieId", "pred"]]
    
    return {
        "userId": req.userId,
        "model_version": version,
        "recommendations": top.to_dict(orient="records"),
    }

@app.get("/health", summary="Проверка работоспособности")
def health():
    """Проверка статуса API"""
    return {"status": "ok", "model_version": version, "theme": "🎀 pink"}

app.swagger_ui_parameters = {
    "docExpansion": "list",
    "filter": True,
    "showRequestDuration": True,
}