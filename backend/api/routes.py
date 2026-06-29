from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import json
import os

router = APIRouter()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class RecommendRequest(BaseModel):
    user_id: int
    model_type: str = "auto"
    top_k: int = 10
    preferred_genres: Optional[List[str]] = None


class PredictRequest(BaseModel):
    user_id: int
    movie_id: int


@router.get("/api/models/metrics")
def get_model_metrics():
    results_path = os.path.join(PROJECT_ROOT, "reports", "results.json")
    with open(results_path, "r") as f:
        data = json.load(f)
    display_names = {
        "svd_baseline": "SVD Baseline",
        "mlp_residual": "SVD + MLP Residual",
        "activity_mlp": "Activity-Weighted MLP",
        "cf_userknn": "UserCF",
    }
    result = []
    for key, metrics in data.items():
        result.append({
            "id": key,
            "name": display_names.get(key, key),
            "metrics": metrics,
        })
    return {"models": result}


@router.get("/api/project/summary")
def get_project_summary():
    meta_path = os.path.join(PROJECT_ROOT, "reports", "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)
    return {
        "title": "Movie Rating Prediction System",
        "description": "A hybrid recommendation system combining SVD matrix factorization with MLP residual learning, "
                       "activity-weighted neural networks, and user-based collaborative filtering.",
        "models": [
            {"name": "SVD Baseline", "type": "Matrix Factorization", "description": "Classical SVD with user/item biases"},
            {"name": "SVD + MLP Residual", "type": "Hybrid", "description": "MLP predicts residual after SVD baseline"},
            {"name": "Activity-Weighted MLP", "type": "Neural", "description": "Pure MLP with activity-weighted loss"},
            {"name": "UserCF", "type": "Collaborative Filtering", "description": "User-based KNN on mean-centered ratings"},
        ],
        "training": meta,
    }


@router.post("/api/recommend")
def recommend(req: RecommendRequest):
    from backend.services.model_loader import model_service
    model_service.load_all()
    recs = model_service.get_recommendations(
        user_id=req.user_id,
        model_type=req.model_type,
        top_k=req.top_k,
        preferred_genres=req.preferred_genres,
    )
    return {"user_id": req.user_id, "recommendations": recs}


@router.post("/api/predict-rating")
def predict_rating(req: PredictRequest):
    from backend.services.model_loader import model_service
    model_service.load_all()
    preds = model_service.predict_rating(req.user_id, req.movie_id)
    return {"user_id": req.user_id, "movie_id": req.movie_id, "predictions": preds}


@router.get("/api/movies/search")
def search_movies(q: str = "", genre: str = "", limit: int = 20):
    from backend.services.model_loader import model_service
    model_service.load_all()
    results = model_service.search_movies(query=q, genre=genre, limit=limit)
    return {"movies": results, "count": len(results)}


@router.get("/api/movies")
def get_movies(limit: int = 100):
    from backend.services.model_loader import model_service
    model_service.load_all()
    movies = model_service.get_all_movies(limit=limit)
    return {"movies": movies, "count": len(movies)}


@router.get("/api/users")
def get_users():
    from backend.services.model_loader import model_service
    model_service.load_all()
    users = model_service.get_all_users()
    return {"users": users, "count": len(users)}


@router.get("/api/users/{user_id}/profile")
def get_user_profile(user_id: int):
    from backend.services.model_loader import model_service
    model_service.load_all()
    profile = model_service.get_user_profile(user_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="User not found")
    return profile
