"""Offline recommendation baseline using the bundled synthetic shopping data."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Fashion Recommendation API", version="2.0")
DATA = Path(__file__).resolve().parents[1] / "data"


class RecommendationRequest(BaseModel):
    user_id: int = Field(ge=0)
    n_recommendations: int = Field(default=5, ge=1, le=50)
    filters: dict[str, str] | None = None


def catalogue():
    with (DATA / "items.csv").open(newline="") as f:
        items = {int(r["item_id"]): dict(r, item_id=int(r["item_id"]), price=float(r["price"]))
                 for r in csv.DictReader(f)}
    ratings = defaultdict(list)
    preferences = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(set)
    with (DATA / "ratings.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            item, user, rating = int(r["item_id"]), int(r["user_id"]), float(r["rating"])
            ratings[item].append(rating)
            preferences[user][items[item]["category"]].append(rating)
            seen[user].add(item)
    if not ratings:
        raise ValueError("No ratings in catalogue")
    average = mean(x for values in ratings.values() for x in values)
    scores = {i: (sum(ratings[i]) + 5 * average) / (len(ratings[i]) + 5) for i in items}
    return items, scores, seen, preferences


ITEMS, SCORES, SEEN, PREFERENCES = catalogue()


@app.get("/")
@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/model/health")
def model_health():
    return {"status": "baseline", "loaded": "csv-ratings-v1", "neural_model_loaded": False}


@app.get("/metrics")
def metrics():
    return {"metrics": {"items": len(ITEMS), "users": len(SEEN)}}


@app.post("/recommend")
def recommend(request: RecommendationRequest):
    filters = request.filters or {}
    if filters.keys() - {"color", "brand", "category"}:
        raise HTTPException(422, "Filter by color, brand or category")
    prefs = {k: mean(v) for k, v in PREFERENCES.get(request.user_id, {}).items()}
    ranked = []
    for i, item in ITEMS.items():
        if i in SEEN.get(request.user_id, ()) or any(item[k] != v for k, v in filters.items()):
            continue
        score = (SCORES[i] + prefs.get(item["category"], SCORES[i])) / 2
        ranked.append((score, i))
    top = sorted(ranked, reverse=True)[:request.n_recommendations]
    return {"recommendations": [ITEMS[i] for _, i in top],
            "scores": [s for s, _ in top], "model_version": "csv-ratings-v1"}


@app.get("/recommendations/{user_id}")
def recommendations(user_id: int):
    if user_id < 0:
        raise HTTPException(400, "Negative user ID")
    return recommend(RecommendationRequest(user_id=user_id))


@app.post("/train", status_code=501)
def train():
    return {"detail": "This read-only baseline does not run training jobs."}


@app.get("/experiment/assign/{user_id}")
def assign_variant(user_id: int):
    """Return a repeatable demo cohort without claiming an active experiment."""
    if user_id < 0:
        raise HTTPException(400, "Negative user ID")
    return {"variant": "A" if user_id % 2 == 0 else "B", "active": False}
