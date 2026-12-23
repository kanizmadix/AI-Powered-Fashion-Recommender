"""Offline rating experiments on a fixed catalogue. Never read historical checkpoints."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.extmath import randomized_svd
from torch import nn

from ml_service.model_versioning import ModelVersion

DATA = Path(__file__).resolve().parent / "data"
SEED = 42


def prepare_data(data_dir=DATA):
    data_dir = Path(data_dir)
    ratings = pd.read_csv(data_dir / "ratings.csv")
    items = pd.read_csv(data_dir / "items.csv").set_index("item_id", verify_integrity=True)
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], errors="raise")
    if (ratings[["user_id", "item_id", "timestamp"]].isna().any().any()
            or not ratings.rating.between(1, 5).all()
            or not ratings.item_id.isin(items.index).all()):
        raise ValueError("Expected valid IDs, timestamps and ratings from 1 to 5")
    # Keep only the last observation per pair, before creating disjoint time windows.
    ratings = ratings.sort_values("timestamp", kind="stable").drop_duplicates(
        ["user_id", "item_id"], keep="last"
    )
    return ratings, items


def split_windows(ratings):
    times = ratings.timestamp.unique()
    if len(times) < 5:
        raise ValueError("Need at least five distinct timestamps")
    first, last = times[len(times) * 3 // 5], times[len(times) * 4 // 5]
    return (ratings[ratings.timestamp < first],
            ratings[(ratings.timestamp >= first) & (ratings.timestamp < last)],
            ratings[ratings.timestamp >= last])


class CollaborativeFilteringModel:
    def __init__(self, n_factors=32):
        self.n_factors = n_factors

    def fit(self, ratings):
        matrix = ratings.pivot_table(index="user_id", columns="item_id", values="rating")
        self.users, self.items = matrix.index, matrix.columns
        self.mean = float(ratings.rating.mean())
        residuals = (matrix - self.mean).fillna(0).to_numpy()
        u, s, vt = randomized_svd(
            residuals, n_components=min(*matrix.shape, self.n_factors), random_state=SEED
        )
        self.user_factors, self.item_factors = u * s, vt.T
        return self

    def predict(self, user_ids, item_ids):
        users, items = self.users.get_indexer(user_ids), self.items.get_indexer(item_ids)
        if users.shape != items.shape:
            raise ValueError("Each user must have a corresponding item")
        known = (users >= 0) & (items >= 0)
        result = np.full(len(users), self.mean)
        result[known] += np.sum(
            self.user_factors[users[known]] * self.item_factors[items[known]], axis=1
        )
        return result.clip(1, 5)


class ContentBasedModel:
    def fit(self, items):
        self.items = items.index
        text = items[["description", "category", "brand"]].fillna("").agg(" ".join, axis=1)
        self.tfidf = TfidfVectorizer(max_features=5000)
        self.similarity_matrix = cosine_similarity(self.tfidf.fit_transform(text))
        return self

    def predict(self, item_ids):
        positions = self.items.get_indexer(item_ids)
        if (positions < 0).any():
            raise ValueError("Unknown catalogue item")
        return self.similarity_matrix[positions]


def features(rows, cf, cb):
    # No rating, row index or raw identifier enters the neural network.
    estimates = cf.predict(rows.user_id, rows.item_id)
    similarity = cb.predict(rows.item_id)
    return torch.tensor(np.column_stack([
        estimates - cf.mean, similarity.mean(axis=1), similarity.std(axis=1),
        rows.user_id.isin(cf.users), rows.item_id.isin(cf.items),
    ]), dtype=torch.float32)


class HybridModel(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1))

    def forward(self, inputs):
        return (self.mean + self.model(inputs).squeeze(-1)).clamp(1, 5)


def score(actual, predicted):
    errors = np.asarray(actual) - np.asarray(predicted)
    if errors.shape != (len(actual),) or not np.isfinite(errors).all():
        raise ValueError("Invalid rating estimates")
    return {"rmse": float(np.sqrt(np.mean(errors**2))), "mae": float(np.mean(abs(errors)))}


def train_models(output_dir=None, data_dir=DATA):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    ratings, items = prepare_data(data_dir)
    base, blend, test = split_windows(ratings)
    cf = CollaborativeFilteringModel().fit(base)
    cb = ContentBasedModel().fit(items)
    hybrid = HybridModel(cf.mean)
    x = features(blend, cf, cb)
    y = torch.tensor(blend.rating.to_numpy(), dtype=torch.float32)
    optimizer = torch.optim.Adam(hybrid.parameters())
    for _ in range(10):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(hybrid(x[batch]), y[batch])
            loss.backward()
            optimizer.step()

    hybrid.eval()
    with torch.no_grad():
        predictions = hybrid(features(test, cf, cb)).numpy()
    metrics = {
        "rows": {"base": len(base), "blend": len(blend), "test": len(test)},
        "prior_mean": score(test.rating, np.full(len(test), ratings.iloc[:len(base)+len(blend)].rating.mean())),
        "cf": score(test.rating, cf.predict(test.user_id, test.item_id)),
        "hybrid": score(test.rating, predictions),
    }

    # Require a fresh destination. No prior model or version manifest is opened.
    if output_dir is None:
        output = Path(mkdtemp(prefix="fashion-training-"))
    else:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
    versions = ModelVersion(str(output))
    for name, model in [("cf", cf), ("cb", cb), ("hybrid", hybrid)]:
        path = output / (name + (".pth" if name == "hybrid" else ".joblib"))
        if name == "hybrid":
            torch.save(model.state_dict(), path)
        else:
            joblib.dump(model, path)
        version = versions.save_version(name, str(path), metrics.get(name, {}), {"seed": SEED})
        versions.set_current_version(name, version)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report + "\n")
    print(output, report)
    return cf, cb, hybrid


if __name__ == "__main__":
    # Import the named module so saved class references are portable.
    from train_models import train_models as run
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="New output directory")
    run(parser.parse_args().output)
