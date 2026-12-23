import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from train_models import CollaborativeFilteringModel, prepare_data, split_windows, train_models


def test_sparse_ids_and_cold_start():
    ratings = pd.DataFrame({"user_id": [8, 100], "item_id": [91, 3], "rating": [1., 5.]})
    cf = CollaborativeFilteringModel().fit(ratings)
    predictions = cf.predict([100, 8, 0, 8], [3, 91, 91, 999])
    np.testing.assert_allclose(predictions, [5., 1., 3., 3.])


def test_holdout_is_disjoint():
    ratings, _ = prepare_data()
    assert not ratings.duplicated(["user_id", "item_id"]).any()
    base, blend, test = split_windows(ratings)
    assert base.timestamp.max() < blend.timestamp.min()
    assert blend.timestamp.max() < test.timestamp.min()


def test_end_to_end(tmp_path):
    output = tmp_path / "run"
    _, _, model = train_models(output)
    assert not model.training
    assert model(torch.zeros(2, 5)).shape == (2,)
    metrics = json.loads((output / "metrics.json").read_text())
    assert 0 <= metrics["hybrid"]["rmse"] <= 4
    assert metrics["rows"]["test"] > 0
    assert (output / "versions.json").is_file()
