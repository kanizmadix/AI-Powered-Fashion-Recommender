# Fashion recommendations

Run the read-only API with Python 3.11 or 3.12 from this checkout.

```sh
python -m pip install -r requirements-api.txt
python -m uvicorn api.app:app
# In a second terminal
curl http://localhost:8000/recommendations/1
curl -X POST http://localhost:8000/recommend -H 'Content-Type: application/json' -d '{"user_id":1,"n_recommendations":3,"filters":{"category":"Shoes"}}'
```

The API builds a deterministic baseline from synthetic items and ratings at startup. Each item's mean rating is smoothed with five global-average observations. For returning shoppers it averages that score with the shopper's category mean when available. Previously rated items are excluded. Exact color, brand and category filters apply before ranking. Scores are rating estimates.

Check /model/health for the active baseline and /metrics for catalogue counts. The old serialized artifacts are incompatible with the original API. The server never loads pickle, Joblib or Torch checkpoints. POST /train returns 501 because the API has no training worker. Training experiments in train_models.py require requirements-training.txt, and their outputs are separate from the service.

For the separate Streamlit demo and tests, install requirements.txt, then run `streamlit run app.py` or `python -m pytest`. CI tests Python 3.11 and 3.12 and builds the API container. Publishing requires a manual main-branch run with Docker credentials.

## Offline training experiment

Use a separate Python 3.11 environment with the training dependencies. From the repository root run

```sh
python -m pip install -r requirements-training.txt
python -m pytest -q tests/test_training.py
python train_models.py --output /tmp/fashion-run-001
```

Choose a new directory for each run or omit the output option for an automatically allocated temporary directory. The command saves versioned collaborative and content models, neural network weights and metrics.json. The API continues to use its CSV baseline. The tests skip when PyTorch is absent.

The bundled ratings are synthetic. Keep the last timestamped rating per user and item, then split distinct timestamps chronologically into 60% for collaborative factors, 20% for the neural blend and 20% for evaluation. This is a retrospective split with a fixed item catalogue. Content similarity statistics use item descriptions, brands and categories only. Unknown users or items in collaborative filtering fall back to the first window’s average. The final score is on the 1–5 rating scale.

Two local runs produced identical metrics across 1,979 held-out ratings. RMSE was 0.8529 for the earlier ratings mean, 0.8531 for collaborative filtering and 0.8528 for the hybrid. Hybrid mean absolute error was slightly worse than the mean baseline. This experiment provides no meaningful evidence of improved personalized ranking.
