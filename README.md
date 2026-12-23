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
