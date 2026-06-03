# Ames Housing — House Price Prediction

Small ML project demonstrating training, saving, and serving a house-price regression model using the Ames Housing dataset.

## Contents
- `AmesHousing.csv` — dataset (CSV)
- `house_price_regression.py` — training script (builds model and preprocessor)
- `compare_simple_vs_full.py` — quick model comparison script
- `inference.py` — inference helper for saved models
- `app.py` — small web app to serve predictions (uses `templates/` and `static/`)
- `saved_models/` — trained models and artifacts
  - `house_price_model.keras` — primary saved model
  - `house_price_gd_model.keras` — alternate/scratch model
  - `preprocessor.joblib` — saved preprocessing pipeline
  - `metrics.json` — evaluation metrics
- `templates/`, `static/` — web UI files

## Quickstart

1. Create and activate a virtual environment

   - Windows (PowerShell):

     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```

2. Run the web app

   - If `app.py` uses Flask or a direct runner, start it with:

     ```powershell
     python app.py
     ```

   - Then open http://127.0.0.1:5000/ in your browser (adjust host/port if different).

## Training

- To train a model (or re-run experiments), use `house_price_regression.py`.
- Typical workflow:
  1. Prepare data (`AmesHousing.csv`).
  2. Run the training script to fit a preprocessor + model and save artifacts into `saved_models/`.

Example:

```powershell
python house_price_regression.py
```

## Inference

- Use `inference.py` to load `saved_models/preprocessor.joblib` and a model file for programmatic predictions.
- The web app (`app.py`) demonstrates using these files to serve predictions from a simple UI.

## Reproduce comparisons

- `compare_simple_vs_full.py` contains a small experiment to compare simpler baselines vs the full model pipeline.

## Notes
- Requirements are in `requirements.txt` — install them into your virtual env.
- Model artifacts are stored under `saved_models/` — back these up if you retrain.

If you'd like, I can:
- run the app locally to verify startup;
- add usage examples for `inference.py` showing input JSON and output;
- or add badges and a short contributing guide.
