# GitHub Repository Domain Predictor

This project trains a machine learning model on your dataset and serves predictions in a web app.

## What it does

- Trains a classifier to predict `Domain` from repository metadata.
- Uses text features (`Description`, `Topics`, `Primary Language`) plus numeric features.
- Saves model artifact to `artifacts/domain_model.joblib`.
- Provides a Streamlit app for interactive predictions.

## Project files

- `train.py` - training and evaluation script
- `app.py` - Streamlit web app
- `requirements.txt` - Python dependencies
- `github_top_repositories_V2.csv` - dataset (default training input)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train model

```bash
python train.py --data github_top_repositories_V2.csv --model-out artifacts/domain_model.joblib
```

## Run web app

```bash
streamlit run app.py
```

## Notes

- If you want, I can next add:
  - model comparison (XGBoost/RandomForest),
  - automated hyperparameter tuning,
  - deployment-ready API (FastAPI) + frontend.
