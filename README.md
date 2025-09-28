# Personalized Healthcare Recommendation System

This repository contains a minimal, working implementation of a **Personalized Healthcare Recommendation System** suitable for demonstration and submission. It includes:
- Synthetic data generator and a training script for a disease prediction model.
- A FastAPI backend exposing endpoints for disease prediction and medicine recommendation.
- A simple Streamlit app for interacting with the system.
- Dockerfile and requirements for easy deployment.

## Project structure
- `data/` - synthetic dataset (CSV).
- `models/` - trained model and supporting artifacts.
- `app/` - FastAPI backend (`main.py`) and auth utilities (simple JWT stub).
- `streamlit_app.py` - frontend demo using Streamlit.
- `train.py` - script to generate data and train models.
- `requirements.txt`, `Dockerfile`, `README.md`

## How to run (local)
1. Create virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Train the models (creates `models/disease_model.joblib`):
   ```bash
   python train.py
   ```
3. Run FastAPI:
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```
4. Run Streamlit UI:
   ```bash
   streamlit run streamlit_app.py
   ```

## Notes
- Models are trained on synthetic data for demonstration. Replace `data/synthetic_medical.csv` with real, anonymized clinical data for production use.
- The JWT auth here is a simplified stub for demonstration only — **do not** use it as-is in production.
- References:
  - scikit-learn: https://scikit-learn.org/
  - FastAPI: https://fastapi.tiangolo.com/
  - Streamlit: https://streamlit.io/

