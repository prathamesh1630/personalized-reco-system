from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
import joblib
import numpy as np
from typing import List, Optional
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import jwt
import time

app = FastAPI(title='Personalized Healthcare Recommendation System')

# Simple models loaded from models/
try:
    disease_model = joblib.load('models/disease_model.joblib')
    tfidf = joblib.load('models/tfidf_vectorizer.joblib')
    medicine_map = joblib.load('models/medicine_map.joblib')
except Exception as e:
    disease_model = None
    tfidf = None
    medicine_map = {}

# Simple JWT stub (DO NOT use in production)
SECRET = 'CHANGE_THIS_SECRET'
oauth2_scheme = OAuth2PasswordBearer(tokenUrl='token')

class PredictRequest(BaseModel):
    age: int
    blood_pressure: int
    glucose_level: int
    heart_rate: int
    symptoms: Optional[str] = ''

class PredictResponse(BaseModel):
    diagnosis: str
    diagnosis_prob: float
    recommended_medicines: List[str]

@app.post('/token')
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    # In production, validate username/password and return proper JWT
    token = jwt.encode({'sub': form_data.username, 'exp': time.time() + 3600}, SECRET, algorithm='HS256')
    return {'access_token': token, 'token_type': 'bearer'}

@app.post('/predict', response_model=PredictResponse)
def predict(req: PredictRequest, token: str = Depends(oauth2_scheme)):
    if disease_model is None:
        raise HTTPException(status_code=500, detail='Model not loaded. Run train.py first.')

    X = np.array([[req.age, req.blood_pressure, req.glucose_level, req.heart_rate]])
    pred = disease_model.predict(X)[0]
    probs = disease_model.predict_proba(X)[0]
    # get probability of predicted class
    classes = disease_model.classes_
    prob = float(probs[list(classes).index(pred)]) if pred in classes else 0.0

    # Recommend medicines: basic lookup + simple TF-IDF similarity to symptoms (demo hybrid)
    recs = medicine_map.get(pred, [])
    # if symptoms provided, we could refine — here we simply return mapping
    return PredictResponse(diagnosis=pred, diagnosis_prob=prob, recommended_medicines=recs)

@app.get('/medicine-options')
def medicine_options():
    return medicine_map
