import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
import joblib
import os

os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

# Generate synthetic dataset
np.random.seed(42)
n = 500
ages = np.random.randint(18, 90, n)
blood_pressure = np.random.randint(90, 180, n)
glucose = np.random.randint(60, 200, n)
heart_rate = np.random.randint(50, 120, n)
# Simple synthetic diagnosis labels
diagnoses = np.random.choice(['hypertension','diabetes','healthy','cardiac_issue'], n, p=[0.25,0.25,0.35,0.15])
# simple symptom text (for demo of TF-IDF)
symptom_texts = []
for d in diagnoses:
    if d == 'hypertension':
        symptom_texts.append('high blood pressure headache dizziness')
    elif d == 'diabetes':
        symptom_texts.append('high glucose fatigue frequent urination')
    elif d == 'cardiac_issue':
        symptom_texts.append('chest pain shortness of breath palpitations')
    else:
        symptom_texts.append('well being no notable symptoms')

df = pd.DataFrame({
    'age': ages,
    'blood_pressure': blood_pressure,
    'glucose_level': glucose,
    'heart_rate': heart_rate,
    'symptoms': symptom_texts,
    'diagnosis': diagnoses
})

df.to_csv('data/synthetic_medical.csv', index=False)
print('Saved synthetic dataset to data/synthetic_medical.csv')

# Train disease prediction model (using numeric features)
X = df[['age','blood_pressure','glucose_level','heart_rate']]
y = df['diagnosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(clf, 'models/disease_model.joblib')
print('Saved disease model to models/disease_model.joblib')

# Train TF-IDF on symptom texts and save
vectorizer = TfidfVectorizer()
symptom_vectors = vectorizer.fit_transform(df['symptoms'])
joblib.dump(vectorizer, 'models/tfidf_vectorizer.joblib')
# Save simple mapping from diagnosis to common medicines (demo)
medicine_map = {
    'hypertension': ['amlodipine', 'losartan', 'hydrochlorothiazide'],
    'diabetes': ['metformin', 'insulin', 'glipizide'],
    'cardiac_issue': ['aspirin', 'atenolol', 'atorvastatin'],
    'healthy': ['multivitamin']
}
joblib.dump(medicine_map, 'models/medicine_map.joblib')
print('Saved TF-IDF vectorizer and medicine map to models/')
