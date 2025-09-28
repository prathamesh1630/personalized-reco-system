import streamlit as st
import requests
import joblib, os
st.set_page_config(page_title='Personalized Healthcare Reco', layout='centered')

st.title('Personalized Healthcare Recommendation System (Demo)')

with st.form('input_form'):
    age = st.number_input('Age', min_value=0, max_value=120, value=30)
    bp = st.number_input('Blood Pressure', min_value=50, max_value=250, value=120)
    glucose = st.number_input('Glucose Level', min_value=30, max_value=400, value=90)
    hr = st.number_input('Heart Rate', min_value=30, max_value=200, value=70)
    symptoms = st.text_area('Symptoms (short text)', value='')
    submit = st.form_submit_button('Get Recommendation')

if submit:
    # call local FastAPI (ensure it's running at port 8000)
    try:
        # get token (demo)
        r = requests.post('http://localhost:8000/token', data={'username':'demo','password':'demo'})
        token = r.json().get('access_token')
        headers = {'Authorization': f'Bearer {token}'}
        payload = {'age': int(age), 'blood_pressure': int(bp), 'glucose_level': int(glucose), 'heart_rate': int(hr), 'symptoms': symptoms}
        r2 = requests.post('http://localhost:8000/predict', json=payload, headers=headers, timeout=10)
        if r2.status_code == 200:
            res = r2.json()
            st.success(f"Diagnosis: {res['diagnosis']} (prob {res['diagnosis_prob']:.2f})")
            st.write('Recommended medicines:')
            st.write(res['recommended_medicines'])
        else:
            st.error(f'API error: {r2.status_code} - {r2.text}')
    except Exception as e:
        st.error(f'Error contacting API: {e}\nMake sure the FastAPI backend is running on http://localhost:8000')


