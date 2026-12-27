import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Placement Predictor',
    page_icon='🚀',
    layout='centered'
)

st.title('Student Placement Predictor')
st.write(
    'Apni details bharo aur dekho placement ke chances + kamzor areas ka suggestion.'
)

@st.cache_resource
def load_model():
    return joblib.load('logistic_regression_model.pkl')

try:
    model = load_model()
except Exception as e:
    st.error(f'Model load nahi ho paya: {e}')
    st.stop()

with st.form('placement_form'):
    cgpa = st.number_input('CGPA (0-10)', min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    internships = st.number_input('Internships', min_value=0, max_value=10, value=1, step=1)
    
    projects = st.number_input('Projects',—
