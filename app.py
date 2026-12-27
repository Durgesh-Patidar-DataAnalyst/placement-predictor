import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Placement Predictor", page_icon="🎓", layout="centered"
)

st.title("🎓 Student Placement Predictor")
st.write(
    "Apni details bharo aur dekho placement ke chances + kamzor areas ka suggestion."
)


@st.cache_resource
def load_model():
  return joblib.load("logistic_regression_model.pkl")


try:
  model = load_model()
except Exception as e:
  st.error(f"Model load nahi ho paya: {e}")
  st.stop()

# Form inputs matching exact dataset columns
with st.form("placement_form"):
  cgpa = st.number_input("CGPA (0 - 10)", 0.0, 10.0, 7.5, 0.1)
  internships = st.number_input("Internships", 0, 10, 1, 1)
  projects = st.number_input("Projects", 0, 20, 2, 1)

  workshops = st.number_input("Workshops/Certifications", 0, 10, 2, 1)
  aptitude = st.slider("Aptitude Test Score (0 - 100)", 0, 100, 70)
  soft_skills = st.slider("Soft Skills Rating (0 - 100)", 0, 100, 75)

  # Checkbox mapping to match Yes/No or 1/0
  extracurricular = (
      1
      if st.selectbox("Extracurricular Activities", ["Yes", "No"]) == "Yes"
      else 0
  )
  placement_training = (
      1
      if st.selectbox("Placement Training", ["Yes", "No"]) == "Yes"
      else 0
  )

  ssc_marks = st.number_input("SSC Marks (%)", 0.0, 100.0, 85.0, 0.5)
  hsc_marks = st.number_input("HSC Marks (%)", 0.0, 100.0, 80.0, 0.5)

  submitted = st.form_submit_button("Predict Placement")

if submitted:
  # DataFrame with exact column order from X_train
  input_data = pd.DataFrame(
      [[
          cgpa,
          internships,
          projects,
          workshops,
          aptitude,
          soft_skills,
          extracurricular,
          placement_training,
          ssc_marks,
          hsc_marks,
      ]],
      columns=[
          "CGPA",
          "Internships",
          "Projects",
          "Workshops/Certifications",
          "AptitudeTestScore",
          "SoftSkillsRating",
          "ExtracurricularActivities",
          "PlacementTraining",
          "SSC_Marks",
          "HSC_Marks",
      ],
  )

  try:
    pred = model.predict(input_data)[0]
    prob = (
        model.predict_proba(input_data)[0][1]
        if hasattr(model, "predict_proba")
        else None
    )

    if pred == 1:
      st.success(
          "🎉 Placed hone ke strong chances hain! Best of luck for interviews."
      )
      if prob is not None:
        st.caption(f"Estimated probability: {prob * 100:.1f}%")
    else:
      st.warning("⚠️ Abhi placement risk dikh raha hai. In points par kaam karo:")
      tips = []
      if cgpa < 7.0:
        tips.append("CGPA improve karo (target 7.0+).")
      if internships == 0:
        tips.append("Kam se kam 1 internship ya real-world work add karo.")
      if projects < 2:
        tips.append("2-3 strong end-to-end projects banao.")
      if aptitude < 60:
        tips.append("Aptitude aur reasoning practice badhao.")
      if soft_skills < 60:
        tips.append("Communication aur soft skills improve karo.")
      if placement_training == 0:
        tips.append("Placement training sessions attend karo.")

      for t in tips or [
          "Resume aur core subjects ka revision strong karo."
      ]:
        st.write(f"- {t}")
  except Exception as e:
    st.error(f"Prediction me error aaya: {e}")

st.markdown("---")
st.caption("Contact: Durgesh Patidar | linkedin.com/in/durgesh-patidar-analyst")
