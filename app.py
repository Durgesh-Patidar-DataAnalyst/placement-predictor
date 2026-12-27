import joblib
import numpy as np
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

with st.form("placement_form"):
  cgpa = st.number_input("CGPA (0 - 10)", 0.0, 10.0, 7.0, 0.1)
  internships = st.number_input("Internships", 0, 10, 1, 1)
  projects = st.number_input("Projects", 0, 20, 2, 1)
  coding_score = st.slider("Coding / DSA Score (0 - 100)", 0, 100, 65)
  communication = st.slider("Communication Score (0 - 100)", 0, 100, 65)
  backlogs = st.number_input("Active Backlogs", 0, 10, 0, 1)

  submitted = st.form_submit_button("Predict Placement")

if submitted:
  features = np.array(
      [[cgpa, internships, projects, coding_score, communication, backlogs]]
  )

  # Agar model feature count match na kare toh safe fallback message
  try:
    pred = model.predict(features)[0]
    prob = (
        model.predict_proba(features)[0][1]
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
      if coding_score < 60:
        tips.append("DSA aur SQL/Python problem solving badhao.")
      if communication < 60:
        tips.append("Mock interviews aur communication practice karo.")
      if backlogs > 0:
        tips.append("Backlogs clear karne par priority do.")
      for t in tips or [
          "Resume aur core subjects ka revision aur strong karo."
      ]:
        st.write(f"- {t}")
  except Exception:
    st.info(
        "Tumhare model ke columns is form ke 6 inputs se alag hain. Colab se"
        " `list(X_train.columns)` bhej do, main exact match kar dunga."
    )

st.markdown("---")
st.caption("Contact: Durgesh Patidar | linkedin.com/in/durgesh-patidar-analyst")