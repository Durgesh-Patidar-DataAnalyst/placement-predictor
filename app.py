import os
import pickle
import joblib
import pandas as pd
import streamlit as st

MODEL_FILE = "logistic_regression_model.pkl"
SCALER_FILE = "scaler.pkl"

st.set_page_config(
    page_title="Student Placement Predictor",
    page_icon="🎓",
    layout="centered",
)

st.title("Student Placement Predictor")
st.write(
    "Enter your academic and profile details below to estimate your placement "
    "chances and get practical suggestions for improvement."
)


def load_pickle_file(file_path):
    """Load a serialized file using joblib, with pickle as a fallback."""
    try:
        return joblib.load(file_path)
    except Exception:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)


@st.cache_resource
def load_artifacts():
    """Load the trained model and its scaler (if available)."""
    loaded_obj = load_pickle_file(MODEL_FILE)
    model = loaded_obj
    scaler = None
    is_pipeline = False

    if isinstance(loaded_obj, dict):
        model = (
            loaded_obj.get("model")
            or loaded_obj.get("classifier")
            or loaded_obj.get("estimator")
        )
        scaler = loaded_obj.get("scaler")
        if model is None:
            raise ValueError("Model key was not found inside the saved file.")
    elif hasattr(loaded_obj, "named_steps"):
        is_pipeline = True
    elif os.path.exists(SCALER_FILE):
        scaler = load_pickle_file(SCALER_FILE)

    return model, scaler, is_pipeline


def match_value_to_column(column_name, feature_values):
    """Match a training column name to the corresponding form input value."""
    normalized = str(column_name).strip().lower()

    if normalized in feature_values:
        return True, feature_values[normalized]
    if "cgpa" in normalized:
        return True, feature_values["cgpa"]
    if "intern" in normalized:
        return True, feature_values["internships"]
    if "project" in normalized:
        return True, feature_values["projects"]
    if "workshop" in normalized or "certif" in normalized:
        return True, feature_values["workshops"]
    if "aptitude" in normalized:
        return True, feature_values["aptitude"]
    if "soft" in normalized:
        return True, feature_values["soft_skills"]
    if "extra" in normalized:
        return True, feature_values["extracurricular"]
    if "train" in normalized:
        return True, feature_values["placement_training"]
    if "ssc" in normalized or "10th" in normalized:
        return True, feature_values["ssc_marks"]
    if "hsc" in normalized or "12th" in normalized:
        return True, feature_values["hsc_marks"]

    return False, None


def build_input_dataframe(feature_values, expected_columns):
    """Build an input DataFrame aligned with the column names used during training."""
    if expected_columns is None:
        return pd.DataFrame([feature_values]), []

    ordered_row = {}
    unmatched_columns = []

    for col in expected_columns:
        matched, value = match_value_to_column(col, feature_values)
        if matched:
            ordered_row[col] = value
        else:
            unmatched_columns.append(str(col))

    return pd.DataFrame([ordered_row]), unmatched_columns


def generate_suggestions(feature_values):
    """Return personalized improvement tips based on the entered profile."""
    suggestions = []

    if feature_values["cgpa"] < 7.0:
        suggestions.append(
            "Aim to improve your CGPA above 7.0 to meet the eligibility criteria of more companies."
        )
    if feature_values["internships"] < 1:
        suggestions.append(
            "Complete at least one relevant internship to gain practical industry experience."
        )
    if feature_values["projects"] < 2:
        suggestions.append(
            "Build 2 to 3 strong, well-documented projects and host them on GitHub."
        )
    if feature_values["workshops"] < 1:
        suggestions.append(
            "Attend technical workshops or earn recognized certifications related to your target role."
        )
    if feature_values["aptitude"] < 70:
        suggestions.append(
            "Practice quantitative aptitude, logical reasoning, and verbal ability regularly."
        )
    if feature_values["soft_skills"] < 3.5:
        suggestions.append(
            "Work on communication skills, group discussions, and mock interviews."
        )
    if feature_values["extracurricular"] == 0:
        suggestions.append(
            "Participate in hackathons, technical clubs, or college events to strengthen your profile."
        )
    if feature_values["placement_training"] == 0:
        suggestions.append(
            "Join a structured placement training program covering DSA, SQL, and interview preparation."
        )
    if feature_values["ssc_marks"] < 60 or feature_values["hsc_marks"] < 60:
        suggestions.append(
            "Since 10th and 12th scores cannot be changed, compensate with strong technical skills, projects, and interview readiness."
        )

    return suggestions


try:
    model, scaler, is_pipeline = load_artifacts()
except Exception as error:
    st.error(f"Could not load the model file '{MODEL_FILE}': {error}")
    st.stop()

with st.form("placement_form"):
    st.subheader("Academic and Skill Details")
    col1, col2 = st.columns(2)

    with col1:
        cgpa = st.number_input(
            "CGPA (0.0 - 10.0)", min_value=0.0, max_value=10.0, value=7.5, step=0.1
        )
        internships = st.number_input(
            "Number of Internships", min_value=0, max_value=10, value=1, step=1
        )
        projects = st.number_input(
            "Number of Projects", min_value=0, max_value=20, value=2, step=1
        )
        workshops = st.number_input(
            "Workshops / Certifications", min_value=0, max_value=20, value=1, step=1
        )
        aptitude = st.number_input(
            "Aptitude Test Score (0 - 100)", min_value=0, max_value=100, value=75, step=1
        )

    with col2:
        soft_skills = st.number_input(
            "Soft Skills Rating (0.0 - 5.0)", min_value=0.0, max_value=5.0, value=3.8, step=0.1
        )
        extracurricular = st.selectbox(
            "Extracurricular Activities", options=["Yes", "No"]
        )
        placement_training = st.selectbox(
            "Placement Training Completed", options=["Yes", "No"]
        )
        ssc_marks = st.number_input(
            "SSC / 10th Percentage (0 - 100)", min_value=0, max_value=100, value=75, step=1
        )
        hsc_marks = st.number_input(
            "HSC / 12th Percentage (0 - 100)", min_value=0, max_value=100, value=74, step=1
        )

    submitted = st.form_submit_button(
        "Predict Placement Chances", use_container_width=True
    )

if submitted:
    feature_values = {
        "cgpa": float(cgpa),
        "internships": int(internships),
        "projects": int(projects),
        "workshops": int(workshops),
        "aptitude": int(aptitude),
        "soft_skills": float(soft_skills),
        "extracurricular": 1 if extracurricular == "Yes" else 0,
        "placement_training": 1 if placement_training == "Yes" else 0,
        "ssc_marks": int(ssc_marks),
        "hsc_marks": int(hsc_marks),
    }

    expected_columns = None
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        expected_columns = list(scaler.feature_names_in_)
    elif hasattr(model, "feature_names_in_"):
        expected_columns = list(model.feature_names_in_)

    input_df, unmatched_columns = build_input_dataframe(
        feature_values, expected_columns
    )

    if unmatched_columns:
        st.error(
            "The model expects columns that could not be matched automatically: "
            f"{', '.join(unmatched_columns)}. Expected order: {expected_columns}"
        )
        st.stop()

    expected_feature_count = getattr(
        scaler if scaler is not None else model, "n_features_in_", None
    )
    if (
        expected_columns is None
        and expected_feature_count is not None
        and input_df.shape[1] != expected_feature_count
    ):
        st.error(
            f"Feature count mismatch: the model expects {expected_feature_count} "
            f"features, but the form provided {input_df.shape[1]}."
        )
        st.stop()

    if not is_pipeline and scaler is None:
        st.warning(
            "No scaler or Pipeline was found with the model file. If your model "
            "was trained on scaled data, save a Pipeline (scaler + model) or "
            "place 'scaler.pkl' in the same repository for accurate results."
        )

    try:
        if scaler is not None:
            model_input = scaler.transform(input_df)
        elif expected_columns is not None:
            model_input = input_df
        else:
            model_input = input_df.to_numpy()

        raw_prediction = model.predict(model_input)[0]
        is_placed = raw_prediction == 1 or str(raw_prediction).strip().lower() in (
            "placed",
            "yes",
            "true",
        )

        placed_probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(model_input)[0]
            classes = list(getattr(model, "classes_", []))
            if 1 in classes:
                positive_index = classes.index(1)
            elif "Placed" in classes:
                positive_index = classes.index("Placed")
            else:
                positive_index = 1 if len(probabilities) > 1 else 0
            placed_probability = float(probabilities[positive_index]) * 100.0

        st.divider()
        st.subheader("Prediction Result")

        if placed_probability is not None:
            st.metric(
                label="Estimated Placement Probability",
                value=f"{placed_probability:.1f}%",
            )
            progress_value = int(round(max(0.0, min(100.0, placed_probability))))
            st.progress(progress_value)

        if is_placed:
            st.success(
                "Strong chances of getting placed! Best of luck for your interviews."
            )
        else:
            st.warning(
                "Placement chances currently appear low to moderate. Focus on the "
                "suggested areas below to improve your profile."
            )

        st.subheader("Suggestions for Improvement")
        suggestions = generate_suggestions(feature_values)
        if suggestions:
            for item in suggestions:
                st.write(f"- {item}")
        else:
            st.write(
                "Your profile looks well balanced. Focus on revising core subjects, "
                "practicing coding/SQL problems, and taking mock interviews."
            )

        with st.expander("View Submitted Profile Data"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")
