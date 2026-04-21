import streamlit as st
import pandas as pd
import pickle

class_model = pickle.load(open("models/class_model.pkl", "rb"))
reg_model = pickle.load(open("models/reg_model.pkl", "rb"))

st.set_page_config(page_title="Placement & Salary Prediction", layout="wide")

st.title("Student Placement & Salary Prediction")
st.write("Isi data mahasiswa untuk memprediksi placement dan estimasi gaji.")

st.sidebar.header("Input Data")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

ssc = st.sidebar.slider("SSC Percentage", 0, 100, 60)
hsc = st.sidebar.slider("HSC Percentage", 0, 100, 60)
degree = st.sidebar.slider("Degree Percentage", 0, 100, 60)
cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 6.0)

entrance = st.sidebar.slider("Entrance Exam Score", 0, 100, 60)
technical = st.sidebar.slider("Technical Skill", 0, 100, 60)
soft = st.sidebar.slider("Soft Skill", 0, 100, 60)

internship = st.sidebar.slider("Internship Count", 0, 10, 1)
projects = st.sidebar.slider("Live Projects", 0, 10, 1)
experience = st.sidebar.slider("Work Experience (Months)", 0, 60, 6)
certifications = st.sidebar.slider("Certifications", 0, 10, 1)

attendance = st.sidebar.slider("Attendance %", 0, 100, 80)
backlogs = st.sidebar.slider("Backlogs", 0, 10, 0)

extra = st.sidebar.selectbox("Extracurricular", ["Yes", "No"])

input_data = pd.DataFrame({
    "gender": [gender],
    "ssc_percentage": [ssc],
    "hsc_percentage": [hsc],
    "degree_percentage": [degree],
    "cgpa": [cgpa],
    "entrance_exam_score": [entrance],
    "technical_skill_score": [technical],
    "soft_skill_score": [soft],
    "internship_count": [internship],
    "live_projects": [projects],
    "work_experience_months": [experience],
    "certifications": [certifications],
    "attendance_percentage": [attendance],
    "backlogs": [backlogs],
    "extracurricular_activities": [extra]
})

input_data["total_skill_score"] = input_data["technical_skill_score"] + input_data["soft_skill_score"]

input_data["academic_performance"] = (
    input_data["ssc_percentage"] +
    input_data["hsc_percentage"] +
    input_data["degree_percentage"] +
    input_data["cgpa"] * 25
) / 4

input_data["experience_score"] = (
    input_data["internship_count"] +
    input_data["live_projects"] +
    input_data["work_experience_months"] / 12 +
    input_data["certifications"]
)

if st.button("Predict"):
    class_pred = class_model.predict(input_data)[0]
    reg_pred = reg_model.predict(input_data)[0]

    st.subheader("Hasil")

    if class_pred == 1:
        st.success("Placement: Berhasil")
    else:
        st.error("Placement: Tidak Berhasil")

    st.write(f"Estimasi Gaji: {reg_pred:.2f} LPA")

    st.write("Data Input:")
    st.dataframe(input_data)