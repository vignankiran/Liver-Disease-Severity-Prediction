import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib


# Load model
model = joblib.load("model.joblib")
# print(type(model))

df = pd.read_csv("ILPD.csv")
st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Liver Disease Severity Prediction System")
st.subheader("📊 Most Important Parameters")

corr = df.corr(numeric_only=True)

importance = (
    corr["is_patient"]
    .abs()
    .sort_values(ascending=False)
    .drop("is_patient")
)

fig, ax = plt.subplots(figsize=(8, 4))
importance.plot(kind="bar", ax=ax)

ax.set_ylabel("Correlation Strength")
ax.set_title("Most Important Parameters")
st.subheader("📋 Dataset Overview")
st.write(f"Records: {len(df)}")
st.write(f"Features: {len(df.columns)-1}")
st.subheader("🔍 Dataset Preview")
st.dataframe(df.head())
st.pyplot(fig)
st.markdown("Predict Liver Disease Severity using Machine Learning")
st.info(
    "⚠️ Enter laboratory values in the same units as shown in the tooltips."
)
# ---------------- Sidebar ----------------

st.sidebar.header("Project Information")

st.sidebar.info("""
Dataset: ILPD

Target Classes:
- 0 → Mild
- 1 → Moderate
- 2 → Severe
""")

# ---------------- Input Section ----------------

st.header("Patient Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=40,
    help='Normal Range: 1 - 100 years'
)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    tot_bilirubin = st.number_input(
    "Total Bilirubin",
    min_value=0.0,
    value=1.0,
    help='Normal: 0.1 - 1.2 mg/dL'
)

    direct_bilirubin = st.number_input(
        "Direct Bilirubin",
        min_value=0.0,
        value=0.3,
        help='Normal: 0.0 - 0.3 mg/dL'
    )

    alkphos = st.number_input(
        "Alkaline Phosphotase",
        min_value=0,
        value=200,
        help='Normal:44 - 147 IU/L'
    )

with col2:

    sgpt = st.number_input(
        "SGPT (ALT)",
        min_value=0,
        value=30,
        help='Normal:7 - 56 U/L'
    )

    sgot = st.number_input(
        "SGOT (AST)",
        min_value=0,
        value=35,
        help='Normal: 10 - 40 U/L'
    )

    tot_proteins = st.number_input(
        "Total Proteins",
        min_value=0.0,
        value=6.5,
        help='Normal: 6.0 - 8.3 g/dL'
    )

    albumin = st.number_input(
        "Albumin",
        min_value=0.0,
        value=3.5,
        help='Normal:3.5 - 5.0 g/dL'
    )

    ag_ratio = st.number_input(
        "A/G Ratio",
        min_value=0.0,
        value=1.0,
        help='Normal: 1.0 - 2.2'
    )
    is_patient = st.selectbox(
    "Patient Status",
    ["Patient", "Healthy"]
)

is_patient_encoded = 1 if is_patient == "Patient" else 0
# Gender Encoding

gender_encoded = 1 if gender == "Male" else 0

# Feature Engineering

DB_TB_Ratio = direct_bilirubin / (tot_bilirubin + 1e-8)

AST_ALT_Ratio = sgot / (sgpt + 1e-8)

ALP_ALT_Ratio = alkphos / (sgpt + 1e-8)

Albumin_TP_Ratio = albumin / (tot_proteins + 1e-8)

Age_Enzyme_Index = age * (
    sgot + sgpt + alkphos
)

# ---------------- Prediction ----------------

if st.button("Predict Severity"):

    input_df = pd.DataFrame({
        "age":[age],
        "Gender":[gender_encoded],
        "tot_bilirubin":[tot_bilirubin],
        "direct_bilirubin":[direct_bilirubin],
        "alkphos":[alkphos],
        "sgpt":[sgpt],
        "sgot":[sgot],
        "tot_proteins":[tot_proteins],
        "albumin":[albumin],
        "ag_ratio":[ag_ratio],

        "DB_TB_Ratio":[DB_TB_Ratio],
        "AST_ALT_Ratio":[AST_ALT_Ratio],
        "ALP_ALT_Ratio":[ALP_ALT_Ratio],
        "Albumin_TP_Ratio":[Albumin_TP_Ratio],
        "Age_Enzyme_Index":[Age_Enzyme_Index],
        "is_patient":[is_patient_encoded]
    })
    expected_columns = [
    'age',
    'tot_bilirubin',
    'direct_bilirubin',
    'tot_proteins',
    'albumin',
    'ag_ratio',
    'sgpt',
    'sgot',
    'alkphos',
    'is_patient',
    'DB_TB_Ratio',
    'AST_ALT_Ratio',
    'ALP_ALT_Ratio',
    'Albumin_TP_Ratio',
    'Age_Enzyme_Index'
    ]

    input_df = input_df[expected_columns]
    st.write("Current Columns:", list(input_df.columns))
    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
            st.success("🟢 Mild Liver Disease")

    elif prediction == 1:
            st.warning("🟡 Moderate Liver Disease")

    else:
            st.error("🔴 Severe Liver Disease")

    # Probability (if supported)

try:

        probs = model.predict_proba(input_df)[0]

        st.subheader("Prediction Confidence")

        st.write(
            f"Mild: {probs[0]*100:.2f}%"
        )

        st.write(
            f"Moderate: {probs[1]*100:.2f}%"
        )

        st.write(
            f"Severe: {probs[2]*100:.2f}%"
        )

except:
        pass

# ---------------- Footer ----------------

st.markdown("---")
st.caption("Developed by Vignan Kiran Gali")