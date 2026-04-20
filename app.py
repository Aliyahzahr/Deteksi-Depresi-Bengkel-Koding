
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model & assets
model    = joblib.load("model_xgb.pkl")
scaler   = joblib.load("scaler.pkl")
features = joblib.load("selected_features.pkl")

# Config halaman
st.set_page_config(
    page_title="Prediksi Depresi Mahasiswa",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Prediksi Depresi Mahasiswa")
st.markdown("Aplikasi ini memprediksi kemungkinan depresi berdasarkan kondisi akademik dan gaya hidup mahasiswa.")
st.divider()

# Form Input
st.subheader("📋 Isi Data Diri")

col1, col2 = st.columns(2)

with col1:
    age             = st.slider("Usia", 18, 60, 21)
    gender          = st.selectbox("Jenis Kelamin", ["Male", "Female"])
    cgpa            = st.slider("CGPA (0-10)", 0.0, 10.0, 7.5, 0.1)
    academic_press  = st.slider("Tekanan Akademik (0-5)", 0, 5, 3)
    study_sat       = st.slider("Kepuasan Belajar (0-5)", 0, 5, 3)
    work_hours      = st.slider("Jam Belajar/Kerja per Hari", 0, 12, 7)
    financial_stress= st.slider("Stres Finansial (1-5)", 1, 5, 3)

with col2:
    sleep           = st.selectbox("Durasi Tidur", 
                                   ["Less than 5 hours", "5-6 hours", 
                                    "7-8 hours", "More than 8 hours", "Others"])
    dietary         = st.selectbox("Kebiasaan Makan", 
                                   ["Healthy", "Moderate", "Unhealthy", "Others"])
    suicidal        = st.selectbox("Pernah Punya Pikiran Bunuh Diri?", ["No", "Yes"])
    family_history  = st.selectbox("Riwayat Penyakit Mental di Keluarga?", ["No", "Yes"])

st.divider()

# Preprocessing input
def preprocess_input():
    # Encoding
    gender_enc   = 1 if gender == "Male" else 0
    suicidal_enc = 1 if suicidal == "Yes" else 0
    family_enc   = 1 if family_history == "Yes" else 0
    dietary_unhealthy = 1 if dietary == "Unhealthy" else 0

    sleep_map = {
        "Less than 5 hours": 0,
        "5-6 hours": 1,
        "7-8 hours": 2,
        "More than 8 hours": 3,
        "Others": 4
    }
    sleep_enc = sleep_map[sleep]

    # Scaling kolom numerik
    scale_cols_vals = np.array([[age, cgpa, work_hours, financial_stress]])
    scaled = scaler.transform(scale_cols_vals)[0]
    age_s, cgpa_s, hours_s, fin_s = scaled

    # Feature Engineering
    stress_index   = academic_press + fin_s
    press_sat_gap  = academic_press - study_sat
    study_eff      = cgpa_s / (hours_s + 1)
    high_risk      = 1 if (academic_press >= 1.0 and fin_s >= 0.6) else 0

    # Buat dataframe sesuai urutan features
    input_dict = {
        "Have you ever had suicidal thoughts ?": suicidal_enc,
        "Stress_Index"                         : stress_index,
        "Pressure_Satisfaction_Gap"            : press_sat_gap,
        "Academic Pressure"                    : academic_press,
        "Age"                                  : age_s,
        "Study_Efficiency"                     : study_eff,
        "CGPA"                                 : cgpa_s,
        "Work/Study Hours"                     : hours_s,
        "Financial Stress"                     : fin_s,
        "High_Risk"                            : high_risk,
        "Sleep Duration"                       : sleep_enc,
        "Study Satisfaction"                   : study_sat,
        "Dietary Habits_Unhealthy"             : dietary_unhealthy,
        "Gender"                               : gender_enc,
        "Family History of Mental Illness"     : family_enc,
    }

    return pd.DataFrame([input_dict])[features]

# Prediksi
if st.button("🔍 Prediksi Sekarang", use_container_width=True):
    input_df = preprocess_input()
    pred     = model.predict(input_df)[0]
    prob     = model.predict_proba(input_df)[0][1]

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    if pred == 1:
        st.error(f"⚠️ **Terindikasi Depresi** dengan probabilitas **{prob*100:.1f}%**")
        st.markdown("""
        **Rekomendasi:**
        - 🏥 Konsultasikan dengan konselor atau psikolog kampus
        - 😴 Perbaiki pola tidur minimal 7-8 jam per hari
        - 🧘 Kelola stres akademik dengan teknik relaksasi
        - 👥 Ceritakan perasaanmu ke orang yang dipercaya
        """)
    else:
        st.success(f"✅ **Tidak Terindikasi Depresi** dengan probabilitas **{(1-prob)*100:.1f}%**")
        st.markdown("""
        **Tetap jaga kesehatan mental:**
        - 😴 Pertahankan pola tidur yang baik
        - 🏃 Rutin berolahraga
        - 👥 Jaga hubungan sosial yang positif
        """)

    # Gauge probabilitas
    st.markdown(f"**Probabilitas Depresi: {prob*100:.1f}%**")
    st.progress(float(prob))

    st.divider()
    st.subheader("📌 Penjelasan Fitur Input")
    st.dataframe(input_df.T.rename(columns={0: "Nilai Input"}), use_container_width=True)

st.divider()
st.caption("⚠️ Aplikasi ini hanya sebagai alat bantu screening, bukan diagnosis medis.")
