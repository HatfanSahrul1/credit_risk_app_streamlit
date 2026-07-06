import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- 1. MEMUAT MODEL & SCALER ---
try:
    model = joblib.load('model/model_xgb_credit_risk.pkl')
    scaler = joblib.load('model/scaler_credit_risk.pkl')
except FileNotFoundError:
    st.error("File model atau scaler tidak ditemukan! Pastikan sudah ditaruh di folder 'model/'")

EXPECTED_COLS = [
    'loan_amnt', 'term', 'int_rate', 'sub_grade', 'emp_length', 'annual_inc', 
    'verification_status', 'dti', 'delinq_2yrs', 'inq_last_6mths', 'open_acc', 
    'pub_rec', 'revol_bal', 'revol_util', 'total_acc', 'initial_list_status', 
    'collections_12_mths_ex_med', 'acc_now_delinq', 'tot_coll_amt', 'tot_cur_bal', 
    'total_rev_hi_lim', 'mths_since_earliest_cr_line', 
    'home_ownership_MORTGAGE', 'home_ownership_NONE', 'home_ownership_OTHER', 
    'home_ownership_OWN', 'home_ownership_RENT', 
    'purpose_credit_card', 'purpose_debt_consolidation', 'purpose_educational', 
    'purpose_home_improvement', 'purpose_house', 'purpose_major_purchase', 
    'purpose_medical', 'purpose_moving', 'purpose_other', 'purpose_renewable_energy', 
    'purpose_small_business', 'purpose_vacation', 'purpose_wedding'
]

# --- 2. TAMPILAN ANTARMUKA APLIKASI ---
st.title("🏦 Aplikasi Prediksi Risiko Kredit")
st.write("Masukkan profil finansial calon nasabah untuk memprediksi potensi gagal bayar.")

st.markdown("### Informasi Finansial Utama")
col1, col2 = st.columns(2)

with col1:
    loan_amnt = st.number_input("Jumlah Pinjaman ($)", min_value=1000, value=15000)
    annual_inc = st.number_input("Pendapatan Tahunan ($)", min_value=1000, value=50000)
    int_rate = st.number_input("Suku Bunga (%)", min_value=1.0, value=10.5)
    term = st.selectbox("Durasi Pinjaman (Bulan)", [36, 60])

with col2:
    emp_length = st.number_input("Lama Bekerja (Tahun)", min_value=0, max_value=10, value=5)
    dti = st.number_input("Rasio Utang terhadap Pendapatan (DTI)", min_value=0.0, value=15.0)
    home_ownership = st.selectbox("Status Kepemilikan Rumah", ["RENT", "OWN", "MORTGAGE", "OTHER", "NONE"])
    purpose = st.selectbox("Tujuan Pinjaman", ["credit_card", "debt_consolidation", "educational", "home_improvement", "house", "major_purchase", "medical", "moving", "other", "renewable_energy", "small_business", "vacation", "wedding"])

st.markdown("*(Catatan: Input fitur lainnya diatur ke nilai default/median untuk keperluan demo)*")

# --- 3. PROSES PREDIKSI ---
if st.button("🔍 Prediksi Risiko", type="primary"):
    
    # a. Buat dictionary data nasabah dengan nilai 0 untuk semua kolom awal
    input_data = {col: 0 for col in EXPECTED_COLS}
    
    # b. Masukkan nilai dari input pengguna ke kolom yang sesuai
    input_data['loan_amnt'] = loan_amnt
    input_data['annual_inc'] = annual_inc
    input_data['int_rate'] = int_rate
    input_data['term'] = term
    input_data['emp_length'] = emp_length
    input_data['dti'] = dti
    
    # Nilai default aman (median) untuk fitur lain yang tidak kita munculkan di UI
    input_data['sub_grade'] = 10
    input_data['revol_util'] = 50.0
    input_data['total_acc'] = 20
    
    # c. Logika Menerjemahkan Dropdown ke One-Hot Encoding
    home_col = f"home_ownership_{home_ownership}"
    if home_col in input_data:
        input_data[home_col] = 1
        
    purpose_col = f"purpose_{purpose}"
    if purpose_col in input_data:
        input_data[purpose_col] = 1
        
    # d. Ubah menjadi DataFrame (1 baris)
    df_input = pd.DataFrame([input_data])
    
    # e. Scale datanya menggunakan Scaler dari saat training
    df_scaled = scaler.transform(df_input)
    
    # f. Minta model menebak
    pred = model.predict(df_scaled)
    prob = model.predict_proba(df_scaled)[0][1] * 100 # Peluang probabilitas BAD
    
    # g. Tampilkan Hasil
    st.markdown("---")
    if pred[0] == 1:
        st.error(f"⚠️ **PERINGATAN: Nasabah Berisiko Tinggi (BAD)**")
        st.write(f"Probabilitas Gagal Bayar: **{prob:.2f}%**")
    else:
        st.success(f"✅ **AMAN: Nasabah Berisiko Rendah (GOOD)**")
        st.write(f"Probabilitas Gagal Bayar: **{prob:.2f}%**")