import streamlit as st
import pandas as pd
import joblib
import re

def to_float_safe(value):
    """
    Mengubah nilai seperti '161 cm', '58 kg', '170cm' menjadi float
    """
    if pd.isna(value):
        return 0.0

    if isinstance(value, (int, float)):
        return float(value)

    # Ambil angka saja
    value = str(value)
    value = re.findall(r"[-+]?\d*\.\d+|\d+", value)

    return float(value[0]) if value else 0.0

# ================================
# KONFIGURASI HALAMAN
# ================================
st.set_page_config(
    page_title="Prediksi Kemenangan Atlet Pencak Silat",
    page_icon="🥋",
    layout="centered"
)

st.title("🥋 Prediksi Peluang Kemenangan Atlet Pencak Silat")
st.caption("Sistem prediksi berbasis data atlet menggunakan Random Forest")

st.divider()

# ================================
# LOAD MODEL & DATA
# ================================
model = joblib.load("rf_model.pkl")
feature_names = joblib.load("rf_feature_names.pkl")

df = pd.read_csv("dataset kejurdun ts 2025.csv", encoding="latin1")
df.columns = df.columns.str.strip()  # WAJIB

# ================================
# ENCODING MAP (HARUS SAMA DENGAN COLAB)
# ================================
gender_map = {
    "Laki-laki": 1,
    "Perempuan": 0
}

# ================================
# INPUT SISTEM (BERDASARKAN DATA)
# ================================
jenis_kelamin = st.selectbox(
    "Pilih Jenis Kelamin",
    sorted(df["Jenis Kelamin"].unique())
)

kategori_tanding = st.selectbox(
    "Pilih Kategori / Kelas Tanding",
    sorted(df["Kategori Tanding"].unique())
)

# ================================
# FILTER DATA ATLET
# ================================
filtered_df = df[
    (df["Jenis Kelamin"] == jenis_kelamin) &
    (df["Kategori Tanding"] == kategori_tanding)
]

if filtered_df.empty:
    st.warning("Tidak ada atlet pada kombinasi ini.")
    st.stop()

# ================================
# PILIH ATLET
# ================================
nama_atlet = st.selectbox(
    "Pilih Nama Atlet",
    sorted(filtered_df["Nama Lengkap Atlet"].unique())
)

st.divider()

# ================================
# AMBIL DATA ATLET TERPILIH
# ================================
data_atlet = filtered_df[
    filtered_df["Nama Lengkap Atlet"] == nama_atlet
].iloc[0]

# ================================
# BENTUK INPUT MODEL (AMAN)
# ================================
X_input = pd.DataFrame(columns=feature_names)

for col in feature_names:
    value = data_atlet[col]

    # Encoding Jenis Kelamin
    if col == "Jenis Kelamin":
        value = gender_map[value]

    value = to_float_safe(value)
    X_input.loc[0, col] = value


# ================================
# PREDIKSI
# ================================
if st.button("🔮 Prediksi Hasil Pertandingan"):
    pred = model.predict(X_input)[0]
    prob = model.predict_proba(X_input)[0]

    hasil = "MENANG 🟢" if pred == 1 else "KALAH 🔴"
    peluang = prob[1] if pred == 1 else prob[0]

    st.subheader("📊 Hasil Prediksi")
    st.metric("Prediksi", hasil)
    st.metric("Peluang", f"{peluang*100:.2f}%")

    # ================================
    # FAKTOR PENGARUH
    # ================================
    st.subheader("🧠 Faktor yang Paling Berpengaruh")

    importance_df = pd.DataFrame({
        "Fitur": feature_names,
        "Pengaruh": model.feature_importances_
    }).sort_values(by="Pengaruh", ascending=False)

    st.dataframe(importance_df.head(5), use_container_width=True)

    st.caption(
        "Faktor di atas menunjukkan fitur yang paling memengaruhi "
        "hasil prediksi berdasarkan model Random Forest."
    )
