import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analisis Performa Akademik", layout="wide")
st.title("Analisis Performa Akademik Mahasiswa")

menu = st.sidebar.radio("Menu", [
    "Dataset",
    "Dasar Matriks & Statistik",
    "SPL & OBE Pembobotan",
    "Ruang Vektor",
    "PCA / Eigen & Transformasi Linier",
])

file = st.sidebar.file_uploader("Upload CSV (opsional)", type="csv")
df = pd.read_csv(file if file else "data/nilai_mahasiswa.csv")

st.header(menu)

if menu == "Dataset":
    st.dataframe(df)
else:
    st.info("Belum diimplementasikan.")
