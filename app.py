import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from engine import matrix_math as mm

st.set_page_config(page_title="Analisis Performa Akademik", layout="wide")
st.title("Analisis Performa Akademik Mahasiswa")

menu = st.sidebar.radio("Menu", [
    "Data & Dasar Matriks",
    "SPL & OBE Pembobotan",
    "Ruang Vektor (R^4)",
    "Eigen & Transformasi Linier (PCA)",
])
file = st.sidebar.file_uploader("Upload CSV (opsional)", type="csv")
st.sidebar.caption("Format: kolom 1 = ID, kolom 2-5 = Tugas, Kuis, UTS, UAS.")

# --- Muat data: kolom pertama = ID, empat kolom berikutnya = komponen nilai ---
df = pd.read_csv(file if file else "data/nilai_mahasiswa.csv")
id_col, komponen = df.columns[0], list(df.columns[1:5])
ids = df[id_col].tolist()
X = df[komponen].values.tolist()          # matriks X (m x 4)
st.header(menu)

# ------------------------------------------------------------------ 1
if menu == "Data & Dasar Matriks":
    st.subheader(f"Matriks X ({len(X)} x 4)")
    st.dataframe(df)

    st.subheader("Transpose X^T (4 x m)")
    st.dataframe(pd.DataFrame(mm.manual_transpose(X), index=komponen, columns=ids))

    st.subheader("Rata-rata via perkalian matriks")
    avg = mm.compute_averages_via_matrix(X)
    c1, c2 = st.columns(2)
    c1.write("Rata-rata per mahasiswa: X · [¼, ¼, ¼, ¼]ᵀ")
    c1.dataframe(pd.DataFrame({"Rata-rata": avg["avg_per_student"]}, index=ids))
    c2.write("Rata-rata per komponen: [1/m, ..., 1/m] · X")
    c2.dataframe(pd.DataFrame({"Rata-rata": avg["avg_per_component"]}, index=komponen))

# ------------------------------------------------------------------ 2
elif menu == "SPL & OBE Pembobotan":
    st.write("Cari bobot w dari **A · w = b**: tiap baris A = nilai 1 mahasiswa, b = target nilai akhirnya.")
    pilih = st.multiselect("Pilih tepat 4 mahasiswa (baris matriks A)", ids, default=ids[:4])
    if len(pilih) != 4:
        st.warning("Pilih tepat 4 mahasiswa agar A berukuran 4 x 4.")
        st.stop()

    A = [X[ids.index(i)] for i in pilih]
    # target default: nilai akhir bila bobot = 20/20/30/30
    b_default = [r[0] for r in mm.manual_matmul(A, [[0.2], [0.2], [0.3], [0.3]])]
    st.write("Target nilai akhir (b):")
    cols = st.columns(4)
    b = [cols[k].number_input(pilih[k], 0.0, 100.0, round(b_default[k], 2), 0.5, key=f"b_{pilih[k]}")
         for k in range(4)]

    st.subheader("Matriks koefisien A")
    st.dataframe(pd.DataFrame(A, index=pilih, columns=komponen))

    det = mm.manual_determinant(A)
    st.subheader("Determinan A")
    st.metric("det(A)", f"{det['det']:.4f}")
    (st.error if det["is_singular"] else st.success)(det["interpretation"])

    hasil = mm.solve_spl_weights(A, b)
    st.subheader("Langkah OBE (Gauss-Jordan)")
    for s in hasil["steps"]:
        with st.expander(f"Langkah {s['step']}: {s['operation']}"):
            st.dataframe(pd.DataFrame(s["matrix"]))

    st.subheader("Solusi bobot w")
    if hasil["status"] != "Solusi Tunggal":
        st.error(f"{hasil['status']} — matriks A singular, bobot tidak dapat ditentukan. "
                 "Ganti mahasiswa yang dipilih (hindari baris yang kelipatan/identik).")
    else:
        w = hasil["weights"]
        st.dataframe(pd.DataFrame({"Bobot w": w}, index=komponen))
        st.write(f"Σ w = {hasil['sum_weights']:.6f}")
        st.write("Semua w_i ≥ 0:", "✅" if min(w) >= -1e-9 else "❌")
        st.write("Σ w_i = 1:", "✅" if abs(hasil["sum_weights"] - 1) <= 1e-6 else "❌")
        if hasil["is_valid_academic_weight"]:
            st.success("Bobot valid secara akademis.")
        else:
            st.warning("Bobot tidak valid (ada w_i negatif atau Σ w_i ≠ 1). Ubah target nilai akhir.")

# ------------------------------------------------------------------ 3
elif menu == "Ruang Vektor (R^4)":
    c1, c2 = st.columns(2)
    n1 = c1.selectbox("Mahasiswa 1", ids, index=0)
    n2 = c2.selectbox("Mahasiswa 2", ids, index=1)
    k1 = c1.slider("Skalar c1", -2.0, 2.0, 0.5, 0.1)
    k2 = c2.slider("Skalar c2", -2.0, 2.0, 0.5, 0.1)
    st.write("Vektor referensi (default 100 semua):")
    ref = [col.number_input(k, value=100.0, key=f"ref_{k}") for col, k in zip(st.columns(4), komponen)]

    v1, v2 = X[ids.index(n1)], X[ids.index(n2)]
    r = mm.vector_space_analysis(v1, v2, k1, k2, ref)

    st.dataframe(pd.DataFrame(
        [v1, v2, r["linear_combination"], r["projection"]],
        index=[n1, n2, f"{k1}·{n1} + {k2}·{n2}", f"Proyeksi {n1} ke referensi"],
        columns=komponen))
    m1, m2 = st.columns(2)
    m1.metric("Dot product v1 · v2", f"{r['dot_product']:.2f}")
    m2.metric("Cosine similarity", f"{r['cosine_similarity']:.4f}")

# ------------------------------------------------------------------ 4
else:
    p = mm.compute_pca_and_eigen(X)

    st.subheader("Matriks kovarians S")
    st.dataframe(pd.DataFrame(p["covariance_matrix"], index=komponen, columns=komponen))

    st.subheader("Eigenvalue & eigenvector")
    st.dataframe(pd.DataFrame({
        "λ": p["eigenvalues"],
        "Varians dijelaskan": p["explained_variance_ratio"],
        "Eigenvector v": [str([round(x, 4) for x in v]) for v in p["eigenvectors"]],
    }, index=[f"PC{i + 1}" for i in range(len(p["eigenvalues"]))]))

    st.subheader("Verifikasi S·v ≈ λ·v")
    st.dataframe(pd.DataFrame([{
        "λ": e["eigenvalue"],
        "Galat maks |S·v − λ·v|": e["max_error"],
        "Lolos (< 1e-6)": "✅" if e["is_verified"] else "❌",
    } for e in p["eigen_verification"]], index=[f"PC{i + 1}" for i in range(4)]))

    st.subheader("Proyeksi R^4 → R^2")
    Z = p["projected_2d"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([z[0] for z in Z], [z[1] for z in Z])
    for i, z in enumerate(Z):
        ax.annotate(ids[i], (z[0], z[1]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel(f"PC1 ({p['explained_variance_ratio'][0]:.1%})")
    ax.set_ylabel(f"PC2 ({p['explained_variance_ratio'][1]:.1%})")
    st.pyplot(fig)
