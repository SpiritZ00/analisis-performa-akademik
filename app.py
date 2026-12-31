import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from engine import matrix_math as mm

# ============================================================ TEMA RETRO PIXEL
BG, SURFACE, DEEP = "#1A1C2C", "#262B44", "#141021"
TEXT, MUTED = "#F4F4F4", "#94B0C2"
COIN, MINT, CYAN, CORAL = "#FFCD75", "#38B764", "#41A6F6", "#EF7D57"

st.set_page_config(page_title="Analisis Performa Akademik", page_icon="🕹️", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=IBM+Plex+Mono:wght@400;600;700&display=swap');
:root {{ --pixel: 'Press Start 2P', monospace; --mono: 'IBM Plex Mono', monospace; }}

/* latar + tekstur pixel grid tipis */
[data-testid="stApp"] {{
  background-color: {BG};
  background-image:
    linear-gradient(rgba(148,176,194,.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148,176,194,.05) 1px, transparent 1px);
  background-size: 8px 8px;
}}
[data-testid="stHeader"] {{ background: transparent; }}
html, body, p, li, label, input, textarea, [data-testid="stMarkdownContainer"] {{ font-family: var(--mono); color: {TEXT}; }}

/* semua sudut siku */
*, *::before, *::after {{ border-radius: 0 !important; }}

/* judul & section */
h1, h2, h3, h4 {{ font-family: var(--pixel) !important; letter-spacing: 1px; }}
h3 {{ color: {COIN} !important; font-size: .9rem !important; padding: 1.2rem 0 .4rem; }}
h3::before {{ content: "▶ "; color: {CYAN}; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: {DEEP}; border-right: 3px solid {CYAN}; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
  font-family: var(--pixel); font-size: .65rem; color: {COIN}; line-height: 1.6;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {{ font-family: var(--mono); font-weight: 600; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED} !important; }}

/* label widget utama */
[data-testid="stWidgetLabel"] p {{ color: {MUTED}; font-weight: 600; }}

/* input, select, uploader */
input, [data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stFileUploaderDropzone"] {{
  background: {DEEP} !important; color: {TEXT} !important; border: 2px solid {CYAN} !important;
}}
[data-baseweb="tag"] {{ background: {COIN} !important; }}
[data-baseweb="tag"] span {{ color: {DEEP} !important; font-weight: 700; }}
[data-testid="stFileUploaderDropzone"] * {{ color: {MUTED} !important; }}

/* tombol arcade */
button[kind], [data-testid="stBaseButton-secondary"], [data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {{
  font-family: var(--pixel) !important; font-size: .6rem !important;
  background: {SURFACE} !important; color: {TEXT} !important;
  border: 3px solid {COIN} !important; box-shadow: 4px 4px 0 #0B0D17 !important;
  transition: transform .05s;
}}
button[kind]:hover, [data-testid="stBaseButton-secondary"]:hover {{ background: {COIN} !important; color: {DEEP} !important; }}
button[kind]:active, [data-testid="stBaseButton-secondary"]:active {{
  transform: translate(2px, 2px); box-shadow: 2px 2px 0 #0B0D17 !important;
}}

/* panel: tabel, metrik HUD, alert, expander */
[data-testid="stDataFrame"], [data-testid="stMetric"], [data-testid="stAlertContainer"],
[data-testid="stExpander"] details, [data-testid="stImage"] {{
  border: 3px solid #3B4268 !important; box-shadow: 4px 4px 0 #0B0D17; background: {SURFACE};
}}
[data-testid="stMetric"] {{ padding: 14px 18px; border-color: {COIN} !important; background: {DEEP}; }}
[data-testid="stMetricLabel"] p {{ font-family: var(--pixel); font-size: .6rem; color: {COIN}; }}
[data-testid="stMetricValue"] {{ font-family: var(--mono); color: {MINT}; font-weight: 700; }}
[data-testid="stAlertContainer"] p {{ color: inherit; }}

/* langkah OBE = kotak log terminal */
[data-testid="stExpander"] details {{ background: {DEEP}; border-color: {CYAN} !important; margin-bottom: 6px; }}
[data-testid="stExpander"] summary p {{ font-family: var(--mono); color: {COIN}; font-size: .85rem; }}
[data-testid="stExpander"] summary:hover p {{ color: {CYAN}; }}

/* banner judul RPG */
.hud-title {{
  background: {DEEP}; border: 3px solid {COIN}; box-shadow: 6px 6px 0 #0B0D17;
  padding: 18px 22px; margin-bottom: 8px;
}}
.hud-title .t {{ font-family: var(--pixel); color: {COIN}; font-size: 1.25rem; line-height: 1.7; }}
.hud-title .s {{ font-family: var(--mono); color: {MUTED}; margin-top: 6px; }}
.blink {{ animation: blink 1s steps(1) infinite; color: {MINT}; }}
@keyframes blink {{ 50% {{ opacity: 0; }} }}
.stage {{
  display: inline-block; font-family: var(--pixel); font-size: .75rem; color: {DEEP};
  background: {CYAN}; padding: 10px 14px; margin: 14px 0 4px; box-shadow: 4px 4px 0 #0B0D17;
}}
.badge {{ font-family: var(--pixel); font-size: .6rem; padding: 4px 8px; color: {DEEP}; }}
</style>
""", unsafe_allow_html=True)


def badge(ok: bool) -> str:
    """Badge piksel hijau (OK) atau koral (GAGAL)."""
    return f'<span class="badge" style="background:{MINT if ok else CORAL}">{"OK" if ok else "GAGAL"}</span>'


# ============================================================ SIDEBAR & DATA
MENU = [
    "Data & Dasar Matriks",
    "SPL & OBE Pembobotan",
    "Ruang Vektor (R^4)",
    "Eigen & Transformasi Linier (PCA)",
]
menu = st.sidebar.radio("PILIH STAGE", MENU)
file = st.sidebar.file_uploader("LOAD DATA (CSV)", type="csv")
st.sidebar.caption("Format: kolom 1 = ID, kolom 2-5 = Tugas, Kuis, UTS, UAS.")

df = pd.read_csv(file if file else "data/nilai_mahasiswa.csv")
id_col, komponen = df.columns[0], list(df.columns[1:5])
ids = df[id_col].tolist()
X = df[komponen].values.tolist()          # matriks X (m x 4)

st.markdown(f"""
<div class="hud-title">
  <div class="t">ANALISIS PERFORMA AKADEMIK</div>
  <div class="s">Aljabar Matriks · {len(X)} mahasiswa · 4 komponen <span class="blink">█</span></div>
</div>
<div class="stage">STAGE {MENU.index(menu) + 1} · {menu.upper()}</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ 1
if menu == MENU[0]:
    st.subheader(f"Matriks X ({len(X)} x 4)")
    st.dataframe(df)

    st.subheader("Transpose X^T (4 x m)")
    st.dataframe(pd.DataFrame(mm.manual_transpose(X), index=komponen, columns=ids))

    st.subheader("Rata-rata via perkalian matriks")
    avg = mm.compute_averages_via_matrix(X)
    c1, c2 = st.columns(2)
    c1.write("Rata-rata per mahasiswa: `X · [¼, ¼, ¼, ¼]ᵀ`")
    c1.dataframe(pd.DataFrame({"Rata-rata": avg["avg_per_student"]}, index=ids))
    c2.write("Rata-rata per komponen: `[1/m, ..., 1/m] · X`")
    c2.dataframe(pd.DataFrame({"Rata-rata": avg["avg_per_component"]}, index=komponen))

# ------------------------------------------------------------------ 2
elif menu == MENU[1]:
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
        with st.expander(f"> [{s['step']:02d}] {s['operation']}"):
            st.dataframe(pd.DataFrame(s["matrix"]))

    st.subheader("Solusi bobot w")
    if hasil["status"] != "Solusi Tunggal":
        st.error(f"{hasil['status']} — matriks A singular, bobot tidak dapat ditentukan. "
                 "Ganti mahasiswa yang dipilih (hindari baris yang kelipatan/identik).")
    else:
        w = hasil["weights"]
        st.dataframe(pd.DataFrame({"Bobot w": w}, index=komponen))
        m1, m2, m3 = st.columns(3)
        m1.metric("Σ w", f"{hasil['sum_weights']:.6f}")
        m2.markdown(f"Semua w_i ≥ 0 &nbsp; {badge(min(w) >= -1e-9)}", unsafe_allow_html=True)
        m3.markdown(f"Σ w_i = 1 &nbsp; {badge(abs(hasil['sum_weights'] - 1) <= 1e-6)}", unsafe_allow_html=True)
        if hasil["is_valid_academic_weight"]:
            st.success("Bobot valid secara akademis.")
        else:
            st.warning("Bobot tidak valid (ada w_i negatif atau Σ w_i ≠ 1). Ubah target nilai akhir.")

# ------------------------------------------------------------------ 3
elif menu == MENU[2]:
    c1, c2 = st.columns(2)
    n1 = c1.selectbox("Mahasiswa 1", ids, index=0)
    n2 = c2.selectbox("Mahasiswa 2", ids, index=1)
    k1 = c1.slider("Skalar c1", -2.0, 2.0, 0.5, 0.1)
    k2 = c2.slider("Skalar c2", -2.0, 2.0, 0.5, 0.1)
    st.write("Vektor referensi (default 100 semua):")
    ref = [col.number_input(k, value=100.0, key=f"ref_{k}") for col, k in zip(st.columns(4), komponen)]

    v1, v2 = X[ids.index(n1)], X[ids.index(n2)]
    r = mm.vector_space_analysis(v1, v2, k1, k2, ref)

    st.subheader("Kombinasi linier & proyeksi")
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
    pcs = [f"PC{i + 1}" for i in range(len(p["eigenvalues"]))]

    st.subheader("Matriks kovarians S")
    st.dataframe(pd.DataFrame(p["covariance_matrix"], index=komponen, columns=komponen))

    st.subheader("Eigenvalue & eigenvector")
    st.dataframe(pd.DataFrame({
        "λ": p["eigenvalues"],
        "Varians dijelaskan": p["explained_variance_ratio"],
        "Eigenvector v": [str([round(x, 4) for x in v]) for v in p["eigenvectors"]],
    }, index=pcs))

    st.subheader("Verifikasi S·v ≈ λ·v")
    st.dataframe(pd.DataFrame([{
        "λ": e["eigenvalue"],
        "Galat maks |S·v − λ·v|": e["max_error"],
        "Lolos (< 1e-6)": "OK" if e["is_verified"] else "GAGAL",
    } for e in p["eigen_verification"]], index=pcs))

    st.subheader("Proyeksi R^4 → R^2")
    Z = p["projected_2d"]
    with plt.rc_context({"font.family": "monospace", "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT}):
        fig, ax = plt.subplots(figsize=(8, 5), facecolor=BG)
        ax.set_facecolor(SURFACE)
        for side in ax.spines.values():
            side.set_color(CYAN)
            side.set_linewidth(2)
        ax.grid(color=MUTED, linestyle="--", linewidth=0.6, alpha=0.25)
        ax.axhline(0, color=MUTED, lw=1, alpha=0.5)
        ax.axvline(0, color=MUTED, lw=1, alpha=0.5)
        ax.scatter([z[0] for z in Z], [z[1] for z in Z], marker="s", s=70,
                   color=COIN, edgecolors=DEEP, linewidths=1.5, zorder=3)
        for i, z in enumerate(Z):
            ax.annotate(ids[i], (z[0], z[1]), textcoords="offset points", xytext=(6, 5),
                        fontsize=8, color=CYAN)
        ax.set_xlabel(f"PC1 ({p['explained_variance_ratio'][0]:.1%})")
        ax.set_ylabel(f"PC2 ({p['explained_variance_ratio'][1]:.1%})")
        st.pyplot(fig)
        plt.close(fig)
