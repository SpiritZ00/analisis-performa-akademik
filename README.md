# Aplikasi Analisis Performa Akademik Mahasiswa

Proyek kuliah **Aljabar Matriks** berbasis **Python** dan **Streamlit** untuk menganalisis performa akademik mahasiswa dari 4 komponen penilaian (`Tugas`, `Kuis`, `UTS`, `UAS`).

Seluruh operasi inti Aljabar Matriks (transpose, perkalian matriks, determinan, eliminasi Gauss-Jordan/OBE, penyelesaian SPL, ruang vektor, dan kovarians) ditulis **secara manual** menggunakan *looping* Python tanpa *built-in solver* (`numpy.linalg.solve`, `numpy.linalg.det`, `np.dot`, `np.matmul`). Khusus perhitungan *eigenvalue* & *eigenvector* matriks kovarians $4 \times 4$ pada PCA menggunakan `numpy.linalg.eigh` yang disertai **verifikasi numerik manual** $S \cdot v \approx \lambda \cdot v$.

---

## Struktur Proyek

```text
analisis-performa-akademik/
├── data/
│   └── nilai_mahasiswa.csv      # Dataset sintetis anonim (MHS-01..MHS-12: Tugas, Kuis, UTS, UAS)
├── engine/
│   └── matrix_math.py           # Mesin perhitungan Aljabar Matriks manual
├── tests/
│   └── test_validation.py       # Skrip pengujian otomatis (normal, singular det=0, & eigen PCA)
├── app.py                       # Antarmuka dashboard interaktif Streamlit
├── requirements.txt             # Dependensi: streamlit, pandas, numpy, matplotlib
└── README.md                    # Dokumentasi proyek & panduan menjalankan
```

---

## Pemetaan Fitur Utama vs Modul Eksplorasi

| No | Materi Aljabar Matriks | Kategori | Menu di Dashboard (`app.py`) | Fungsi di `engine/matrix_math.py` |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Dasar-dasar Matriks & Transpose | **Fitur Utama** | Data & Dasar Matriks | `manual_transpose`, `manual_matmul`, `compute_averages_via_matrix` |
| 2 | Determinan & Singularitas | **Fitur Utama** | SPL & OBE Pembobotan | `manual_determinant` |
| 3 | Operasi Baris Elementer (OBE) | **Fitur Utama** | SPL & OBE Pembobotan | `manual_gauss_jordan` |
| 4 | Sistem Persamaan Linier (SPL) | **Fitur Utama** | SPL & OBE Pembobotan | `solve_spl_weights` |
| 5 | Ruang Vektor di $\mathbb{R}^4$ | **Modul Eksplorasi** | Ruang Vektor (`R^4`) | `vector_space_analysis` |
| 6 | Nilai & Vektor Eigen | **Modul Eksplorasi** | Eigen & Transformasi Linier (PCA) | `compute_pca_and_eigen` |
| 7 | Transformasi Linier ($\mathbb{R}^4 \to \mathbb{R}^2$) | **Modul Eksplorasi** | Eigen & Transformasi Linier (PCA) | `compute_pca_and_eigen` |

---

## Instalasi & Cara Menjalankan

### 1. Windows (PowerShell)

```powershell
# Buat virtual environment dan install dependensi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Jalankan aplikasi Streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py

# Jalankan pengujian otomatis
.\.venv\Scripts\python.exe tests/test_validation.py
```

*(Gunakan perintah langsung `.\.venv\Scripts\python.exe` agar tidak terblokir ExecutionPolicy PowerShell saat aktivasi `.venv`.)*

### 2. macOS / Linux

```bash
# Buat virtual environment dan install dependensi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Jalankan aplikasi Streamlit
streamlit run app.py

# Jalankan pengujian otomatis
python3 tests/test_validation.py
```

Untuk menghentikan server Streamlit, tekan `Ctrl + C` di terminal.

---

## Format Dataset CSV

Aplikasi menggunakan dataset bawaan `data/nilai_mahasiswa.csv` (12 mahasiswa anonim) dan mendukung unggah file CSV *custom* melalui sidebar dengan format 5 kolom:

```csv
ID_Mahasiswa,Tugas,Kuis,UTS,UAS
MHS-01,85,80,78,88
```

---

## Ringkasan Pengujian (`tests/test_validation.py`)

- **Skenario 1 (Normal):** Validasi perkalian matriks $2 \times 2$, determinan $2 \times 2$ & $4 \times 4$, serta SPL pembobotan solusi tunggal $w = [0.2, 0.2, 0.3, 0.3]^T$ ($\sum w_i = 1$, semua $w_i \ge 0$).
- **Skenario 2 (Kasus Batas / Singular $\det = 0$):** Matriks dengan baris identik/kelipatan terdeteksi aman tanpa *crash* (`Tidak Ada Solusi` / `Solusi Tak Hingga Banyak`).
- **Skenario 3 (PCA & Verifikasi Eigen):** Keempat pasangan $(\lambda_i, v_i)$ dari dataset bawaan terverifikasi memenuhi $|S \cdot v_i - \lambda_i \cdot v_i| < 10^{-6}$ (galat maksimum $\approx 1.33 \times 10^{-13}$) dan proyeksi $\mathbb{R}^4 \to \mathbb{R}^2$ menghasilkan matriks $12 \times 2$.

---

## Checklist Pengumpulan Akhir

- [ ] Laporan Akhir Proyek (Template PA/KP TI PCR — PDF & DOCX)
- [ ] Source Code & Dataset Uji (ZIP + `README.md` / link GitHub / Streamlit Cloud)
- [ ] Lembar Validasi Hitung Manual vs Output Program
- [ ] Laporan Log Prompt AI (3 tabel terpisah: **Claude**, **DeepSeek**, **Gemini** + screenshot)
- [ ] Video Demo YouTube Shorts (vertikal 9:16, durasi **2:30 – 3:00 menit**)
