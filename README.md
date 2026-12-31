# Analisis Performa Akademik Mahasiswa

Proyek Aljabar Matriks (Python + Streamlit). Semua perhitungan matriks ditulis manual tanpa `numpy.linalg`.

## Struktur

```
data/nilai_mahasiswa.csv   dataset sintetis (MHS-01..MHS-12: Tugas, Kuis, UTS, UAS)
engine/matrix_math.py      fungsi matriks manual
app.py                     aplikasi Streamlit
tests/test_validation.py   validasi hitung manual & kasus singular
```

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Menjalankan

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m tests.test_validation
```
