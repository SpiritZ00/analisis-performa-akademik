from __future__ import annotations

import numpy as np

Matrix = list[list[float]]
Vector = list[float]

EPS = 1e-12
RANK_EPS = 1e-9
EIGEN_TOL = 1e-6


def _as_matrix(A) -> Matrix:
    """Konversi input matriks ke list of lists float dan validasi rectangular."""
    if hasattr(A, "tolist"):
        A = A.tolist()

    if not isinstance(A, (list, tuple)):
        raise TypeError("Matriks harus berupa list of lists atau numpy.ndarray.")

    mat: Matrix = [[float(x) for x in row] for row in A]

    if mat:
        width = len(mat[0])
        if any(len(row) != width for row in mat):
            raise ValueError("Matriks tidak rectangular: panjang setiap baris harus sama.")

    return mat


def _as_vector(v) -> Vector:
    """Konversi input vektor ke list float."""
    if hasattr(v, "tolist"):
        v = v.tolist()

    if not isinstance(v, (list, tuple)):
        raise TypeError("Vektor harus berupa list atau numpy.ndarray.")

    return [float(x) for x in v]


def _copy_matrix(A: Matrix) -> Matrix:
    """Salin matriks agar tidak terjadi mutasi tidak sengaja."""
    return [row[:] for row in A]


def _dot(a: Vector, b: Vector) -> float:
    """Dot product manual untuk dua vektor."""
    if len(a) != len(b):
        raise ValueError("Panjang vektor tidak sama untuk dot product.")
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def _norm(a: Vector) -> float:
    """Norma Euclidean manual."""
    total = 0.0
    for x in a:
        total += x * x
    return total ** 0.5


def manual_transpose(A: Matrix) -> Matrix:
    """
    Mengembalikan transpose matriks A.

    Rumus:
        (A^T)_{ij} = A_{ji}
    """
    A = _as_matrix(A)

    if not A:
        return []

    m = len(A)
    n = len(A[0])

    result: Matrix = []
    for j in range(n):
        row: Vector = []
        for i in range(m):
            row.append(A[i][j])
        result.append(row)

    return result


def manual_matmul(A: Matrix, B: Matrix) -> Matrix:
    """
    Perkalian matriks manual A * B.

    Syarat:
        A berukuran m x k
        B berukuran k x n

    Rumus:
        (A * B)_{ij} = sum_{t=0}^{k-1} A_{it} * B_{tj}
    """
    A = _as_matrix(A)
    B = _as_matrix(B)

    if not A or not B:
        raise ValueError("Matriks A dan B tidak boleh kosong.")

    m = len(A)
    k_a = len(A[0])
    k_b = len(B)
    n = len(B[0])

    if k_a != k_b:
        raise ValueError(
            f"Ukuran matriks tidak kompatibel untuk perkalian: "
            f"A({m}x{k_a}) dan B({k_b}x{n})."
        )

    result: Matrix = []
    for i in range(m):
        out_row: Vector = []
        for j in range(n):
            total = 0.0
            for t in range(k_a):
                total += A[i][t] * B[t][j]
            out_row.append(total)
        result.append(out_row)

    return result


def compute_averages_via_matrix(X: Matrix) -> dict:
    """
    Menghitung rata-rata nilai mahasiswa menggunakan operasi matriks.

    Input:
        X berukuran m x 4, kolom = [Tugas, Kuis, UTS, UAS].

    Rata-rata per mahasiswa:
        avg_student = X * [1/4, 1/4, 1/4, 1/4]^T

    Rata-rata per komponen:
        avg_component = [1/m, ..., 1/m] * X
    """
    X = _as_matrix(X)

    if not X:
        raise ValueError("Matriks nilai X tidak boleh kosong.")

    if len(X[0]) != 4:
        raise ValueError("Matriks X harus memiliki tepat 4 kolom: Tugas, Kuis, UTS, UAS.")

    m = len(X)

    bobot_mahasiswa: Matrix = [
        [0.25],
        [0.25],
        [0.25],
        [0.25],
    ]

    avg_student_matrix = manual_matmul(X, bobot_mahasiswa)
    avg_per_student = [row[0] for row in avg_student_matrix]

    bobot_komponen: Matrix = [[1.0 / m for _ in range(m)]]
    avg_component_matrix = manual_matmul(bobot_komponen, X)
    avg_per_component = avg_component_matrix[0]

    return {
        "avg_per_student": avg_per_student,
        "avg_per_component": avg_per_component,
    }


def _determinant_recursive(A: Matrix) -> float:
    """Determinan manual rekursif dengan ekspansi kofaktor baris pertama."""
    n = len(A)

    if n == 0:
        return 1.0

    if n == 1:
        return A[0][0]

    if n == 2:
        return A[0][0] * A[1][1] - A[0][1] * A[1][0]

    total = 0.0

    for col in range(n):
        minor: Matrix = []
        for r in range(1, n):
            minor_row: Vector = []
            for c in range(n):
                if c != col:
                    minor_row.append(A[r][c])
            minor.append(minor_row)

        sign = 1.0 if col % 2 == 0 else -1.0
        total += sign * A[0][col] * _determinant_recursive(minor)

    return total


def manual_determinant(A: Matrix) -> dict:
    """
    Menghitung determinan matriks persegi secara manual.

    Mendukung 2x2, 3x3, 4x4, dan matriks persegi lain melalui
    ekspansi kofaktor rekursif.

    Mengembalikan:
        det            : nilai determinan
        is_singular    : True jika |det| < 1e-9
        interpretation : penjelasan makna determinan
    """
    A = _as_matrix(A)

    if not A:
        det = 1.0
    else:
        n = len(A)
        if any(len(row) != n for row in A):
            raise ValueError("Determinan hanya dapat dihitung untuk matriks persegi.")
        det = _determinant_recursive(A)

    is_singular = abs(det) < 1e-9

    if is_singular:
        interpretation = (
            "Determinan bernilai nol. Matriks singular, sehingga sistem persamaan linear "
            "tidak memiliki solusi tunggal. Kolom-kolom matriks saling bergantung linier "
            "atau ada baris/kolom yang redundan. Determinan BUKAN indeks prestasi mahasiswa, "
            "melainkan indikator keunikan solusi SPL dan keterkaitan linier antar kolom."
        )
    else:
        interpretation = (
            "Determinan tidak nol. Matriks nonsingular, sehingga sistem persamaan linear "
            "dengan matriks koefisien tersebut memiliki solusi tunggal. Determinan BUKAN "
            "indeks prestasi mahasiswa, melainkan indikator keunikan solusi SPL dan "
            "keterkaitan linier antar kolom."
        )

    return {
        "det": float(det),
        "is_singular": bool(is_singular),
        "interpretation": interpretation,
    }


def manual_gauss_jordan(A: Matrix, b: Vector | None = None) -> dict:
    """
    Eliminasi Gauss-Jordan manual dengan partial pivoting.

    Jika b diberikan, operasi dilakukan pada matriks augmented [A | b].
    Jika b tidak diberikan, operasi dilakukan pada A saja.

    Setiap langkah OBE dicatat:
        - pertukaran baris
        - perkalian baris dengan skalar tak nol
        - penjumlahan kelipatan baris

    Mengembalikan:
        rref_matrix    : hasil RREF dari A atau [A | b]
        steps          : daftar langkah OBE beserta salinan matriks
        rank           : rank matriks koefisien A
        rank_augmented : rank matriks augmented [A | b]
    """
    A = _as_matrix(A)

    if b is not None:
        b = _as_vector(b)
        if len(b) != len(A):
            raise ValueError("Panjang vektor b harus sama dengan jumlah baris matriks A.")

    if not A:
        return {
            "rref_matrix": [],
            "steps": [],
            "rank": 0,
            "rank_augmented": 0,
            "coefficient_columns": 0,
            "augmented": b is not None,
        }

    n_coeff = len(A[0])

    if b is None:
        M = _copy_matrix(A)
        augmented = False
    else:
        M = []
        for i in range(len(A)):
            M.append(A[i][:] + [b[i]])
        augmented = True

    rows = len(M)
    cols = len(M[0]) if M else 0

    steps: list[dict] = []

    def record(operation: str) -> None:
        steps.append(
            {
                "step": len(steps) + 1,
                "operation": operation,
                "matrix": _copy_matrix(M),
            }
        )

    pivot_row = 0

    for col in range(n_coeff):
        if pivot_row >= rows:
            break

        pivot_candidate = pivot_row
        max_abs = abs(M[pivot_candidate][col])

        for r in range(pivot_row + 1, rows):
            val = abs(M[r][col])
            if val > max_abs:
                max_abs = val
                pivot_candidate = r

        if max_abs <= EPS:
            continue

        if pivot_candidate != pivot_row:
            M[pivot_row], M[pivot_candidate] = M[pivot_candidate], M[pivot_row]
            record(
                f"Tukar baris {pivot_row + 1} dengan baris {pivot_candidate + 1} "
                f"(partial pivoting pada kolom {col + 1})."
            )

        pivot_value = M[pivot_row][col]

        if abs(pivot_value - 1.0) > EPS:
            for c in range(cols):
                M[pivot_row][c] = M[pivot_row][c] / pivot_value
            record(
                f"Baris {pivot_row + 1} dibagi dengan {pivot_value:.12g} "
                f"agar pivot kolom {col + 1} menjadi 1."
            )

        for r in range(rows):
            if r == pivot_row:
                continue

            factor = M[r][col]
            if abs(factor) <= EPS:
                continue

            for c in range(cols):
                M[r][c] = M[r][c] - factor * M[pivot_row][c]

            record(
                f"Baris {r + 1} = Baris {r + 1} - ({factor:.12g}) * "
                f"Baris {pivot_row + 1} untuk menghilangkan elemen kolom {col + 1}."
            )

        pivot_row += 1

    rank_coeff = 0
    for r in range(rows):
        if any(abs(M[r][c]) > RANK_EPS for c in range(n_coeff)):
            rank_coeff += 1

    rank_augmented = 0
    for r in range(rows):
        if any(abs(M[r][c]) > RANK_EPS for c in range(cols)):
            rank_augmented += 1

    return {
        "rref_matrix": M,
        "steps": steps,
        "rank": rank_coeff,
        "rank_augmented": rank_augmented,
        "coefficient_columns": n_coeff,
        "augmented": augmented,
    }


def solve_spl_weights(A: Matrix, b: Vector) -> dict:
    """
    Menyelesaikan sistem persamaan linear A * w = b untuk mencari vektor bobot w.

    Metode:
        Eliminasi Gauss-Jordan manual pada matriks augmented [A | b].

    Status solusi:
        - "Solusi Tunggal"
        - "Solusi Tak Hingga Banyak"
        - "Tidak Ada Solusi"

    Jika solusi tunggal, dilakukan validasi bobot akademis:
        - semua w_i >= 0
        - sum(w_i) approx 1 dengan toleransi 1e-6
    """
    A = _as_matrix(A)
    b = _as_vector(b)

    if len(A) != len(b):
        raise ValueError("Jumlah baris A harus sama dengan panjang b.")

    if not A:
        raise ValueError("Matriks A tidak boleh kosong.")

    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("solve_spl_weights membutuhkan matriks A yang persegi.")

    det_info = manual_determinant(A)
    gj = manual_gauss_jordan(A, b)

    rank_A = gj["rank"]
    rank_aug = gj["rank_augmented"]
    rref = gj["rref_matrix"]

    weights: Vector | None = None
    is_valid_academic_weight = False
    sum_weights: float | None = None

    if rank_A < rank_aug:
        status = "Tidak Ada Solusi"
    elif rank_A < n:
        status = "Solusi Tak Hingga Banyak"
    else:
        status = "Solusi Tunggal"

        weights = []
        for i in range(n):
            weights.append(float(rref[i][n]))

        sum_weights = sum(weights)
        semua_non_negatif = all(w >= -1e-9 for w in weights)
        jumlah_satu = abs(sum_weights - 1.0) <= 1e-6
        is_valid_academic_weight = bool(semua_non_negatif and jumlah_satu)

    return {
        "status": status,
        "weights": weights,
        "is_valid_academic_weight": bool(is_valid_academic_weight),
        "sum_weights": sum_weights,
        "steps": gj["steps"],
        "det_A": det_info["det"],
        "rank_A": rank_A,
        "rank_augmented": rank_aug,
    }


def vector_space_analysis(
    v1: Vector,
    v2: Vector,
    c1: float = 0.5,
    c2: float = 0.5,
    v_ref: Vector | None = None,
) -> dict:
    """
    Analisis ruang vektor di R^4 untuk profil nilai mahasiswa.

    Menghitung:
        - kombinasi linier: c1 * v1 + c2 * v2
        - dot product manual
        - cosine similarity manual
        - proyeksi ortogonal v1 ke v_ref:
              proj = (v1 . v_ref) / (v_ref . v_ref) * v_ref

    Jika v_ref None, default v_ref = [100, 100, 100, 100].
    """
    v1 = _as_vector(v1)
    v2 = _as_vector(v2)

    if len(v1) != len(v2):
        raise ValueError("v1 dan v2 harus memiliki dimensi yang sama.")

    if v_ref is None:
        v_ref = [100.0, 100.0, 100.0, 100.0]
    else:
        v_ref = _as_vector(v_ref)

    if len(v_ref) != len(v1):
        raise ValueError("v_ref harus memiliki dimensi yang sama dengan v1 dan v2.")

    linear_combination: Vector = []
    for i in range(len(v1)):
        linear_combination.append(c1 * v1[i] + c2 * v2[i])

    dot_v1_v2 = _dot(v1, v2)
    norm_v1 = _norm(v1)
    norm_v2 = _norm(v2)

    if norm_v1 == 0.0 or norm_v2 == 0.0:
        cosine_similarity = 0.0
    else:
        cosine_similarity = dot_v1_v2 / (norm_v1 * norm_v2)

    dot_v1_vref = _dot(v1, v_ref)
    dot_vref_vref = _dot(v_ref, v_ref)

    if dot_vref_vref == 0.0:
        projection = [0.0 for _ in v_ref]
    else:
        scale = dot_v1_vref / dot_vref_vref
        projection = [scale * x for x in v_ref]

    return {
        "linear_combination": linear_combination,
        "dot_product": dot_v1_v2,
        "cosine_similarity": cosine_similarity,
        "projection": projection,
        "dot_v1_vref": dot_v1_vref,
        "norm_v1": norm_v1,
        "norm_v2": norm_v2,
        "norm_v_ref": _norm(v_ref),
        "v_ref": v_ref,
    }


def compute_pca_and_eigen(X: Matrix) -> dict:
    """
    Pengantar PCA untuk matriks nilai X berukuran m x 4.

    Langkah:
        1. Mean-centering: X_c = X - mean
        2. Kovarians: S = (1 / (m - 1)) * X_c^T * X_c
        3. Eigenvalue dan eigenvector S menggunakan numpy.linalg.eigh
        4. Verifikasi numerik: S * v_i approx lambda_i * v_i
           menggunakan manual_matmul
        5. Transformasi linier R^4 -> R^2:
               Z = X_c * W
           dengan W berisi 2 eigenvector utama.
    """
    X = _as_matrix(X)

    if not X:
        raise ValueError("Matriks X tidak boleh kosong.")

    m = len(X)
    n_features = len(X[0])

    if m < 2:
        raise ValueError("PCA membutuhkan minimal 2 baris data.")

    mean_vector: Vector = []
    for j in range(n_features):
        total = 0.0
        for i in range(m):
            total += X[i][j]
        mean_vector.append(total / m)

    centered_X: Matrix = []
    for i in range(m):
        row: Vector = []
        for j in range(n_features):
            row.append(X[i][j] - mean_vector[j])
        centered_X.append(row)

    Xt = manual_transpose(centered_X)
    XtX = manual_matmul(Xt, centered_X)

    denom = m - 1
    covariance_matrix: Matrix = []
    for i in range(n_features):
        row: Vector = []
        for j in range(n_features):
            row.append(XtX[i][j] / denom)
        covariance_matrix.append(row)

    S_np = np.array(covariance_matrix, dtype=float)
    eigvals_np, eigvecs_np = np.linalg.eigh(S_np)

    order = np.argsort(eigvals_np)[::-1]

    eigenvalues: Vector = []
    eigenvectors: list[Vector] = []

    for idx in order:
        eigenvalues.append(float(eigvals_np[idx]))
        vec: Vector = []
        for row_idx in range(n_features):
            vec.append(float(eigvecs_np[row_idx, idx]))
        eigenvectors.append(vec)

    eigen_verification: list[dict] = []

    for lam, vec in zip(eigenvalues, eigenvectors):
        vec_col: Matrix = [[x] for x in vec]
        lhs_matrix = manual_matmul(covariance_matrix, vec_col)
        lhs = [lhs_matrix[i][0] for i in range(n_features)]
        rhs = [lam * vec[i] for i in range(n_features)]

        max_error = 0.0
        for i in range(n_features):
            err = abs(lhs[i] - rhs[i])
            if err > max_error:
                max_error = err

        eigen_verification.append(
            {
                "eigenvalue": lam,
                "eigenvector": vec,
                "S_dot_v": lhs,
                "lambda_dot_v": rhs,
                "max_error": max_error,
                "is_verified": bool(max_error < EIGEN_TOL),
            }
        )

    total_variance = sum(eigenvalues)
    if abs(total_variance) <= 1e-15:
        explained_variance_ratio = [0.0 for _ in eigenvalues]
    else:
        explained_variance_ratio = [lam / total_variance for lam in eigenvalues]

    if n_features >= 2:
        W: Matrix = []
        for i in range(n_features):
            W.append([eigenvectors[0][i], eigenvectors[1][i]])
    else:
        W = []
        for i in range(n_features):
            W.append([eigenvectors[0][i], 0.0])

    projected_2d = manual_matmul(centered_X, W)

    return {
        "mean_vector": mean_vector,
        "centered_X": centered_X,
        "covariance_matrix": covariance_matrix,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "eigen_verification": eigen_verification,
        "explained_variance_ratio": explained_variance_ratio,
        "projection_matrix": W,
        "projected_2d": projected_2d,
    }
