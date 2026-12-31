from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import matrix_math as mm  # noqa: E402

PASSED = 0
FAILED = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        suffix = f" | {detail}" if detail else ""
        print(f"PASS: {name}{suffix}")
    else:
        FAILED += 1
        suffix = f" | {detail}" if detail else ""
        print(f"FAIL: {name}{suffix}")


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) <= tol


def matrices_close(A, B, tol: float = 1e-9) -> bool:
    if len(A) != len(B):
        return False
    for i in range(len(A)):
        if len(A[i]) != len(B[i]):
            return False
        for j in range(len(A[i])):
            if not close(A[i][j], B[i][j], tol):
                return False
    return True


def vectors_close(a, b, tol: float = 1e-9) -> bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if not close(a[i], b[i], tol):
            return False
    return True


def read_csv_numeric(path: Path) -> list[list[float]]:
    data: list[list[float]] = []
    columns = ["Tugas", "Kuis", "UTS", "UAS"]

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append([float(row[col]) for col in columns])

    return data


def scenario_1_normal() -> None:
    print("\n=== Skenario 1: Kasus Normal — Validasi Manual ===")

    A = [[1.0, 2.0], [3.0, 4.0]]
    B = [[5.0, 6.0], [7.0, 8.0]]
    expected = [[19.0, 22.0], [43.0, 50.0]]

    result = mm.manual_matmul(A, B)
    check(
        "manual_matmul 2x2",
        matrices_close(result, expected),
        f"hasil={result}",
    )

    det2 = mm.manual_determinant([[1.0, 2.0], [3.0, 4.0]])
    check(
        "manual_determinant 2x2",
        close(det2["det"], -2.0) and not det2["is_singular"],
        f"det={det2['det']}",
    )

    mat4 = [
        [2.0, 0.0, 0.0, 0.0],
        [1.0, 3.0, 0.0, 0.0],
        [4.0, 5.0, 6.0, 0.0],
        [7.0, 8.0, 9.0, 10.0],
    ]
    det4 = mm.manual_determinant(mat4)
    check(
        "manual_determinant 4x4",
        close(det4["det"], 360.0) and not det4["is_singular"],
        f"det={det4['det']}",
    )

    A_spl = [
        [2.0, 1.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0],
        [0.0, 1.0, 2.0, 1.0],
        [0.0, 0.0, 1.0, 2.0],
    ]
    w_true = [0.2, 0.2, 0.3, 0.3]

    b_matrix = mm.manual_matmul(A_spl, [[w] for w in w_true])
    b = [row[0] for row in b_matrix]

    spl = mm.solve_spl_weights(A_spl, b)

    check(
        "solve_spl_weights status solusi tunggal",
        spl["status"] == "Solusi Tunggal",
        f"status={spl['status']}",
    )
    check(
        "solve_spl_weights bobot sesuai",
        spl["weights"] is not None
        and vectors_close(spl["weights"], w_true, tol=1e-8),
        f"weights={spl['weights']}",
    )
    check(
        "solve_spl_weights validitas bobot akademis",
        spl["is_valid_academic_weight"] is True
        and spl["sum_weights"] is not None
        and close(spl["sum_weights"], 1.0, tol=1e-6),
        f"sum_weights={spl['sum_weights']}",
    )
    check(
        "solve_spl_weights det_A tidak nol",
        close(spl["det_A"], 5.0, tol=1e-9),
        f"det_A={spl['det_A']}",
    )


def scenario_2_singular() -> None:
    print("\n=== Skenario 2: Kasus Batas — Singular det = 0 ===")

    A_singular = [
        [1.0, 2.0, 3.0, 4.0],
        [1.0, 2.0, 3.0, 4.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 0.0],
    ]
    b = [1.0, 2.0, 0.0, 0.0]

    try:
        result = mm.solve_spl_weights(A_singular, b)
        status_valid = result["status"] in (
            "Tidak Ada Solusi",
            "Solusi Tak Hingga Banyak",
        )
        check(
            "solve_spl_weights singular tidak crash",
            status_valid,
            f"status={result['status']}",
        )
        check(
            "solve_spl_weights singular det_A = 0",
            close(result["det_A"], 0.0, tol=1e-9),
            f"det_A={result['det_A']}",
        )
    except Exception as exc:
        check(
            "solve_spl_weights singular tidak crash",
            False,
            f"exception={exc}",
        )


def scenario_3_pca_eigen() -> None:
    print("\n=== Skenario 3: Uji PCA & Verifikasi Eigen ===")

    csv_path = ROOT / "data" / "nilai_mahasiswa.csv"

    try:
        X = read_csv_numeric(csv_path)
    except Exception as exc:
        check("Membaca data/nilai_mahasiswa.csv", False, f"exception={exc}")
        return

    check(
        "Data CSV terbaca",
        len(X) > 0 and all(len(row) == 4 for row in X),
        f"jumlah_baris={len(X)}",
    )

    try:
        pca = mm.compute_pca_and_eigen(X)
    except Exception as exc:
        check("compute_pca_and_eigen berjalan", False, f"exception={exc}")
        return

    check(
        "Jumlah eigenvalue = 4",
        len(pca["eigenvalues"]) == 4,
        f"eigenvalues={pca['eigenvalues']}",
    )

    check(
        "Jumlah eigenvector = 4",
        len(pca["eigenvectors"]) == 4,
        f"jumlah={len(pca['eigenvectors'])}",
    )

    verifications = pca["eigen_verification"]
    all_verified = True
    max_error_all = 0.0

    for i, item in enumerate(verifications):
        err = item["max_error"]
        if err > max_error_all:
            max_error_all = err
        if not (item["is_verified"] and err < 1e-6):
            all_verified = False
        check(
            f"Verifikasi eigen {i + 1}: S*v ≈ lambda*v",
            item["is_verified"] and err < 1e-6,
            f"max_error={err:.3e}",
        )

    check(
        "Semua verifikasi eigen lulus",
        all_verified and max_error_all < 1e-6,
        f"max_error_semua={max_error_all:.3e}",
    )

    ratio_sum = sum(pca["explained_variance_ratio"])
    check(
        "Total explained_variance_ratio ≈ 1",
        close(ratio_sum, 1.0, tol=1e-6),
        f"sum={ratio_sum}",
    )

    projected = pca["projected_2d"]
    check(
        "Proyeksi 2D memiliki m baris dan 2 kolom",
        len(projected) == len(X) and all(len(row) == 2 for row in projected),
        f"ukuran={len(projected)}x{len(projected[0]) if projected else 0}",
    )


def main() -> None:
    scenario_1_normal()
    scenario_2_singular()
    scenario_3_pca_eigen()

    print("\n=== Ringkasan ===")
    print(f"PASSED: {PASSED}")
    print(f"FAILED: {FAILED}")

    if FAILED > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
