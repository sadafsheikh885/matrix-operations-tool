"""
matrix_ops.py
-------------
Core matrix operations using NumPy.
Supports: addition, subtraction, multiplication,
          transpose, and determinant calculation.
"""

import numpy as np


def load_matrix(prompt: str) -> np.ndarray:
    """Interactively prompt the user to enter a matrix row by row."""
    print(prompt)
    rows = []
    print("Enter each row as space-separated numbers. Press Enter twice when done.")
    while True:
        line = input(f"  Row {len(rows) + 1}: ").strip()
        if line == "":
            if len(rows) == 0:
                print("  [!] Please enter at least one row.")
                continue
            break
        try:
            row = list(map(float, line.split()))
            if rows and len(row) != len(rows[0]):
                print(f"  [!] Expected {len(rows[0])} value(s). Got {len(row)}. Try again.")
                continue
            rows.append(row)
        except ValueError:
            print("  [!] Invalid input. Use numbers separated by spaces.")
    return np.array(rows)


def display_matrix(matrix: np.ndarray, label: str = "Result") -> None:
    """Pretty-print a matrix with a label and bracket notation."""
    print(f"\n  ┌─ {label} ({'x'.join(map(str, matrix.shape))}) ─┐")
    for row in matrix:
        formatted = "  │  " + "  ".join(f"{v:8.4g}" for v in row) + "  │"
        print(formatted)
    print(f"  └{'─' * (len(formatted) - 4)}┘\n")


def add_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return element-wise sum A + B."""
    if A.shape != B.shape:
        raise ValueError(
            f"Shape mismatch: A is {A.shape}, B is {B.shape}. "
            "Addition requires identical dimensions."
        )
    return np.add(A, B)


def subtract_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return element-wise difference A - B."""
    if A.shape != B.shape:
        raise ValueError(
            f"Shape mismatch: A is {A.shape}, B is {B.shape}. "
            "Subtraction requires identical dimensions."
        )
    return np.subtract(A, B)


def multiply_matrices(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return matrix product A @ B."""
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"Shape mismatch: A is {A.shape}, B is {B.shape}. "
            "Columns of A must equal rows of B."
        )
    return np.matmul(A, B)


def transpose_matrix(M: np.ndarray) -> np.ndarray:
    """Return the transpose of M."""
    return M.T


def determinant(M: np.ndarray) -> float:
    """Return the determinant of a square matrix M."""
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(
            f"Determinant requires a square matrix. Got shape {M.shape}."
        )
    return float(np.linalg.det(M))
