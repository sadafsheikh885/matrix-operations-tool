"""
examples/demo.py
----------------
Demonstrates all matrix operations programmatically
without the interactive prompt — great for understanding
the API or running in a Jupyter notebook.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.matrix_ops import (
    display_matrix,
    add_matrices,
    subtract_matrices,
    multiply_matrices,
    transpose_matrix,
    determinant,
)


def section(title: str) -> None:
    print("\n" + "═" * 52)
    print(f"  {title}")
    print("═" * 52)


# ── Define matrices ───────────────────────────────────
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]], dtype=float)

B = np.array([[9, 8, 7],
              [6, 5, 4],
              [3, 2, 1]], dtype=float)

C = np.array([[2, -1],
              [3,  4]], dtype=float)   # for determinant demo

D = np.array([[1, 2],
              [3, 4],
              [5, 6]], dtype=float)   # for transpose shape demo

section("Matrices A and B (3×3)")
display_matrix(A, "A")
display_matrix(B, "B")

# ── Addition ──────────────────────────────────────────
section("Addition  A + B")
display_matrix(add_matrices(A, B), "A + B")

# ── Subtraction ───────────────────────────────────────
section("Subtraction  A - B")
display_matrix(subtract_matrices(A, B), "A - B")

# ── Multiplication ────────────────────────────────────
section("Multiplication  A × B")
display_matrix(multiply_matrices(A, B), "A × B")

# ── Transpose ─────────────────────────────────────────
section("Transpose  Aᵀ  (3×3 → 3×3)")
display_matrix(transpose_matrix(A), "Aᵀ")

section("Transpose  Dᵀ  (3×2 → 2×3)")
display_matrix(D, "D (3×2)")
display_matrix(transpose_matrix(D), "Dᵀ (2×3)")

# ── Determinant ───────────────────────────────────────
section("Determinant  det(C)  where C is 2×2")
display_matrix(C, "C")
d = determinant(C)
print(f"  det(C) = {d:.6g}")
print(f"  Formula: ({C[0,0]} × {C[1,1]}) − ({C[0,1]} × {C[1,0]}) = {d:.4g}")

section("Determinant  det(A)  where A is 3×3")
display_matrix(A, "A")
print(f"  det(A) = {determinant(A):.6g}  (singular — rows are linearly dependent)")

print("\n" + "═" * 52)
print("  Demo complete.")
print("═" * 52 + "\n")
