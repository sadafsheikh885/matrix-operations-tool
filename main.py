"""
main.py
-------
Interactive command-line interface for the Matrix Operations Tool.

Usage:
    python main.py

Supported operations:
    1. Addition        (A + B)
    2. Subtraction     (A - B)
    3. Multiplication  (A × B)
    4. Transpose       (Aᵀ or Bᵀ)
    5. Determinant     (det(A) or det(B))
"""

import sys
import os

# Allow running from project root or src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
from src.matrix_ops import (
    load_matrix,
    display_matrix,
    add_matrices,
    subtract_matrices,
    multiply_matrices,
    transpose_matrix,
    determinant,
)

BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║          M A T R I X   O P E R A T I O N S             ║
║                  Tool  •  NumPy Powered                  ║
╚══════════════════════════════════════════════════════════╝
"""

MENU = """
  Operations:
  ───────────────────────────────
  [1]  A + B       (Addition)
  [2]  A - B       (Subtraction)
  [3]  A × B       (Multiplication)
  [4]  Aᵀ          (Transpose of A)
  [5]  Bᵀ          (Transpose of B)
  [6]  det(A)      (Determinant of A)
  [7]  det(B)      (Determinant of B)
  [8]  View A / B  (Show current matrices)
  [9]  New matrices (Reset input)
  [0]  Exit
  ───────────────────────────────
"""

NEEDS_BOTH = {"1", "2", "3"}
NEEDS_A    = {"4", "6"}
NEEDS_B    = {"5", "7"}
SINGLE_A   = {"4", "6", "8-a"}
SINGLE_B   = {"5", "7"}


def separator(char="─", width=58) -> None:
    print("\n  " + char * width + "\n")


def get_matrices(choice: str, A: np.ndarray, B: np.ndarray):
    """Return (A, B) — loading whichever are needed / missing."""
    need_a = choice in NEEDS_BOTH or choice in NEEDS_A
    need_b = choice in NEEDS_BOTH or choice in NEEDS_B

    if need_a and A is None:
        A = load_matrix("\n  Enter Matrix A:")
        display_matrix(A, "Matrix A")
    if need_b and B is None:
        B = load_matrix("\n  Enter Matrix B:")
        display_matrix(B, "Matrix B")
    return A, B


def run() -> None:
    print(BANNER)
    A: np.ndarray = None
    B: np.ndarray = None

    while True:
        print(MENU)
        choice = input("  Choose an operation: ").strip()

        if choice == "0":
            print("\n  Goodbye!\n")
            break

        # ── Load new matrices ───────────────────────────────────────
        elif choice == "9":
            A, B = None, None
            print("\n  Matrices cleared. Enter new ones on next operation.\n")

        # ── Show current matrices ───────────────────────────────────
        elif choice == "8":
            if A is not None:
                display_matrix(A, "Matrix A")
            else:
                print("\n  Matrix A not yet entered.\n")
            if B is not None:
                display_matrix(B, "Matrix B")
            else:
                print("\n  Matrix B not yet entered.\n")

        # ── Operations ──────────────────────────────────────────────
        elif choice in {"1", "2", "3", "4", "5", "6", "7"}:
            try:
                A, B = get_matrices(choice, A, B)

                separator()

                if choice == "1":
                    result = add_matrices(A, B)
                    display_matrix(A, "Matrix A")
                    display_matrix(B, "Matrix B")
                    display_matrix(result, "A + B")

                elif choice == "2":
                    result = subtract_matrices(A, B)
                    display_matrix(A, "Matrix A")
                    display_matrix(B, "Matrix B")
                    display_matrix(result, "A - B")

                elif choice == "3":
                    result = multiply_matrices(A, B)
                    display_matrix(A, "Matrix A")
                    display_matrix(B, "Matrix B")
                    display_matrix(result, "A × B")

                elif choice == "4":
                    result = transpose_matrix(A)
                    display_matrix(A, "Matrix A (original)")
                    display_matrix(result, "Aᵀ (transposed)")

                elif choice == "5":
                    result = transpose_matrix(B)
                    display_matrix(B, "Matrix B (original)")
                    display_matrix(result, "Bᵀ (transposed)")

                elif choice == "6":
                    d = determinant(A)
                    display_matrix(A, "Matrix A")
                    print(f"  det(A)  =  {d:.6g}\n")

                elif choice == "7":
                    d = determinant(B)
                    display_matrix(B, "Matrix B")
                    print(f"  det(B)  =  {d:.6g}\n")

            except ValueError as e:
                print(f"\n  [Error] {e}\n")

        else:
            print("\n  [!] Invalid choice. Please enter a number from the menu.\n")


if __name__ == "__main__":
    run()
