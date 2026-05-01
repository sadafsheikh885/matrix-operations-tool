"""
tests/test_matrix_ops.py
------------------------
Unit tests for the Matrix Operations Tool.

Run with:
    pytest tests/
"""

import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.matrix_ops import (
    add_matrices,
    subtract_matrices,
    multiply_matrices,
    transpose_matrix,
    determinant,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def square_2x2():
    return np.array([[1, 2], [3, 4]], dtype=float)

@pytest.fixture
def square_3x3():
    return np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)

@pytest.fixture
def identity_2x2():
    return np.eye(2)

@pytest.fixture
def mat_2x3():
    return np.array([[1, 2, 3], [4, 5, 6]], dtype=float)

@pytest.fixture
def mat_3x2():
    return np.array([[1, 2], [3, 4], [5, 6]], dtype=float)


# ─── Addition ────────────────────────────────────────────────────────────────

class TestAddition:
    def test_basic(self, square_2x2):
        result = add_matrices(square_2x2, square_2x2)
        expected = np.array([[2, 4], [6, 8]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_with_zeros(self, square_2x2):
        zeros = np.zeros((2, 2))
        np.testing.assert_array_almost_equal(add_matrices(square_2x2, zeros), square_2x2)

    def test_shape_mismatch(self, square_2x2, square_3x3):
        with pytest.raises(ValueError, match="Shape mismatch"):
            add_matrices(square_2x2, square_3x3)

    def test_non_square(self, mat_2x3):
        B = np.ones((2, 3))
        result = add_matrices(mat_2x3, B)
        expected = mat_2x3 + 1
        np.testing.assert_array_almost_equal(result, expected)


# ─── Subtraction ─────────────────────────────────────────────────────────────

class TestSubtraction:
    def test_basic(self, square_2x2):
        result = subtract_matrices(square_2x2, square_2x2)
        np.testing.assert_array_almost_equal(result, np.zeros((2, 2)))

    def test_negative_result(self, square_2x2):
        B = np.array([[5, 6], [7, 8]], dtype=float)
        result = subtract_matrices(square_2x2, B)
        expected = np.array([[-4, -4], [-4, -4]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_shape_mismatch(self, square_2x2, mat_2x3):
        with pytest.raises(ValueError, match="Shape mismatch"):
            subtract_matrices(square_2x2, mat_2x3)


# ─── Multiplication ──────────────────────────────────────────────────────────

class TestMultiplication:
    def test_identity(self, square_2x2, identity_2x2):
        result = multiply_matrices(square_2x2, identity_2x2)
        np.testing.assert_array_almost_equal(result, square_2x2)

    def test_2x3_times_3x2(self, mat_2x3, mat_3x2):
        result = multiply_matrices(mat_2x3, mat_3x2)
        expected = mat_2x3 @ mat_3x2
        np.testing.assert_array_almost_equal(result, expected)
        assert result.shape == (2, 2)

    def test_incompatible_shapes(self, square_2x2, square_3x3):
        with pytest.raises(ValueError, match="Columns of A must equal rows of B"):
            multiply_matrices(square_2x2, square_3x3)

    def test_result_shape(self, mat_2x3, mat_3x2):
        result = multiply_matrices(mat_2x3, mat_3x2)
        assert result.shape == (2, 2)


# ─── Transpose ───────────────────────────────────────────────────────────────

class TestTranspose:
    def test_square(self, square_2x2):
        result = transpose_matrix(square_2x2)
        expected = np.array([[1, 3], [2, 4]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_non_square(self, mat_2x3):
        result = transpose_matrix(mat_2x3)
        assert result.shape == (3, 2)
        np.testing.assert_array_almost_equal(result, mat_2x3.T)

    def test_double_transpose(self, square_3x3):
        result = transpose_matrix(transpose_matrix(square_3x3))
        np.testing.assert_array_almost_equal(result, square_3x3)

    def test_identity_unchanged(self, identity_2x2):
        np.testing.assert_array_almost_equal(
            transpose_matrix(identity_2x2), identity_2x2
        )


# ─── Determinant ─────────────────────────────────────────────────────────────

class TestDeterminant:
    def test_1x1(self):
        M = np.array([[7.0]])
        assert determinant(M) == pytest.approx(7.0)

    def test_2x2(self, square_2x2):
        # det([[1,2],[3,4]]) = 1*4 - 2*3 = -2
        assert determinant(square_2x2) == pytest.approx(-2.0)

    def test_identity(self, identity_2x2):
        assert determinant(identity_2x2) == pytest.approx(1.0)

    def test_singular(self):
        M = np.array([[1, 2], [2, 4]], dtype=float)
        assert determinant(M) == pytest.approx(0.0, abs=1e-10)

    def test_3x3(self, square_3x3):
        # This matrix is singular (det = 0)
        assert determinant(square_3x3) == pytest.approx(0.0, abs=1e-9)

    def test_non_square_raises(self, mat_2x3):
        with pytest.raises(ValueError, match="square matrix"):
            determinant(mat_2x3)

    def test_known_3x3(self):
        M = np.array([[2, 1, 3], [1, 4, 2], [3, 2, 5]], dtype=float)
        expected = np.linalg.det(M)
        assert determinant(M) == pytest.approx(expected)
