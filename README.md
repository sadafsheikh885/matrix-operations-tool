# Matrix Operations Tool 🧮

A clean, interactive command-line application built with **Python** and **NumPy** that lets you perform common matrix operations with a structured, readable output format.

---

## Features

| Operation | Symbol | Description |
|-----------|--------|-------------|
| Addition | `A + B` | Element-wise sum of two matrices |
| Subtraction | `A - B` | Element-wise difference |
| Multiplication | `A × B` | Standard matrix product |
| Transpose | `Aᵀ / Bᵀ` | Flip rows and columns |
| Determinant | `det(A)` | Scalar value for square matrices |

---

## Project Structure

```
matrix-operations-tool/
│
├── main.py                  # Entry point — interactive CLI
├── requirements.txt         # Python dependencies
├── README.md
│
├── src/
│   ├── __init__.py
│   └── matrix_ops.py        # Core NumPy-powered operations
│
├── tests/
│   ├── __init__.py
│   └── test_matrix_ops.py   # Full pytest test suite
│
└── examples/
    └── demo.py              # Programmatic usage demo
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/matrix-operations-tool.git
cd matrix-operations-tool
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Interactive Mode

```bash
python main.py
```

You'll see a menu like this:

```
╔══════════════════════════════════════════════════════════╗
║          M A T R I X   O P E R A T I O N S             ║
║                  Tool  •  NumPy Powered                  ║
╚══════════════════════════════════════════════════════════╝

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
```

Enter matrix rows as space-separated numbers:

```
Enter Matrix A:
Enter each row as space-separated numbers. Press Enter twice when done.
  Row 1: 1 2 3
  Row 2: 4 5 6
  Row 3: 7 8 9
  Row 4:            ← blank line to finish
```

### Programmatic / Demo Mode

```bash
python examples/demo.py
```

---

## Example Output

```
  ┌─ A + B (3x3) ─┐
  │       10        10        10  │
  │       10        10        10  │
  │       10        10        10  │
  └────────────────────────────┘

  det(C) = 11
  Formula: (2 × 4) − (-1 × 3) = 11
```

---

## Running Tests

```bash
pytest tests/ -v
```

Sample output:

```
tests/test_matrix_ops.py::TestAddition::test_basic          PASSED
tests/test_matrix_ops.py::TestAddition::test_with_zeros     PASSED
tests/test_matrix_ops.py::TestSubtraction::test_basic       PASSED
tests/test_matrix_ops.py::TestMultiplication::test_identity PASSED
tests/test_matrix_ops.py::TestTranspose::test_double_transpose PASSED
tests/test_matrix_ops.py::TestDeterminant::test_2x2        PASSED
...
```

---

## Using as a Library

```python
import numpy as np
from src.matrix_ops import add_matrices, determinant, transpose_matrix

A = np.array([[1, 2], [3, 4]], dtype=float)
B = np.array([[5, 6], [7, 8]], dtype=float)

print(add_matrices(A, B))
# [[ 6.  8.]
#  [10. 12.]]

print(determinant(A))
# -2.0

print(transpose_matrix(A))
# [[1. 3.]
#  [2. 4.]]
```

---

## Requirements

- Python 3.8+
- NumPy ≥ 1.24
- pytest ≥ 7.0 (for running tests)

---

## License

MIT License — free to use, modify, and distribute.
