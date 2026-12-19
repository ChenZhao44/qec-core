# qec-core

Core GF(2) linear algebra and foundational primitives for quantum error correction.

## Components (v0.1)

- **Rust crate `qec-gf2`** (zero external dependencies, `#![forbid(unsafe_code)]`, MSRV 1.87):
  - `bits`: word-level (`u64`) bit helpers (`bits::words_for`, XOR, scans)
  - `BitVec`: owned bit-packed vector
  - `BitMat`: dense row-major bit-packed binary matrix (`rref`, `rank`, `kernel`, `reduce_in_place`, `zero_syndrome`, `solve_square`, `complement_basis`, `logical_basis`, `css_logicals`, `to_sparse`)
  - `SparseBinaryMatrix`: dual CSC/CSR sparse binary matrix (`to_bitmat`, `syndrome`, `mul_bitvec`, `rank`)
  - `ColumnEliminator`: column-at-a-time incremental Gaussian elimination (`Forward` LU and `Full` Gauss-Jordan)
- **Python package `qec_core.gf2`**:
  - Compiled Rust extension (`qec_core._core`) via PyO3/maturin (`abi3-py310`, `numpy>=1.24`) with a 64-bit little-endian word-packed NumPy fallback.

## Development

```sh
# Rust tests & lints
cargo fmt --all --check
cargo clippy -p qec-gf2 --all-targets -- -D warnings
cargo test -p qec-gf2 --release

# Python build, tests & lints
uv sync --no-install-project
PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings
uv run --no-sync maturin develop --release
uv run --no-sync ruff check python tests
uv run --no-sync ruff format --check python tests
uv run --no-sync pyright
uv run --no-sync pytest -q
```
