# qec-core

Core GF(2) linear algebra and foundational primitives for quantum error correction.

## Components (v0.1)

- **Rust crate `qec-gf2`** (zero external dependencies):
  - `bits`: word-level (`u64`) bit helpers
  - `BitVec`: owned bit-packed vector
  - `BitMat`: dense row-major bit-packed binary matrix (`rref`, `rank`, `kernel`, `reduce_in_place`, `zero_syndrome`, `solve_square`, `logical_basis`, `css_logicals`)
  - `SparseBinaryMatrix`: dual CSC/CSR sparse binary matrix
  - `ColumnEliminator`: column-at-a-time incremental Gaussian elimination (`Forward` LU and `Full` Gauss-Jordan)
- **Python package `qec_core.gf2`**:
  - Compiled Rust extension (`qec_core._core`) via PyO3/maturin with a 64-bit word-packed NumPy fallback.

## Development

```sh
# Rust tests & lints
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Python build, tests & lints
uv sync
uv run maturin develop --release
uv run pytest -q
uv run ruff check python tests
uv run pyright
```
