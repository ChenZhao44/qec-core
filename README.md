# qec-core

Core GF(2) linear algebra and foundational primitives for quantum error correction.

## Components

- **Rust crate `qec-gf2`** (zero external dependencies, `#![forbid(unsafe_code)]`, MSRV 1.87):
  - `bits`: word-level (`u64`) bit helpers (`bits::words_for`, XOR, scans)
  - `BitVec`: owned bit-packed vector
  - `BitMat`: dense row-major bit-packed binary matrix (`rref`, `rank`, `kernel`, `reduce_in_place`, `zero_syndrome`, `solve_square`, `complement_basis`, `logical_basis`, `css_logicals`, `to_sparse`)
  - `SparseBinaryMatrix`: dual CSC/CSR sparse binary matrix (`to_bitmat`, `syndrome`, `mul_bitvec`, `rank`)
  - `ColumnEliminator`: column-at-a-time incremental Gaussian elimination (`Forward` LU and `Full` Gauss-Jordan)
- **Rust crate `qec-graph`** (depends only on `qec-gf2`, `#![forbid(unsafe_code)]`, MSRV 1.87):
  - `TannerGraph` trait, bidirectional CSR+CSC `SparseParityCheck`, compact `CyclicParityCheck`
  - Structural queries: `check_degrees`, `variable_degrees`, `degree_distribution`, `connected_components`, `induced_subgraph`, `count_four_cycles`, and exact bipartite `girth`
- **Python package `qec_core`**:
  - `qec_core.gf2`: compiled Rust extension (`qec_core._core`, `abi3-py310`, `numpy>=1.24`) with 64-bit little-endian NumPy fallback + `as_binary_csr` and `css_logicals_csr`.
  - `qec_core.graph`: `SparseParityCheck` and `CyclicParityCheck` backed by `qec-graph`.
  - `qec_core.symplectic`: binary symplectic inner product, Pauli string conversion, weights, and canonical stabilizer logical bases via symplectic Gram-Schmidt.
  - `qec_core.code`: `CSSCode`, `Sector`, and `StabilizerCode` (including Bierbrauer isometry reduction).
  - `qec_core.io`: `.npz` (CSR/dense), `.mtx` (MatrixMarket), `.cpm` (`CPM_CSS_V1`), `.alist`, `.txt`, `.npy` I/O and canonical SHA-256 fingerprints (`qecdist-css-v1`, `qec-core-stab-v1`).
  - `qec_core.dem`: Detector Error Model frontend (`DEMProblem`, `DEMReduction`, `flatten_dem`, `dem_to_matrices`, `combine_xor_probability`, `parity_probability`, `llr_weights`, `merge_duplicate_mechanisms`, `reduce_dem`, `fold_dem`, and syndrome/logical verification); Stim import uses the optional extra `qec-core[stim]`.

## Development

```sh
# Rust tests & lints
cargo fmt --all --check
cargo clippy -p qec-gf2 -p qec-graph --all-targets -- -D warnings
cargo test -p qec-gf2 -p qec-graph --release

# Python build, tests & lints
uv sync --no-install-project
PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings
uv run --no-sync maturin develop --release
uv run --no-sync ruff check python tests
uv run --no-sync ruff format --check python tests
uv run --no-sync pyright
uv run --no-sync pytest -q
```
