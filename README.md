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
  - Finite groups (`FiniteGroup`: compact `Abelian` and Light-validated Cayley `Table`, normal subgroups, quotients) and binary group-algebra matrices (`GroupAlgebraParityCheck`, `CyclicLift` via label propagation, and normal-subgroup quotients)
  - Structural queries: `check_degrees`, `variable_degrees`, `degree_distribution`, `connected_components`, `induced_subgraph`, `count_four_cycles`, and exact bipartite `girth`
- **Python package `qec_core`**:
  - `qec_core.gf2`: compiled Rust extension (`qec_core._core`, `abi3-py310`, `numpy>=1.24`) with 64-bit little-endian NumPy fallback + `as_binary_csr` and `css_logicals_csr`.
  - `qec_core.graph`: `SparseParityCheck`, `CyclicParityCheck`, `FiniteGroup`, `GroupAlgebraParityCheck`, and `CyclicLift` backed by `qec-graph`.
  - `qec_core.symplectic`: binary symplectic inner product, Pauli string conversion, weights, and canonical stabilizer logical bases via symplectic Gram-Schmidt.
  - `qec_core.algebra`: group actions, `ActionParityCheck`, and `CSSAlgebra` with verified block systems (`Quotient`, `is_block_system`). Use `CSSCode.from_algebra(alg)` to retain structure through duality and NPZ round trips. Custom actions reload as explicit permutations.
  - `qec_core.code`: `CSSCode`, `Sector`, and `StabilizerCode` (including Bierbrauer isometry reduction).
  - `qec_core.io`: `.npz` (CSR/dense), `.mtx` (MatrixMarket), `.cpm` (`CPM_CSS_V1`), `.alist`, `.txt`, `.npy` I/O and canonical SHA-256 fingerprints (`qecdist-css-v1`, `qec-core-stab-v1`).
  - `qec_core.dem`: Detector Error Model frontend (`DEMProblem`, `DEMReduction`, `flatten_dem`, `dem_to_matrices`, `combine_xor_probability`, `parity_probability`, `llr_weights`, `merge_duplicate_mechanisms`, `reduce_dem`, `fold_dem`, and syndrome/logical verification); Stim import uses the optional extra `qec-core[stim]`.

## Group-Algebra Conventions

| Concept | Convention | Notes |
|---|---|---|
| `FiniteGroup.abelian([m_0, ..., m_{r-1}])` | Row-major (`sum c_k * stride_k`), identity `0` | Matches `np.kron`; over abelian groups `R(g) = L(g)` as matrices. |
| Left action `L(g)` (`side="L"`) | `M[g * c, c] = 1` | Homomorphism: `L(a) L(b) = L(a b)`, `L(g)^T = L(g^{-1})`. Matches `qec-codes.two_block_group_algebra`. |
| Right action `R(g)` (`side="R"`) | `M[c * g, c] = 1` | Anti-homomorphism: `R(a) R(b) = R(b a)`, `L(a) R(b) = R(b) L(a)`, `R(g)^T = R(g^{-1})`. |
| `transpose()` / `two_block(G, a, b)` | `a -> a* = sum g^{-1}` (side preserved) | `Hx = [L(a) \| R(b)]`, `Hz = [R(b*) \| L(a*)]`, `Hx @ Hz.T == 0 (mod 2)`. |
| `CyclicParityCheck` shift `s` | `M[r, (r + s) % n] = 1` | Over `FiniteGroup.cyclic(n)`, `L(g)` corresponds to shift `(-g) % n`. |
| `bivariate_bicycle(l, m, a, b)` | `S[i, (i + 1) % n] = 1` | Monomial `x^p y^q` equals `L((-p, -q))` over `FiniteGroup.abelian([l, m])` (row-major `p * m + q`). |
| `CyclicLift` (`cosets="left"` / `"right"`) | Gather (`H_lifted = H[np.ix_(check_perm, variable_perm)]`) | `"left"` orders cosets `t * u^k`; `"right"` orders `w^k * t`. `syndrome_lifted = syndrome[check_perm]`; `e_orig[variable_perm] = e_lifted`. |

`CSSAlgebra.to_cyclic()` returns X and Z lifts sharing a variable gather into
`alg.matrices()`. Pass a finite-group element for Rust label propagation or a
commuting permutation with equal-length cycles. Automatic search checks the
centralizer for transitive terms, cyclic translations for disconnected terms,
and Rust labels for finite groups of order at most 4096.

`FiniteGroup.from_permutations(perms)` builds a bounded table group.
`materialize_finite_group(action, generators)` also returns the stabilizer of
zero and a lookup keyed by `np.intp` permutation bytes. Transitive actions
retain their point order on cosets. Above the order limit the helper returns
`None` and the constructor raises `MemoryError`.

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
