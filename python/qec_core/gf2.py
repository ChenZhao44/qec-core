"""GF(2) linear algebra over binary matrices.

Uses the compiled Rust bit-packed kernels (``qec_core._core``) by default,
with a 64-bit word-packed NumPy fallback used when ``_core`` is unavailable
or disabled in tests.

Input convention:
    Inputs must have boolean, integer, or exact finite integral float dtype
    (or an object array of exact Python bool/int/integral-float values).
    Complex arrays, NaN, inf, out-of-range floats (``|x| > 2**53``), and
    non-integral values raise ``ValueError``. Integer values are reduced
    modulo 2 via their least significant bit (``x & 1``).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

try:
    from . import _core
except ImportError:  # pragma: no cover - fallback when extension is unavailable
    _core = None

__all__ = [
    "as_binary_csr",
    "as_binary_dense",
    "css_logicals",
    "css_logicals_csr",
    "in_rowspace",
    "in_rowspace_batch",
    "kernel",
    "logical_basis",
    "rank",
    "reduce",
    "reduce_batch",
    "rref",
    "solve_square",
    "zero_syndrome",
]


_MAX_EXACT_FLOAT_INT = float(1 << 53)


def _to_binary_array(arr: NDArray[Any]) -> NDArray[np.uint8]:
    if np.issubdtype(arr.dtype, np.bool_):
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        out = np.array(arr, dtype=np.uint8, order="C", copy=True)
        out &= 1
        return out
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        farr = arr if arr.dtype.itemsize > 8 else np.asarray(arr, dtype=np.float64)
        limit = np.asarray(_MAX_EXACT_FLOAT_INT, dtype=farr.dtype)
        if not np.all(np.isfinite(farr)):
            raise ValueError("Binary input contains non-finite (NaN or inf) float values")
        if np.any(np.abs(farr) > limit) or not np.all(np.trunc(farr) == farr):
            raise ValueError("Binary float input must contain exact finite integers within +-2**53")
        return np.ascontiguousarray((farr.astype(np.int64) & 1).astype(np.uint8, copy=False))
    if arr.dtype == object:
        if arr.size == 0:
            return np.zeros(arr.shape, dtype=np.uint8)
        out = np.empty(arr.size, dtype=np.uint8)
        for i, val in enumerate(arr.flat):
            if isinstance(val, (bool, np.bool_)):
                out[i] = int(val)
            elif isinstance(val, (int, np.integer)):
                out[i] = int(val) & 1
            elif isinstance(val, (float, np.floating)):
                fv = float(val)
                if not math.isfinite(fv) or abs(fv) > _MAX_EXACT_FLOAT_INT or not fv.is_integer():
                    raise ValueError(f"Non-integral or non-finite value {val!r} in binary input")
                out[i] = int(fv) & 1
            else:
                raise ValueError(
                    f"Expected boolean, integer, or exact integral float element, got {type(val).__name__}"
                )
        return out.reshape(arr.shape)
    raise ValueError(
        f"Expected boolean, integer, or exact integral float input, got dtype {arr.dtype}"
    )


def as_binary_dense(mat: Any) -> NDArray[np.uint8]:
    """Convert a 2D dense array or sparse matrix to a contiguous uint8 0/1 array.

    Duplicate entries in sparse inputs (including ``bool`` sparse matrices) cancel
    modulo 2 rather than saturating via logical OR.
    """
    if sp.issparse(mat):
        csr = as_binary_csr(mat)
        return np.ascontiguousarray(csr.toarray(), dtype=np.uint8)
    if hasattr(mat, "toarray"):
        arr = np.asarray(mat.toarray())
    else:
        arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    return _to_binary_array(arr)


def _as_binary_dense_readonly(mat: Any) -> NDArray[np.uint8]:
    """Zero-copy C-contiguous uint8 view for Rust kernels (which reduce mod 2 via `b & 1`)."""
    if (
        isinstance(mat, np.ndarray)
        and mat.ndim == 2
        and mat.dtype == np.uint8
        and mat.flags.c_contiguous
    ):
        return mat
    return as_binary_dense(mat)


def _as_binary_1d_readonly(vec: Any) -> NDArray[np.uint8]:
    if (
        isinstance(vec, np.ndarray)
        and vec.ndim == 1
        and vec.dtype == np.uint8
        and vec.flags.c_contiguous
    ):
        return vec
    return _as_binary_1d(vec)


def _as_binary_2d_batch_readonly(vecs: Any) -> NDArray[np.uint8]:
    if isinstance(vecs, np.ndarray) and vecs.dtype == np.uint8 and vecs.flags.c_contiguous:
        if vecs.ndim == 2:
            return vecs
        if vecs.ndim == 1:
            return vecs[np.newaxis, :]
    return _as_binary_2d_batch(vecs)


def _normalize_rref_rows_readonly(rref_rows: Any, ncols: int) -> NDArray[np.uint8]:
    if (
        isinstance(rref_rows, np.ndarray)
        and rref_rows.ndim == 2
        and rref_rows.dtype == np.uint8
        and rref_rows.flags.c_contiguous
    ):
        return rref_rows
    return _normalize_rref_rows(rref_rows, ncols)


def as_binary_csr(mat: Any) -> sp.csr_matrix:
    """Convert a 2D dense array or sparse matrix to canonical binary CSR (uint8, explicit 1s).

    Duplicate entries in sparse inputs (including ``bool`` sparse matrices) cancel
    modulo 2 rather than saturating via logical OR.
    """
    if sp.issparse(mat):
        if (
            type(mat) is sp.csr_matrix
            and mat.ndim == 2
            and mat.dtype == np.uint8
            and mat.has_canonical_format
            and mat.has_sorted_indices
        ):
            shape = mat.shape
            assert shape is not None and len(shape) == 2
            nrows, ncols = int(shape[0]), int(shape[1])
            indptr = mat.indptr
            indices = mat.indices
            data = mat.data
            if (
                indptr.ndim == 1
                and indptr.shape[0] == nrows + 1
                and np.issubdtype(indptr.dtype, np.integer)
                and np.issubdtype(indices.dtype, np.integer)
                and int(indptr[0]) == 0
                and bool(np.all(indptr[1:] >= indptr[:-1]))
            ):
                nnz = int(indptr[-1])
                if data.shape[0] == nnz and indices.shape[0] == nnz:
                    if nnz == 0:
                        out = sp.csr_matrix((nrows, ncols), dtype=np.uint8)
                        out.has_sorted_indices = True
                        out.has_canonical_format = True
                        return out
                    if (
                        int(indices.min()) >= 0
                        and int(indices.max()) < ncols
                        and bool(np.all(data == 1))
                    ):
                        strict_rows = True
                        if nnz > 1:
                            # Re-verify strict ascending order per row so stale
                            # has_canonical_format flags after manual mutation cannot pass.
                            non_inc = indices[1:] <= indices[:-1]
                            if bool(np.any(non_inc)):
                                is_row_start = np.zeros(nnz + 1, dtype=bool)
                                is_row_start[indptr[1:-1]] = True
                                strict_rows = not bool(np.any(non_inc & ~is_row_start[1:nnz]))
                        if strict_rows:
                            out = mat.copy()
                            out.has_sorted_indices = True
                            out.has_canonical_format = True
                            return out
        coo = mat.tocoo(copy=True)
        if coo.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {coo.shape}")
        # Validate dtype and entries before handling empty/duplicate cancellation
        # so empty complex sparse matrices are rejected consistently with dense inputs,
        # and widen to int64 before CSR conversion sums duplicates so bool (logical OR)
        # or uint8 (overflow at 256) never corrupt GF(2) parity.
        vals = _to_binary_array(np.asarray(coo.data)).astype(np.int64)
        if coo.nnz == 0:
            return sp.csr_matrix(coo.shape, dtype=np.uint8)
        csr = sp.csr_matrix((vals, (coo.row, coo.col)), shape=coo.shape, dtype=np.int64)
        csr.sum_duplicates()
        csr.data = (np.asarray(csr.data, dtype=np.int64) & 1).astype(np.uint8)
        csr.eliminate_zeros()
        csr.sort_indices()
        return csr
    arr = as_binary_dense(mat)
    csr = sp.csr_matrix(arr, dtype=np.uint8)
    csr.eliminate_zeros()
    csr.sort_indices()
    return csr


def _as_binary_1d(vec: Any) -> NDArray[np.uint8]:
    arr = np.asarray(vec)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {arr.shape}")
    return _to_binary_array(arr)


def _as_binary_2d_batch(vecs: Any) -> NDArray[np.uint8]:
    """Convert a 1D vector, 2D dense array, or sparse matrix to a 2D binary array."""
    if hasattr(vecs, "toarray"):
        return as_binary_dense(vecs)
    arr = np.asarray(vecs)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    return as_binary_dense(arr)


def _normalize_rref_rows(rref_rows: Any, ncols: int) -> NDArray[np.uint8]:
    if hasattr(rref_rows, "toarray"):
        return as_binary_dense(rref_rows)
    if isinstance(rref_rows, np.ndarray) and rref_rows.ndim == 2:
        return as_binary_dense(rref_rows)
    if len(rref_rows) == 0:
        return np.zeros((0, ncols), dtype=np.uint8)
    return as_binary_dense(np.asarray(rref_rows))


def _normalize_pivots(pivot_cols: Sequence[int], ncols: int) -> list[int]:
    pivots: list[int] = []
    for p in pivot_cols:
        if isinstance(p, (bool, np.bool_)):
            raise ValueError(f"pivot column must be an integer, got {type(p).__name__}")
        try:
            idx = operator.index(p)
        except TypeError as exc:
            raise ValueError(f"pivot column must be an integer, got {type(p).__name__}") from exc
        if idx < 0 or idx >= ncols:
            raise ValueError("pivot column out of range")
        pivots.append(idx)
    return pivots


def _pack_rows(mat: NDArray[np.uint8]) -> NDArray[np.uint64]:
    """Pack an (m, n) binary array into (m, ceil(n/64)) little-endian uint64 bit-words."""
    m, n = mat.shape
    if m == 0 or n == 0:
        return np.zeros((m, (n + 63) // 64), dtype=np.dtype("<u8"))
    pad = (-n) % 64
    padded = np.pad(mat, ((0, 0), (0, pad)), mode="constant") if pad else mat
    bits = np.packbits(padded.reshape(m, -1, 8), axis=-1, bitorder="little").reshape(m, -1)
    return np.ascontiguousarray(bits).view(np.dtype("<u8"))


def _unpack_rows(words: NDArray[np.uint64], n: int) -> NDArray[np.uint8]:
    """Unpack (m, ceil(n/64)) little-endian uint64 bit-words back into (m, n) uint8."""
    m = words.shape[0]
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.uint8)
    raw = np.ascontiguousarray(words, dtype=np.dtype("<u8")).view(np.uint8)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :n].copy()


def _rref_py(mat: Any) -> tuple[NDArray[np.uint8], list[int]]:
    dense = as_binary_dense(mat)
    m, n = dense.shape
    if m == 0 or n == 0:
        return np.zeros((0, n), dtype=np.uint8), []
    words = _pack_rows(dense)
    pivots: list[int] = []
    row = 0
    for col in range(n):
        word = col >> 6
        mask = np.uint64(1) << np.uint64(col & 63)
        nz = np.flatnonzero(words[row:, word] & mask)
        if nz.size == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            words[[row, piv]] = words[[piv, row]]
        has_bit = (words[:, word] & mask) != 0
        has_bit[row] = False
        if np.any(has_bit):
            words[has_bit] ^= words[row]
        pivots.append(col)
        row += 1
        if row == m:
            break
    return _unpack_rows(words[:row], n), pivots


def _kernel_py(mat: Any) -> NDArray[np.uint8]:
    dense = as_binary_dense(mat)
    _, n = dense.shape
    reduced, pivots = _rref_py(dense)
    piv_set = set(pivots)
    free = [c for c in range(n) if c not in piv_set]
    if not free:
        return np.zeros((0, n), dtype=np.uint8)
    ker = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        ker[i, f] = 1
        if pivots:
            ker[i, pivots] = reduced[:, f]
    return ker


def _reduce_vec_py(
    v: NDArray[np.uint8],
    rref_rows: NDArray[np.uint8],
    pivots: list[int],
) -> NDArray[np.uint8]:
    if len(pivots) > rref_rows.shape[0]:
        raise ValueError("more pivots than RREF rows")
    if rref_rows.shape[1] != v.shape[0]:
        raise ValueError("column count mismatch")
    residual = v.copy()
    for i, pc in enumerate(pivots):
        if residual[pc]:
            residual ^= rref_rows[i]
    return residual


def _solve_square_py(a_mat: NDArray[np.uint8], b_mat: NDArray[np.uint8]) -> NDArray[np.uint8]:
    n = a_mat.shape[0]
    if a_mat.shape != (n, n) or b_mat.shape[0] != n:
        raise ValueError(f"incompatible shapes for solve_square: A={a_mat.shape}, B={b_mat.shape}")
    if n == 0:
        return np.zeros((0, b_mat.shape[1]), dtype=np.uint8)
    aug = np.concatenate([a_mat, b_mat], axis=1)
    reduced, pivots = _rref_py(aug)
    if len(pivots) < n or pivots[n - 1] != n - 1:
        raise ValueError("matrix is singular over GF(2)")
    return reduced[:n, n:].copy()


def _logical_basis_py(h_check: NDArray[np.uint8], h_stab: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if h_check.shape[1] != h_stab.shape[1]:
        raise ValueError(f"column count mismatch: {h_check.shape[1]} != {h_stab.shape[1]}")
    if np.any((h_check.astype(np.int64) @ h_stab.astype(np.int64).T) % 2):
        raise ValueError(
            "H_check and H_stab are not orthogonal over GF(2): H_check @ H_stab^T != 0"
        )
    n = h_check.shape[1]
    ker = _kernel_py(h_check)
    if ker.shape[0] == 0:
        return np.zeros((0, n), dtype=np.uint8)
    stab_rref, stab_pivots = _rref_py(h_stab)
    if stab_pivots:
        reduced = np.array([_reduce_vec_py(v, stab_rref, stab_pivots) for v in ker], dtype=np.uint8)
    else:
        reduced = ker
    basis, _ = _rref_py(reduced)
    return basis


def _css_logicals_py(
    hx: NDArray[np.uint8], hz: NDArray[np.uint8]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    if hx.shape[1] != hz.shape[1]:
        raise ValueError(f"Hx and Hz column counts differ: {hx.shape[1]} != {hz.shape[1]}")
    if np.any((hx.astype(np.int64) @ hz.astype(np.int64).T) % 2):
        raise ValueError("Hx and Hz are not orthogonal over GF(2): Hx @ Hz^T != 0")
    n = hx.shape[1]
    if n == 0:
        return np.zeros((0, 0), dtype=np.uint8), np.zeros((0, 0), dtype=np.uint8)

    rz, pz = _rref_py(hz)
    is_pz = np.zeros(n, dtype=bool)
    if pz:
        is_pz[pz] = True
    fz = np.flatnonzero(~is_pz)
    n_fz = int(fz.size)
    if n_fz == 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8)

    rx, qx_rel = _rref_py(hx[:, fz])
    is_qx_rel = np.zeros(n_fz, dtype=bool)
    if qx_rel:
        is_qx_rel[qx_rel] = True
    l_rel = np.flatnonzero(~is_qx_rel)
    k = int(l_rel.size)
    if k == 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8)

    l_cols = fz[l_rel]
    qx_cols = fz[qx_rel] if qx_rel else np.empty(0, dtype=np.intp)
    lx = np.zeros((k, n), dtype=np.uint8)
    lz = np.zeros((k, n), dtype=np.uint8)
    row_idx = np.arange(k)
    lx[row_idx, l_cols] = 1
    if pz:
        lx[:, pz] = rz[:, l_cols].T
    lz[row_idx, l_cols] = 1
    if qx_rel:
        lz[:, qx_cols] = rx[:, l_rel].T
    return lx, lz


def _matmul(a_mat: NDArray[np.uint8], b_mat: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Internal GF(2) matrix product ``A @ B (mod 2)`` using Rust when available."""
    if _core is not None:
        return _core.gf2_matmul(np.ascontiguousarray(a_mat), np.ascontiguousarray(b_mat))
    return np.ascontiguousarray(
        (a_mat.astype(np.int64) @ b_mat.astype(np.int64)) & 1, dtype=np.uint8
    )


def _matmul_transpose(a_mat: NDArray[np.uint8], b_mat: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Internal GF(2) matrix product ``A @ B.T (mod 2)`` using Rust when available."""
    if _core is not None:
        return _core.gf2_matmul_transpose(np.ascontiguousarray(a_mat), np.ascontiguousarray(b_mat))
    return np.ascontiguousarray(
        (a_mat.astype(np.int64) @ b_mat.astype(np.int64).T) & 1, dtype=np.uint8
    )


def rref(mat: Any) -> tuple[NDArray[np.uint8], list[int]]:
    """Reduced row echelon form over GF(2).

    Returns ``(rows, pivot_cols)``: the nonzero RREF rows and the pivot column
    index of each row.
    """
    if _core is not None:
        dense = _as_binary_dense_readonly(mat)
        if dense.shape[0] == 0 or dense.shape[1] == 0:
            return np.zeros((0, dense.shape[1]), dtype=np.uint8), []
        rows, piv = _core.gf2_rref(dense)
        return rows, list(piv)
    dense = as_binary_dense(mat)
    if dense.shape[0] == 0 or dense.shape[1] == 0:
        return np.zeros((0, dense.shape[1]), dtype=np.uint8), []
    return _rref_py(dense)


def rank(mat: Any) -> int:
    """Rank of ``mat`` over GF(2)."""
    if _core is not None:
        if sp.issparse(mat):
            csr = as_binary_csr(mat)
            shape = csr.shape
            assert shape is not None and len(shape) == 2
            m, n = int(shape[0]), int(shape[1])
            if m == 0 or n == 0:
                return 0
            return int(_core.gf2_rank_csr(m, n, csr.indptr, csr.indices))
        dense = _as_binary_dense_readonly(mat)
        if dense.shape[0] == 0 or dense.shape[1] == 0:
            return 0
        return int(_core.gf2_rank(dense))
    dense = as_binary_dense(mat)
    if dense.shape[0] == 0 or dense.shape[1] == 0:
        return 0
    _, pivots = _rref_py(dense)
    return len(pivots)


def kernel(mat: Any) -> NDArray[np.uint8]:
    """Right kernel basis of ``mat`` over GF(2): rows span ``{v : mat @ v = 0 (mod 2)}``."""
    if _core is not None:
        dense = _as_binary_dense_readonly(mat)
        if dense.shape[0] == 0:
            return np.eye(dense.shape[1], dtype=np.uint8)
        return _core.gf2_kernel(dense)
    dense = as_binary_dense(mat)
    if dense.shape[0] == 0:
        return np.eye(dense.shape[1], dtype=np.uint8)
    return _kernel_py(dense)


def reduce(v: Any, rref_rows: Any, pivot_cols: Sequence[int]) -> NDArray[np.uint8]:
    """Reduce 1D binary vector ``v`` modulo the rowspace ``(rref_rows, pivot_cols)``."""
    if _core is not None:
        vec = _as_binary_1d_readonly(v)
        rows = _normalize_rref_rows_readonly(rref_rows, vec.shape[0])
        pivots = _normalize_pivots(pivot_cols, vec.shape[0])
        return np.ascontiguousarray(_core.gf2_reduce(rows, pivots, vec[np.newaxis, :])[0])
    vec = _as_binary_1d(v)
    rows = _normalize_rref_rows(rref_rows, vec.shape[0])
    pivots = _normalize_pivots(pivot_cols, vec.shape[0])
    return _reduce_vec_py(vec, rows, pivots)


def reduce_batch(V: Any, rref_rows: Any, pivot_cols: Sequence[int]) -> NDArray[np.uint8]:
    """Vectorized coset reduction for each row of 2D matrix ``V``."""
    if _core is not None:
        vecs = _as_binary_2d_batch_readonly(V)
        rows = _normalize_rref_rows_readonly(rref_rows, vecs.shape[1])
        pivots = _normalize_pivots(pivot_cols, vecs.shape[1])
        return _core.gf2_reduce(rows, pivots, vecs)
    vecs = _as_binary_2d_batch(V)
    rows = _normalize_rref_rows(rref_rows, vecs.shape[1])
    pivots = _normalize_pivots(pivot_cols, vecs.shape[1])
    if len(pivots) > rows.shape[0]:
        raise ValueError("more pivots than RREF rows")
    if rows.shape[1] != vecs.shape[1]:
        raise ValueError("column count mismatch")
    if vecs.shape[0] == 0:
        return vecs.copy()
    return np.array([_reduce_vec_py(v, rows, pivots) for v in vecs], dtype=np.uint8)


def in_rowspace(v: Any, rref_rows: Any, pivot_cols: Sequence[int]) -> bool:
    """True iff 1D vector ``v`` lies in the rowspace ``(rref_rows, pivot_cols)``."""
    if _core is not None:
        vec = _as_binary_1d_readonly(v)
        rows = _normalize_rref_rows_readonly(rref_rows, vec.shape[0])
        pivots = _normalize_pivots(pivot_cols, vec.shape[0])
        return bool(_core.gf2_in_rowspace(rows, pivots, vec[np.newaxis, :])[0])
    return not bool(np.any(reduce(v, rref_rows, pivot_cols)))


def in_rowspace_batch(V: Any, rref_rows: Any, pivot_cols: Sequence[int]) -> NDArray[np.bool_]:
    """Vectorized rowspace membership for every row of ``V``."""
    if _core is not None:
        vecs = _as_binary_2d_batch_readonly(V)
        rows = _normalize_rref_rows_readonly(rref_rows, vecs.shape[1])
        pivots = _normalize_pivots(pivot_cols, vecs.shape[1])
        return np.asarray(_core.gf2_in_rowspace(rows, pivots, vecs), dtype=bool)
    vecs = _as_binary_2d_batch(V)
    rows = _normalize_rref_rows(rref_rows, vecs.shape[1])
    pivots = _normalize_pivots(pivot_cols, vecs.shape[1])
    res = reduce_batch(vecs, rows, pivots)
    return ~np.any(res, axis=1)


def zero_syndrome(H: Any, V: Any) -> NDArray[np.bool_]:
    """Batch syndrome test: for each row ``v`` of ``V``, whether ``H @ v == 0 (mod 2)``."""
    if _core is not None:
        hm = _as_binary_dense_readonly(H)
        vecs = _as_binary_2d_batch_readonly(V)
        if hm.shape[1] != vecs.shape[1]:
            raise ValueError(f"column count mismatch: {hm.shape[1]} != {vecs.shape[1]}")
        return np.asarray(_core.gf2_zero_syndrome(hm, vecs), dtype=bool)
    hm = as_binary_dense(H)
    vecs = _as_binary_2d_batch(V)
    if hm.shape[1] != vecs.shape[1]:
        raise ValueError(f"column count mismatch: {hm.shape[1]} != {vecs.shape[1]}")
    if vecs.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    if hm.shape[0] == 0:
        return np.ones(vecs.shape[0], dtype=bool)
    syn = (vecs.astype(np.int64) @ hm.astype(np.int64).T) % 2
    return ~np.any(syn, axis=1)


def solve_square(a_mat: Any, b_mat: Any) -> NDArray[np.uint8]:
    """Solve ``A @ X = B (mod 2)`` for square invertible binary matrix ``A``."""
    if _core is not None:
        return _core.gf2_solve_square(
            _as_binary_dense_readonly(a_mat), _as_binary_dense_readonly(b_mat)
        )
    a_bin = as_binary_dense(a_mat)
    b_bin = as_binary_dense(b_mat)
    return _solve_square_py(a_bin, b_bin)


def logical_basis(h_check: Any, h_stab: Any) -> tuple[NDArray[np.uint8], int]:
    """Basis for the logical quotient ``ker(h_check) / rowspace(h_stab)``.

    Validates ``h_check @ h_stab.T == 0 (mod 2)`` (i.e. ``rowspace(h_stab) <= ker(h_check)``).
    Returns ``(L, k)`` where ``L`` has ``k`` rows in RREF form spanning the quotient.
    """
    if _core is not None:
        basis = _core.gf2_logical_basis(
            _as_binary_dense_readonly(h_check), _as_binary_dense_readonly(h_stab)
        )
    else:
        hc = as_binary_dense(h_check)
        hs = as_binary_dense(h_stab)
        basis = _logical_basis_py(hc, hs)
    return basis, int(basis.shape[0])


def css_logicals(hx: Any, hz: Any) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Compute canonical dual logical operator bases ``(Lx, Lz)`` for CSS code ``(Hx, Hz)``.

    Uses the dual-complement RREF construction and satisfies:
    - ``Lx @ Hz.T == 0 (mod 2)``
    - ``Lz @ Hx.T == 0 (mod 2)``
    - ``Lx @ Lz.T == I_k (mod 2)``

    The returned bases depend only on ``(rowspace(Hx), rowspace(Hz))`` and
    additionally satisfy ``Lx|_{F_Z} = e_L`` and ``Lz|_{P_Z} = 0``, where
    ``P_Z`` and ``F_Z`` are the pivot and free columns of ``rref(Hz)``.
    """
    if _core is not None:
        return _core.gf2_css_logicals(_as_binary_dense_readonly(hx), _as_binary_dense_readonly(hz))
    hx_d = as_binary_dense(hx)
    hz_d = as_binary_dense(hz)
    return _css_logicals_py(hx_d, hz_d)


def css_logicals_csr(hx: Any, hz: Any) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Compute canonical dual CSS logical operator bases ``(Lx, Lz)`` in canonical binary CSR.

    Returns the exact same dual-complement RREF basis as :func:`css_logicals`, while
    avoiding ``uint8`` dense ``(m, n)`` and ``(k, n)`` intermediate allocations when
    the compiled Rust backend is active (the Rust backend operates on bit-packed
    ``BitMat`` buffers capped at 4 GiB per matrix and 8 GiB combined dense peak,
    raising ``MemoryError`` above those bounds).
    """
    hx_csr = as_binary_csr(hx)
    hz_csr = as_binary_csr(hz)
    hx_shape = hx_csr.shape
    hz_shape = hz_csr.shape
    assert hx_shape is not None and hz_shape is not None
    mx, nx = int(hx_shape[0]), int(hx_shape[1])
    mz, nz = int(hz_shape[0]), int(hz_shape[1])
    if nx != nz:
        raise ValueError(f"Hx and Hz column counts differ: {nx} != {nz}")
    if _core is not None:
        k, lx_ptr, lx_idx, lz_ptr, lz_idx = _core.gf2_css_logicals_csr(
            mx,
            nx,
            hx_csr.indptr,
            hx_csr.indices,
            mz,
            hz_csr.indptr,
            hz_csr.indices,
        )
        lx = sp.csr_matrix(
            (np.ones(lx_idx.shape[0], dtype=np.uint8), lx_idx, lx_ptr),
            shape=(k, nx),
            dtype=np.uint8,
        )
        lx.has_sorted_indices = True
        lx.has_canonical_format = True
        lz = sp.csr_matrix(
            (np.ones(lz_idx.shape[0], dtype=np.uint8), lz_idx, lz_ptr),
            shape=(k, nx),
            dtype=np.uint8,
        )
        lz.has_sorted_indices = True
        lz.has_canonical_format = True
        return lx, lz
    lx_d, lz_d = _css_logicals_py(
        np.ascontiguousarray(hx_csr.toarray(), dtype=np.uint8),
        np.ascontiguousarray(hz_csr.toarray(), dtype=np.uint8),
    )
    return as_binary_csr(lx_d), as_binary_csr(lz_d)
