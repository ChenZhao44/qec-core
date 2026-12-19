"""Binary symplectic algebra for Pauli operators and stabilizer codes.

A Pauli operator on ``n`` qubits (up to global phase) is represented as a length-``2n``
binary vector ``u = (a | b)`` where ``a`` is the X-support and ``b`` is the Z-support:

- ``I`` = ``(0, 0)``
- ``X`` = ``(1, 0)``
- ``Z`` = ``(0, 1)``
- ``Y`` = ``(1, 1)``

Two Paulis ``u = (a, b)`` and ``v = (c, d)`` anticommute iff their symplectic inner
product ``<u, v> = a . d + b . c (mod 2)`` is ``1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import gf2

__all__ = [
    "pauli_to_symplectic",
    "symplectic_is_commuting",
    "symplectic_logicals",
    "symplectic_product",
    "symplectic_to_pauli",
    "symplectic_weight",
    "symplectic_weights",
]

_CHAR_TO_XZ: dict[str, tuple[int, int]] = {
    "I": (0, 0),
    "_": (0, 0),
    "X": (1, 0),
    "Z": (0, 1),
    "Y": (1, 1),
}
_XZ_TO_ASCII = np.frombuffer(b"IXZY", dtype=np.uint8)
_ASCII_TO_X = np.full(256, 255, dtype=np.uint8)
_ASCII_TO_Z = np.zeros(256, dtype=np.uint8)
for _ch, (_xb, _zb) in _CHAR_TO_XZ.items():
    for _variant in (_ch, _ch.lower()):
        _code = ord(_variant)
        _ASCII_TO_X[_code] = _xb
        _ASCII_TO_Z[_code] = _zb
_ASCII_TO_X.setflags(write=False)
_ASCII_TO_Z.setflags(write=False)


def _as_symplectic_2d(mat: Any) -> NDArray[np.uint8]:
    arr = gf2._as_binary_2d_batch(mat)
    if arr.shape[1] % 2 != 0:
        raise ValueError(f"Symplectic matrix must have even width 2n, got {arr.shape[1]}")
    return arr


def _as_symplectic_2d_readonly(mat: Any) -> NDArray[np.uint8]:
    arr = gf2._as_binary_2d_batch_readonly(mat)
    if arr.shape[1] % 2 != 0:
        raise ValueError(f"Symplectic matrix must have even width 2n, got {arr.shape[1]}")
    return arr


def _as_symplectic_csr(mat: Any) -> sp.csr_matrix:
    if sp.issparse(mat):
        csr = gf2.as_binary_csr(mat)
    else:
        arr = _as_symplectic_2d(mat)
        csr = sp.csr_matrix(arr, dtype=np.uint8)
        csr.eliminate_zeros()
        csr.sort_indices()
    shape = csr.shape
    assert shape is not None and len(shape) == 2
    if int(shape[1]) % 2 != 0:
        raise ValueError(f"Symplectic matrix must have even width 2n, got {shape[1]}")
    return csr


def symplectic_product(u: Any, v: Any) -> NDArray[np.uint8]:
    """Matrix of binary symplectic inner products between rows of ``u`` and ``v``.

    Accepts 1D dense vectors (length ``2n``) or 2D dense/sparse binary matrices
    (shape ``(r, 2n)``). Returns a contiguous ``uint8`` array of shape ``(r_u, r_v)``
    with entries in ``{0, 1}``.
    """
    core = gf2._core
    if core is not None:
        u_arr = _as_symplectic_2d_readonly(u)
        v_arr = _as_symplectic_2d_readonly(v)
        if u_arr.shape[1] != v_arr.shape[1]:
            raise ValueError(f"Symplectic width mismatch: {u_arr.shape[1]} != {v_arr.shape[1]}")
        if u_arr.shape[0] == 0 or v_arr.shape[0] == 0 or u_arr.shape[1] == 0:
            return np.zeros((u_arr.shape[0], v_arr.shape[0]), dtype=np.uint8)
        return core.gf2_symplectic_product(u_arr, v_arr)
    u_arr = _as_symplectic_2d(u)
    v_arr = _as_symplectic_2d(v)
    if u_arr.shape[1] != v_arr.shape[1]:
        raise ValueError(f"Symplectic width mismatch: {u_arr.shape[1]} != {v_arr.shape[1]}")
    n = u_arr.shape[1] // 2
    if u_arr.shape[0] == 0 or v_arr.shape[0] == 0 or n == 0:
        return np.zeros((u_arr.shape[0], v_arr.shape[0]), dtype=np.uint8)
    ux = u_arr[:, :n].astype(np.int64)
    uz = u_arr[:, n:].astype(np.int64)
    vx = v_arr[:, :n].astype(np.int64)
    vz = v_arr[:, n:].astype(np.int64)
    prod = (ux @ vz.T + uz @ vx.T) & 1
    return np.ascontiguousarray(prod, dtype=np.uint8)


def symplectic_is_commuting(s_mat: Any) -> bool:
    """True iff all rows of ``s_mat`` mutually commute (``S @ Lambda @ S.T == 0 mod 2``)."""
    csr = _as_symplectic_csr(s_mat)
    shape = csr.shape
    assert shape is not None and len(shape) == 2
    r, width = int(shape[0]), int(shape[1])
    n = width // 2
    if r <= 1 or n == 0:
        return True
    sx = csr[:, :n].astype(np.int64)
    sz = csr[:, n:].astype(np.int64)
    prod = (sx @ sz.T + sz @ sx.T).tocsr()
    if prod.nnz == 0:
        return True
    return bool(np.all((prod.data & 1) == 0))


def symplectic_weight(u: Any) -> int:
    """Symplectic (Pauli) weight ``|supp(a) U supp(b)|`` of a 1D length-``2n`` vector."""
    arr = gf2._as_binary_1d(u)
    if arr.shape[0] % 2 != 0:
        raise ValueError(f"Symplectic vector must have even length 2n, got {arr.shape[0]}")
    n = arr.shape[0] // 2
    if n == 0:
        return 0
    return int(np.count_nonzero(arr[:n] | arr[n:]))


def symplectic_weights(u_mat: Any) -> NDArray[np.intp]:
    """Row-wise symplectic weights of a 2D ``(r, 2n)`` binary array."""
    arr = _as_symplectic_2d(u_mat)
    n = arr.shape[1] // 2
    if n == 0:
        return np.zeros(arr.shape[0], dtype=np.intp)
    return np.count_nonzero(arr[:, :n] | arr[:, n:], axis=1).astype(np.intp)


_CHAR_TO_XZ_BOTH_CASES: dict[str, tuple[int, int]] = {
    "I": (0, 0),
    "i": (0, 0),
    "_": (0, 0),
    "X": (1, 0),
    "x": (1, 0),
    "Z": (0, 1),
    "z": (0, 1),
    "Y": (1, 1),
    "y": (1, 1),
}


def _raise_invalid_pauli_char(s: str, row: int | None = None) -> None:
    for i, ch in enumerate(s):
        if ch not in _CHAR_TO_XZ_BOTH_CASES:
            if row is None:
                raise ValueError(f"Invalid Pauli character {ch!r} at index {i}")
            raise ValueError(f"Invalid Pauli character {ch!r} at row {row}, index {i}")


def pauli_to_symplectic(paulis: str | Sequence[str], *, n: int | None = None) -> NDArray[np.uint8]:
    """Convert a Pauli string (or sequence of Pauli strings) to binary symplectic form.

    - Single string ``"XZZXI"`` -> 1D ``uint8`` array of length ``2n``.
    - Sequence of strings -> 2D ``uint8`` array of shape ``(r, 2n)``.

    Accepts ASCII ``I``, ``X``, ``Y``, ``Z``, and ``_`` (alias for ``I``),
    case-insensitively, stripping surrounding whitespace.
    """
    if isinstance(paulis, str):
        s = paulis.strip()
        if n is not None and len(s) != n:
            raise ValueError(f"Expected Pauli string of length {n}, got {len(s)}")
        width = len(s)
        if width == 0:
            return np.zeros(0, dtype=np.uint8)
        if width < 32:
            out = np.zeros(2 * width, dtype=np.uint8)
            for i, ch in enumerate(s):
                xz = _CHAR_TO_XZ_BOTH_CASES.get(ch)
                if xz is None:
                    raise ValueError(f"Invalid Pauli character {ch!r} at index {i}")
                out[i] = xz[0]
                out[width + i] = xz[1]
            return out
        try:
            raw = np.frombuffer(s.encode("ascii"), dtype=np.uint8)
        except UnicodeEncodeError:
            _raise_invalid_pauli_char(s)
            raise AssertionError("unreachable") from None
        xs = _ASCII_TO_X[raw]
        if bool(np.any(xs == 255)):
            _raise_invalid_pauli_char(s)
        out = np.empty(2 * width, dtype=np.uint8)
        out[:width] = xs
        out[width:] = _ASCII_TO_Z[raw]
        return out

    items = [p.strip() for p in paulis]
    if not items:
        width = 0 if n is None else n
        if width < 0:
            raise ValueError(f"n must be non-negative, got {width}")
        return np.zeros((0, 2 * width), dtype=np.uint8)
    width = len(items[0]) if n is None else n
    if width < 0:
        raise ValueError(f"n must be non-negative, got {width}")
    for r, s in enumerate(items):
        if len(s) != width:
            raise ValueError(f"Pauli string at row {r} has length {len(s)}, expected {width}")
    nrows = len(items)
    if width == 0:
        return np.zeros((nrows, 0), dtype=np.uint8)
    joined = "".join(items)
    try:
        raw2d = np.frombuffer(joined.encode("ascii"), dtype=np.uint8).reshape(nrows, width)
    except UnicodeEncodeError:
        for r, s in enumerate(items):
            _raise_invalid_pauli_char(s, row=r)
        raise AssertionError("unreachable") from None
    xs2d = _ASCII_TO_X[raw2d]
    if bool(np.any(xs2d == 255)):
        bad_row = int(np.flatnonzero(np.any(xs2d == 255, axis=1))[0])
        _raise_invalid_pauli_char(items[bad_row], row=bad_row)
    out = np.empty((nrows, 2 * width), dtype=np.uint8)
    out[:, :width] = xs2d
    out[:, width:] = _ASCII_TO_Z[raw2d]
    return out


def symplectic_to_pauli(u: Any, n: int | None = None) -> str:
    """Convert a 1D length-``2n`` binary symplectic vector ``(a | b)`` to a Pauli string."""
    arr = gf2._as_binary_1d(u)
    if arr.shape[0] % 2 != 0:
        raise ValueError(f"Symplectic vector must have even length 2n, got {arr.shape[0]}")
    inferred_n = arr.shape[0] // 2
    if n is not None and inferred_n != n:
        raise ValueError(f"Expected length 2*n={2 * n}, got {arr.shape[0]}")
    if inferred_n == 0:
        return ""
    codes = arr[:inferred_n] + (arr[inferred_n:] << 1)
    return _XZ_TO_ASCII[codes].tobytes().decode("ascii")


def symplectic_logicals(s_mat: Any) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Compute canonical symplectic logical operator bases ``(Lx, Lz)`` for a stabilizer code.

    Given commuting binary symplectic generators ``S`` of shape ``(r, 2n)`` with
    ``k = n - rank(S)``, returns ``(Lx, Lz)`` each of shape ``(k, 2n)`` satisfying:

    - ``Lx @ Lambda @ S.T == 0 (mod 2)`` and ``Lz @ Lambda @ S.T == 0 (mod 2)``
    - ``Lx @ Lambda @ Lx.T == 0 (mod 2)`` and ``Lz @ Lambda @ Lz.T == 0 (mod 2)``
    - ``Lx @ Lambda @ Lz.T == I_k (mod 2)``
    """
    s = _as_symplectic_2d(s_mat)
    n = s.shape[1] // 2
    if not symplectic_is_commuting(s):
        raise ValueError("Stabilizer generators do not mutually commute")
    s_rref, s_piv = gf2.rref(s)
    rank_s = len(s_piv)
    k = n - rank_s
    if k == 0:
        return np.zeros((0, 2 * n), dtype=np.uint8), np.zeros((0, 2 * n), dtype=np.uint8)

    # Normalizer N(S) = ker([S_z | S_x]).
    s_twisted = np.concatenate([s[:, n:], s[:, :n]], axis=1)
    normalizer = gf2.kernel(s_twisted)

    # Reduce normalizer modulo rowspace(S) and extract 2k independent logical representatives.
    reduced = gf2.reduce_batch(normalizer, s_rref, s_piv) if s_piv else normalizer
    quotient, _ = gf2.rref(reduced)
    if quotient.shape[0] != 2 * k:
        raise ValueError(
            f"Unexpected logical quotient dimension {quotient.shape[0]}, expected 2*k={2 * k}"
        )

    # Symplectic Gram-Schmidt over GF(2) on the 2k-dimensional non-degenerate quotient.
    core = gf2._core
    if core is not None:
        return core.gf2_symplectic_gram_schmidt(np.ascontiguousarray(quotient))

    pool = [quotient[i].copy() for i in range(2 * k)]
    lx_rows: list[NDArray[np.uint8]] = []
    lz_rows: list[NDArray[np.uint8]] = []
    while pool:
        x_vec = pool.pop(0)
        x_a, x_b = x_vec[:n], x_vec[n:]
        partner_idx = -1
        for idx, cand in enumerate(pool):
            ip = int(np.dot(x_a.astype(np.int64), cand[n:].astype(np.int64))) + int(
                np.dot(x_b.astype(np.int64), cand[:n].astype(np.int64))
            )
            if ip & 1:
                partner_idx = idx
                break
        if partner_idx < 0:
            raise ValueError("Logical quotient symplectic form is degenerate")
        z_vec = pool.pop(partner_idx)
        z_a, z_b = z_vec[:n], z_vec[n:]
        lx_rows.append(x_vec)
        lz_rows.append(z_vec)
        for cand in pool:
            ip_z = int(np.dot(cand[:n].astype(np.int64), z_b.astype(np.int64))) + int(
                np.dot(cand[n:].astype(np.int64), z_a.astype(np.int64))
            )
            ip_x = int(np.dot(cand[:n].astype(np.int64), x_b.astype(np.int64))) + int(
                np.dot(cand[n:].astype(np.int64), x_a.astype(np.int64))
            )
            if ip_z & 1:
                cand ^= x_vec
            if ip_x & 1:
                cand ^= z_vec

    return (
        np.ascontiguousarray(np.stack(lx_rows, axis=0), dtype=np.uint8),
        np.ascontiguousarray(np.stack(lz_rows, axis=0), dtype=np.uint8),
    )
