"""Tanner graph representations and structural queries backed by Rust ``qec-graph``."""

from __future__ import annotations

import operator
from typing import Any, SupportsIndex, TypeVar, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import _core, gf2

__all__ = [
    "CyclicParityCheck",
    "SparseParityCheck",
]

_S = TypeVar("_S", bound="SparseParityCheck")
_C = TypeVar("_C", bound="CyclicParityCheck")


def _shape2(mat: sp.csr_matrix) -> tuple[int, int]:
    shape = mat.shape
    assert shape is not None and len(shape) == 2
    return int(shape[0]), int(shape[1])


def _to_binary_1d(data_bits: Any) -> NDArray[np.uint8]:
    arr = np.asarray(data_bits)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D data_bits sequence, got shape {arr.shape}")
    return gf2._to_binary_array(arr)


def _validate_lift(lift: Any) -> int:
    if isinstance(lift, bool):
        raise TypeError("lift must be an integer, not bool")
    val = operator.index(lift)
    if val <= 0:
        raise ValueError("lift must be a positive integer")
    return val


class SparseParityCheck(_core.SparseParityCheck):
    """Bidirectional CSR+CSC binary parity-check Tanner graph."""

    def __new__(
        cls: type[_S],
        num_checks: int | None = None,
        num_variables: int | None = None,
        indptr: Any = None,
        indices: Any = None,
        data_bits: Any | None = None,
        *,
        _inner: _core.SparseParityCheck | None = None,
    ) -> _S:
        if _inner is not None:
            return cast(_S, super().__new__(cls, _inner=_inner))
        db = None if data_bits is None else _to_binary_1d(data_bits)
        return cast(_S, super().__new__(cls, num_checks, num_variables, indptr, indices, db))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Cooperative no-op so subclasses can call ``super().__init__(*args, **kwargs)``.
        pass

    @classmethod
    def _from_inner(cls: type[_S], raw: _core.SparseParityCheck) -> _S:
        """Construct ``cls`` from an already-built Rust graph without rebuilding it.

        When ``cls`` overrides ``__init__``, it is invoked with the public CSR
        arguments ``(num_checks, num_variables, check_offsets, check_vars)`` so
        subclass initializers never receive internal keyword arguments.
        Subclasses with incompatible ``__init__`` signatures may override this hook.
        """
        obj = cast(_S, cls.__new__(cls, _inner=raw))
        if cls.__init__ is not SparseParityCheck.__init__:
            obj.__init__(raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars)
        return obj

    @classmethod
    def from_matrix(cls: type[_S], h: Any) -> _S:
        """Build from any 2D dense or sparse binary matrix (mod 2)."""
        csr = gf2.as_binary_csr(h)
        m, n = _shape2(csr)
        return cls(m, n, csr.indptr, csr.indices)

    @classmethod
    def from_csr(
        cls: type[_S],
        num_checks: int,
        num_variables: int,
        indptr: Any,
        indices: Any,
        data_bits: Any | None = None,
    ) -> _S:
        """Build from CSR arrays (duplicate entries cancel mod 2)."""
        return cls(num_checks, num_variables, indptr, indices, data_bits)

    @classmethod
    def from_csc(
        cls: type[_S],
        num_checks: int,
        num_variables: int,
        indptr: Any,
        indices: Any,
        data_bits: Any | None = None,
    ) -> _S:
        """Build from CSC arrays (duplicate entries cancel mod 2)."""
        db = None if data_bits is None else _to_binary_1d(data_bits)
        return cast(_S, super().from_csc(num_checks, num_variables, indptr, indices, db))

    @classmethod
    def from_check_to_vars(cls: type[_S], num_variables: int, check_to_vars: Any) -> _S:
        """Build from per-check variable lists (duplicate entries cancel mod 2)."""
        return cast(_S, super().from_check_to_vars(num_variables, check_to_vars))

    def induced_subgraph(self: _S, checks: Any, variables: Any) -> _S:
        """Return the induced bipartite subgraph preserving the instance type."""
        return cast(_S, super().induced_subgraph(checks, variables))

    def to_scipy(self) -> sp.csr_matrix:
        """Export as canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_scipy_csr()

    def to_scipy_csr(self) -> sp.csr_matrix:
        """Export as canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        indptr = self.check_offsets
        indices = self.check_vars
        data = np.ones(indices.shape[0], dtype=np.uint8)
        mat = sp.csr_matrix((data, indices, indptr), shape=self.shape, dtype=np.uint8)
        mat.has_sorted_indices = True
        mat.has_canonical_format = True
        return mat

    def to_scipy_csc(self) -> sp.csc_matrix:
        """Export as canonical binary ``scipy.sparse.csc_matrix`` (``uint8``)."""
        indptr = self.variable_offsets
        indices = self.variable_checks
        data = np.ones(indices.shape[0], dtype=np.uint8)
        mat = sp.csc_matrix((data, indices, indptr), shape=self.shape, dtype=np.uint8)
        mat.has_sorted_indices = True
        mat.has_canonical_format = True
        return mat

    def to_dense(self) -> NDArray[np.uint8]:
        """Export as a contiguous 2D binary ``numpy.ndarray`` (``uint8``)."""
        return np.ascontiguousarray(self.to_scipy_csr().toarray(), dtype=np.uint8)


class CyclicParityCheck(_core.CyclicParityCheck):
    """Compact block-circulant (quasi-cyclic) Tanner graph.

    Only node offsets are expanded; topology storage is O(base edges + nodes).

    ``blocks[br][bc]`` holds the circulant shift list for block ``(br, bc)``:
    shift ``s`` connects lifted check ``br * lift + r`` to variable
    ``bc * lift + (r + s) % lift``. Negative shifts reduce mod ``lift``, and
    repeated shifts cancel mod 2.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Cooperative no-op so subclasses can call ``super().__init__(*args, **kwargs)``.
        pass

    @classmethod
    def from_matrix(cls: type[_C], h: Any, *, lift: SupportsIndex) -> _C:
        """Import a dense or sparse binary matrix, verifying block-circulant structure."""
        lift_int = _validate_lift(lift)
        matrix = gf2.as_binary_csr(h)
        m, n = _shape2(matrix)
        if min(m, n) == 0 or m % lift_int != 0 or n % lift_int != 0:
            raise ValueError("matrix dimensions must be positive multiples of lift")
        blocks: list[list[list[int]]] = []
        for br in range(m // lift_int):
            row: list[list[int]] = [[] for _ in range(n // lift_int)]
            start, end = int(matrix.indptr[br * lift_int]), int(matrix.indptr[br * lift_int + 1])
            for column in matrix.indices[start:end]:
                col = int(column)
                row[col // lift_int].append(col % lift_int)
            for r in range(1, lift_int):
                check = br * lift_int + r
                expected = [
                    bc * lift_int + shifted
                    for bc, shifts in enumerate(row)
                    for shifted in sorted((s + r) % lift_int for s in shifts)
                ]
                actual = matrix.indices[int(matrix.indptr[check]) : int(matrix.indptr[check + 1])]
                if not np.array_equal(actual, expected):
                    raise ValueError(f"matrix is not block circulant at check {check}")
            blocks.append(row)
        return cls(blocks, lift_int)

    @classmethod
    def from_css_code(cls: type[_C], code: Any, *, basis: str, lift: SupportsIndex) -> _C:
        """Extract X or Z parity checks from a CSSCode (``qec_core.CSSCode`` or duck-typed)."""
        b = basis.lower()
        if b not in ("x", "z"):
            raise ValueError("basis must be 'x' or 'z'")
        if getattr(getattr(code, "field", None), "order", 2) != 2:
            raise ValueError("only binary GF(2) CSS codes are supported")
        for attr in (f"h{b}", f"H{b}", f"matrix_{b}"):
            if hasattr(code, attr):
                return cls.from_matrix(getattr(code, attr), lift=lift)
        raise TypeError(f"code must expose h{b}, H{b}, or matrix_{b}")

    def to_sparse(self) -> SparseParityCheck:
        """Materialize an explicit :class:`SparseParityCheck`."""
        return SparseParityCheck._from_inner(super().to_sparse())

    def induced_subgraph(self, checks: Any, variables: Any) -> SparseParityCheck:
        """Return the induced bipartite subgraph as a :class:`SparseParityCheck`."""
        return SparseParityCheck._from_inner(super().induced_subgraph(checks, variables))

    def to_scipy(self) -> sp.csr_matrix:
        """Expand to a canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_scipy_csr()

    def to_scipy_csr(self) -> sp.csr_matrix:
        """Expand to a canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy_csr()

    def to_scipy_csc(self) -> sp.csc_matrix:
        """Expand to a canonical binary ``scipy.sparse.csc_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy_csc()

    def to_dense(self) -> NDArray[np.uint8]:
        """Expand to a contiguous 2D binary ``numpy.ndarray`` (``uint8``)."""
        return self.to_sparse().to_dense()
