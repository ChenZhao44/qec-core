"""Tanner graph representations and structural queries backed by Rust ``qec-graph``."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from . import _core, gf2

__all__ = [
    "CyclicParityCheck",
    "SparseParityCheck",
]


def _shape2(mat: sp.csr_matrix) -> tuple[int, int]:
    shape = mat.shape
    assert shape is not None and len(shape) == 2
    return int(shape[0]), int(shape[1])


class SparseParityCheck(_core.SparseParityCheck):
    """Bidirectional CSR+CSC binary parity-check Tanner graph."""

    @classmethod
    def from_matrix(cls, h: Any) -> SparseParityCheck:
        """Build from any 2D dense or sparse binary matrix (mod 2)."""
        csr = gf2.as_binary_csr(h)
        m, n = _shape2(csr)
        return cls(m, n, csr.indptr.tolist(), csr.indices.tolist())

    @classmethod
    def from_csr(
        cls,
        num_checks: int,
        num_variables: int,
        indptr: Any,
        indices: Any,
        data_bits: Any | None = None,
    ) -> SparseParityCheck:
        """Build from CSR arrays (duplicate entries cancel mod 2)."""
        ip = [int(x) for x in indptr]
        ix = [int(x) for x in indices]
        db = None if data_bits is None else [int(x) & 1 for x in data_bits]
        return cls(num_checks, num_variables, ip, ix, db)

    @staticmethod
    def from_csc(
        num_checks: int,
        num_variables: int,
        indptr: Any,
        indices: Any,
        data_bits: Any | None = None,
    ) -> SparseParityCheck:
        """Build from CSC arrays (duplicate entries cancel mod 2)."""
        ip = [int(x) for x in indptr]
        ix = [int(x) for x in indices]
        db = None if data_bits is None else [int(x) & 1 for x in data_bits]
        raw = _core.SparseParityCheck.from_csc(num_checks, num_variables, ip, ix, db)
        return SparseParityCheck(
            raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars
        )

    @staticmethod
    def from_check_to_vars(num_variables: int, check_to_vars: list[list[int]]) -> SparseParityCheck:
        raw = _core.SparseParityCheck.from_check_to_vars(num_variables, check_to_vars)
        return SparseParityCheck(
            raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars
        )

    def induced_subgraph(self, checks: Any, variables: Any) -> SparseParityCheck:
        """Return the induced bipartite subgraph as a ``SparseParityCheck``."""
        raw = super().induced_subgraph([int(c) for c in checks], [int(v) for v in variables])
        return type(self)(raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars)

    def to_scipy(self) -> sp.csr_matrix:
        """Export as canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        indptr = np.asarray(self.check_offsets, dtype=np.int64)
        indices = np.asarray(self.check_vars, dtype=np.int64)
        data = np.ones(indices.shape[0], dtype=np.uint8)
        mat = sp.csr_matrix((data, indices, indptr), shape=self.shape, dtype=np.uint8)
        mat.sort_indices()
        return mat


class CyclicParityCheck(_core.CyclicParityCheck):
    """Compact block-circulant (quasi-cyclic) Tanner graph.

    ``blocks[br][bc]`` holds the circulant shift list for block ``(br, bc)``:
    shift ``s`` connects lifted check ``br * lift + r`` to variable
    ``bc * lift + (r + s) % lift``. Negative shifts reduce mod ``lift``, and
    repeated shifts cancel mod 2.
    """

    @classmethod
    def from_matrix(cls, h: Any, *, lift: int) -> CyclicParityCheck:
        """Import a dense or sparse binary matrix, verifying block-circulant structure."""
        if not isinstance(lift, int) or isinstance(lift, bool) or lift <= 0:
            raise ValueError("lift must be a positive integer")
        matrix = gf2.as_binary_csr(h)
        m, n = _shape2(matrix)
        if min(m, n) == 0 or m % lift != 0 or n % lift != 0:
            raise ValueError("matrix dimensions must be positive multiples of lift")
        blocks: list[list[list[int]]] = []
        for br in range(m // lift):
            row: list[list[int]] = [[] for _ in range(n // lift)]
            start, end = int(matrix.indptr[br * lift]), int(matrix.indptr[br * lift + 1])
            for column in matrix.indices[start:end]:
                col = int(column)
                row[col // lift].append(col % lift)
            for r in range(1, lift):
                check = br * lift + r
                expected = [
                    bc * lift + shifted
                    for bc, shifts in enumerate(row)
                    for shifted in sorted((s + r) % lift for s in shifts)
                ]
                actual = matrix.indices[int(matrix.indptr[check]) : int(matrix.indptr[check + 1])]
                if not np.array_equal(actual, expected):
                    raise ValueError(f"matrix is not block circulant at check {check}")
            blocks.append(row)
        return cls(blocks, lift)

    @classmethod
    def from_css_code(cls, code: Any, *, basis: str, lift: int) -> CyclicParityCheck:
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
        raw = super().to_sparse()
        return SparseParityCheck(
            raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars
        )

    def induced_subgraph(self, checks: Any, variables: Any) -> SparseParityCheck:
        """Return the induced bipartite subgraph as a :class:`SparseParityCheck`."""
        raw = super().induced_subgraph([int(c) for c in checks], [int(v) for v in variables])
        return SparseParityCheck(
            raw.num_checks, raw.num_variables, raw.check_offsets, raw.check_vars
        )

    def to_scipy(self) -> sp.csr_matrix:
        """Expand to a canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy()
