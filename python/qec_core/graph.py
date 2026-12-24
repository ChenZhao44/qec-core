"""Tanner graph representations and structural queries backed by Rust ``qec-graph``."""

from __future__ import annotations

import operator
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple, SupportsIndex, TypeVar, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import _core, gf2
from ._permutation import _MAX_TABLE_ORDER, _permutation_table

__all__ = [
    "CyclicLift",
    "CyclicParityCheck",
    "FiniteGroup",
    "GroupAlgebraParityCheck",
    "SparseParityCheck",
]

_S = TypeVar("_S", bound="SparseParityCheck")
_C = TypeVar("_C", bound="CyclicParityCheck")
_F = TypeVar("_F", bound="FiniteGroup")
_G = TypeVar("_G", bound="GroupAlgebraParityCheck")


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

    def __new__(
        cls: type[_C],
        blocks: Any = None,
        lift: Any = None,
        *,
        _inner: _core.CyclicParityCheck | None = None,
    ) -> _C:
        if _inner is not None:
            return cast(_C, super().__new__(cls, _inner=_inner))
        return cast(_C, super().__new__(cls, blocks, lift))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Cooperative no-op so subclasses can call ``super().__init__(*args, **kwargs)``.
        pass

    @classmethod
    def _from_inner(cls: type[_C], raw: _core.CyclicParityCheck) -> _C:
        obj = cast(_C, cls.__new__(cls, _inner=raw))
        if cls.__init__ is not CyclicParityCheck.__init__:
            obj.__init__(raw.blocks, raw.lift)
        return obj

    @property
    def block_shape(self) -> tuple[int, int]:
        """Dimensions of the base matrix before cyclic expansion."""
        return self.num_checks // self.lift, self.num_variables // self.lift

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


class CyclicLift(NamedTuple):
    """Result of lifting a :class:`GroupAlgebraParityCheck` into a :class:`CyclicParityCheck`.

    Permutations use the NumPy gather convention:
    ``H_lifted == H_orig[np.ix_(check_perm, variable_perm)]``.
    """

    check: CyclicParityCheck
    check_perm: NDArray[np.int64]
    variable_perm: NDArray[np.int64]
    check_generators: list[int]
    variable_generators: list[int]
    cosets: str
    monomial: bool


class FiniteGroup(_core.FiniteGroup):
    """Finite group of order ``n >= 1`` with elements ``0..n`` and identity at ``0``.

    Use :meth:`cyclic`, :meth:`abelian`, or :meth:`from_mul_table` to construct.
    ``==`` is structural (an ``abelian`` representation and a ``table`` representation
    compare unequal even when isomorphic).
    """

    def __new__(
        cls: type[_F],
        *,
        _inner: _core.FiniteGroup | None = None,
    ) -> _F:
        return cast(_F, super().__new__(cls, _inner=_inner))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @classmethod
    def _from_inner(cls: type[_F], raw: _core.FiniteGroup) -> _F:
        obj = cast(_F, cls.__new__(cls, _inner=raw))
        if cls.__init__ is not FiniteGroup.__init__:
            obj.__init__()
        return obj

    @classmethod
    def from_permutations(
        cls: type[_F],
        perms: Iterable[Sequence[int] | NDArray[Any]],
        *,
        degree: int | None = None,
        max_order: int = 4096,
    ) -> _F:
        """Generate a table group under composition p[q], bounded by min(max_order, 4096).

        Elements are ordered by the image of zero, identity first, then BFS
        discovery order. Supply a positive degree for an empty generating set.
        """
        result = _permutation_table(perms, degree, max_order)
        if result is None:
            raise MemoryError(
                f"group order exceeds MAX_TABLE_ORDER bound {min(max_order, _MAX_TABLE_ORDER)}"
            )
        return cls.from_mul_table(result[0])

    @classmethod
    def from_mul_table(cls: type[_F], mul_table: Any) -> _F:
        """Build from a 2D integer Cayley table ``mul_table[a, b] = a * b`` (identity at 0)."""
        if isinstance(mul_table, np.ndarray):
            arr = mul_table
        else:
            obj_arr = np.asarray(mul_table, dtype=object)
            if obj_arr.ndim != 2:
                raise ValueError(f"mul_table must be 2D, got shape {obj_arr.shape}")
            for val in obj_arr.flat:
                if isinstance(val, (bool, np.bool_)):
                    raise TypeError("mul_table must contain integers, not bool")
            arr = np.asarray(mul_table)
        if arr.dtype == np.bool_:
            raise TypeError("mul_table must have integer dtype, not bool")
        if arr.dtype == object:
            raise TypeError("mul_table must have integer dtype, not object")
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"mul_table must have integer dtype, got {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"mul_table must be 2D, got shape {arr.shape}")
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="))
        return cast(_F, super().from_mul_table(np.ascontiguousarray(arr)))

    def quotient(self: _F, normal: Any) -> tuple[_F, NDArray[np.int64]]:
        """Form the quotient group ``G / N`` and canonical projection ``G -> G/N``."""
        raw_q, proj = super().quotient(normal)
        return type(self)._from_inner(raw_q), proj


def _normalize_sides(sides: Any, block_rows: int, block_cols: int) -> list[list[str]]:
    if isinstance(sides, (bytes, bytearray)):
        raise TypeError("sides must be 'L'/'R' strings, not bytes")
    if isinstance(sides, str):
        if len(sides) != block_cols:
            raise ValueError(
                f"1D sides string has length {len(sides)}, expected block_cols={block_cols}"
            )
        return [list(sides) for _ in range(block_rows)]
    seq = list(sides)
    if seq and all(isinstance(x, str) and x.lower() in ("l", "r", "left", "right") for x in seq):
        if block_cols == 1 and len(seq) == block_rows:
            return [[x] for x in seq]
        if len(seq) == block_cols:
            return [list(seq) for _ in range(block_rows)]
    return seq


class GroupAlgebraParityCheck(_core.GroupAlgebraParityCheck):
    """Algebraic description of a block parity-check matrix over ``F_2[G]``
    acting on left cosets ``G / H`` (default ``stabilizer=None`` is the regular
    representation ``H = {0}`` of degree ``|G|``).

    Action conventions (column-vector action, matching ``qec-codes``):
    - ``"L"`` / ``"left"``: ``L_H(g)`` maps ``x H -> (g * x) H`` (``M[g * c, c] = 1``).
    - ``"R"`` / ``"right"``: ``R_H(h)`` maps ``x H -> (x * h) H`` (requires ``h in N_G(H)``).
    """

    def __new__(
        cls: type[_G],
        group: _core.FiniteGroup | None = None,
        block_shape: Any = None,
        blocks: Any = None,
        *,
        stabilizer: Any | None = None,
        _inner: _core.GroupAlgebraParityCheck | None = None,
    ) -> _G:
        if _inner is not None:
            return cast(_G, super().__new__(cls, _inner=_inner))
        return cast(_G, super().__new__(cls, group, block_shape, blocks, stabilizer=stabilizer))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @classmethod
    def _from_inner(cls: type[_G], raw: _core.GroupAlgebraParityCheck) -> _G:
        obj = cast(_G, cls.__new__(cls, _inner=raw))
        if cls.__init__ is not GroupAlgebraParityCheck.__init__:
            obj.__init__(FiniteGroup._from_inner(raw.group), raw.block_shape, raw.blocks)
        return obj

    @classmethod
    def from_matrix(
        cls: type[_G],
        h: Any,
        *,
        group: _core.FiniteGroup,
        sides: Any,
        stabilizer: Any | None = None,
    ) -> _G:
        """Import and verify a dense, sparse, ``SparseParityCheck``, or ``CyclicParityCheck``
        matrix over ``group`` acting on left cosets ``G / H``.

        ``sides`` may be a 2D ``(block_rows, block_cols)`` grid of ``"L"``/``"R"`` entries,
        or a 1D length-``block_cols`` string/sequence (e.g. ``"LR"``) broadcast across rows.
        Matrix entries are reduced modulo 2 via :meth:`SparseParityCheck.from_matrix`.
        """
        if not isinstance(group, _core.FiniteGroup):
            raise TypeError(f"group must be a FiniteGroup, got {type(group).__name__}")
        if isinstance(h, _core.SparseParityCheck):
            sp_h = h
        elif isinstance(h, _core.CyclicParityCheck):
            sp_h = h.to_sparse()
        else:
            sp_h = SparseParityCheck.from_matrix(h)
        if stabilizer is None:
            stab_arg: list[Any] | None = None
            degree = group.order
        else:
            if isinstance(stabilizer, (str, bytes, bytearray)):
                raise TypeError(
                    f"stabilizer must be a sequence of integers, not {type(stabilizer).__name__}"
                )
            stab_list = list(stabilizer)
            # Delegate strict element/subgroup validation (bools, bounds, duplicates, closure)
            # to Rust before computing block dimensions, and pass stab_list (not an exhausted iterator).
            group.core(stab_list)
            stab_arg = stab_list
            degree = group.order // len(stab_list)
        m, n = sp_h.shape
        if m == 0 or n == 0 or m % degree != 0 or n % degree != 0:
            raise ValueError(
                f"matrix shape {(m, n)} must be positive multiples of coset degree {degree}"
            )
        norm_sides = _normalize_sides(sides, m // degree, n // degree)
        return cast(_G, cls.from_sparse(sp_h, group, norm_sides, stabilizer=stab_arg))

    @property
    def group(self) -> FiniteGroup:
        return FiniteGroup._from_inner(super().group)

    def transpose(self: _G) -> _G:
        return type(self)._from_inner(super().transpose())

    def to_sparse(self) -> SparseParityCheck:
        """Materialize an explicit :class:`SparseParityCheck`."""
        return SparseParityCheck._from_inner(super().to_sparse())

    def to_scipy(self) -> sp.csr_matrix:
        """Expand to a canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy_csr()

    def to_scipy_csr(self) -> sp.csr_matrix:
        """Expand to a canonical binary ``scipy.sparse.csr_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy_csr()

    def to_scipy_csc(self) -> sp.csc_matrix:
        """Expand to a canonical binary ``scipy.sparse.csc_matrix`` (``uint8``)."""
        return self.to_sparse().to_scipy_csc()

    def to_dense(self) -> NDArray[np.uint8]:
        """Expand to a contiguous 2D binary ``numpy.ndarray`` (``uint8``)."""
        return self.to_sparse().to_dense()

    def quotient(self: _G, normal: Any) -> tuple[_G, NDArray[np.int64]]:
        """Reduce modulo a normal subgroup ``N <= G``, returning ``(H_bar, proj)``."""
        raw_q, proj = super().quotient(normal)
        return type(self)._from_inner(raw_q), proj

    def to_cyclic(self, generator: SupportsIndex, cosets: str = "left") -> CyclicLift:
        """Lift into a block-circulant :class:`CyclicParityCheck` via label propagation."""
        raw_chk, cperm, vperm, cgens, vgens, cside, mono = super().to_cyclic(generator, cosets)
        return CyclicLift(
            check=CyclicParityCheck._from_inner(raw_chk),
            check_perm=cperm,
            variable_perm=vperm,
            check_generators=cgens,
            variable_generators=vgens,
            cosets=cside,
            monomial=mono,
        )

    def to_cyclic_with_variable_generators(
        self, variable_generators: Any, cosets: str = "left"
    ) -> CyclicLift:
        """Lift into a :class:`CyclicParityCheck` with pinned per-block-column generators."""
        raw_chk, cperm, vperm, cgens, vgens, cside, mono = (
            super().to_cyclic_with_variable_generators(variable_generators, cosets)
        )
        return CyclicLift(
            check=CyclicParityCheck._from_inner(raw_chk),
            check_perm=cperm,
            variable_perm=vperm,
            check_generators=cgens,
            variable_generators=vgens,
            cosets=cside,
            monomial=mono,
        )
