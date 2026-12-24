"""Binary block matrices built from column-vector group actions (M[perm[c], c] = 1)."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from math import gcd, isqrt
from typing import Any, Literal, NamedTuple, Protocol, TypeVar, cast

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import _core, gf2
from ._permutation import (
    _MAX_TABLE_ORDER,
    _integer,
    _integer_array,
    _perm,
    _permutation_table,
    _positive,
)
from ._permutation import Perm as Perm
from .graph import (
    CyclicLift,
    CyclicParityCheck,
    FiniteGroup,
    GroupAlgebraParityCheck,
    SparseParityCheck,
)

__all__ = [
    "ActionBlock",
    "ActionParityCheck",
    "AffineAction",
    "CSSAlgebra",
    "FiniteGroupAction",
    "GroupAction",
    "Perm",
    "PermutationAction",
    "Quotient",
    "check_action",
    "is_block_system",
    "materialize_finite_group",
]

_MAX_CLOSURE_DEGREE = 4096

E = TypeVar("E")
Side = Literal["L", "R"]


class GroupAction(Protocol[E]):
    """A left action of positive degree with perm(a*b) = perm(a)[perm(b)].

    Inversion acts by argsort. Optional hooks are discovered with hasattr and
    their outputs should be checked before use. right_perm(a) -> Perm must
    commute with all left images, reverse multiplication order and send
    inverses to argsort. block_system_hints() -> Iterable[tuple[str, Perm]]
    proposes labelled point projections for verification by the consumer.
    provenance() -> dict[str, np.ndarray] supplies pickle-free metadata.
    """

    @property
    def degree(self) -> int: ...
    def identity(self) -> E: ...
    def mul(self, a: E, b: E) -> E: ...
    def inv(self, a: E) -> E: ...
    def perm(self, a: E) -> Perm: ...


def check_action(action: GroupAction[Any], elems: Iterable[Any]) -> None:
    """Check action laws on the supplied sample, including both identity laws.

    For coset actions the sample must lie in the domain of right_perm (the
    normalizer). This checks images, so nonfaithful actions are allowed.
    """
    n = _positive(action.degree, "degree")
    sample = [action.identity(), *elems]
    right = getattr(action, "right_perm", None)
    if hasattr(action, "right_perm") and not callable(right):
        raise ValueError("right_perm must be callable")

    def require(actual: Perm, expected: Perm, law: str) -> None:
        if not np.array_equal(actual, expected):
            raise ValueError(f"action violates {law}")

    left = [_perm(action.perm(a), n) for a in sample]
    require(left[0], np.arange(n, dtype=np.intp), "left identity")
    rights = []
    if right is not None:
        rights = [_perm(right(a), n) for a in sample]
        require(rights[0], left[0], "right identity")
    for i, a in enumerate(sample):
        inverse = action.inv(a)
        require(_perm(action.perm(inverse), n), np.argsort(left[i]), "left inverse")
        if right is not None:
            require(_perm(right(inverse), n), np.argsort(rights[i]), "right inverse")
        for j, b in enumerate(sample):
            product = action.mul(a, b)
            require(_perm(action.perm(product), n), left[i][left[j]], "left multiplication")
            if right is not None:
                require(_perm(right(product), n), rights[j][rights[i]], "right multiplication")
                require(left[i][rights[j]], rights[j][left[i]], "left/right commutation")


@dataclass(frozen=True, eq=False, repr=False)
class FiniteGroupAction:
    """Rust regular or canonical left-coset action, with cached images."""

    _group: FiniteGroup
    _space: GroupAlgebraParityCheck
    _cache: dict[tuple[Side, int], Perm] = field(default_factory=dict, init=False)

    def __init__(self, group: _core.FiniteGroup, stabilizer: Sequence[int] | None = None):
        if not isinstance(group, _core.FiniteGroup):
            raise TypeError("group must be a FiniteGroup")
        space = GroupAlgebraParityCheck(group, (1, 1), [], stabilizer=stabilizer)
        object.__setattr__(self, "_space", space)
        object.__setattr__(self, "_group", space.group)
        object.__setattr__(self, "_cache", {})

    @classmethod
    def cyclic(cls, order: int) -> FiniteGroupAction:
        return cls(FiniteGroup.cyclic(_positive(order, "order")))

    @classmethod
    def abelian(cls, moduli: Sequence[int]) -> FiniteGroupAction:
        return cls(FiniteGroup.abelian([_positive(m, "modulus") for m in moduli]))

    @property
    def group(self) -> FiniteGroup:
        return self._group

    @property
    def stabilizer(self) -> tuple[int, ...]:
        return tuple(self._space.stabilizer)

    @property
    def degree(self) -> int:
        return self._space.degree

    @property
    def is_regular(self) -> bool:
        return self._space.is_regular

    def identity(self) -> int:
        return 0

    def _element(self, a: Any) -> int:
        a = _integer(a, "group element")
        if not 0 <= a < self.group.order:
            raise ValueError(f"group element {a} out of range")
        return a

    def mul(self, a: int, b: int) -> int:
        return self.group.mul(self._element(a), self._element(b))

    def inv(self, a: int) -> int:
        return self.group.inv(self._element(a))

    def _image(self, side: Side, a: int) -> Perm:
        key = side, self._element(a)
        if key not in self._cache:
            h = GroupAlgebraParityCheck(
                self.group, (1, 1), [(0, 0, side, [key[1]])], stabilizer=self.stabilizer
            )
            self._cache[key] = np.asarray(h.to_sparse().variable_checks, dtype=np.intp)
        return self._cache[key].copy()

    def perm(self, a: int) -> Perm:
        return self._image("L", a)

    def right_perm(self, a: int) -> Perm:
        """Right multiplication, defined only on the stabilizer's normalizer."""
        return self._image("R", a)

    def block_system_hints(self, limit: int = 1024) -> Iterator[tuple[str, Perm]]:
        """Yield distinct nontrivial projections in ascending degree order.

        Rust's normal_subgroups(limit=limit) raises ValueError if more than
        limit subgroups exist and MemoryError for group orders above 65536.
        Skip the identity subgroup and quotients G/N of order above 4096
        (Rust's MAX_TABLE_ORDER), even if the coset action has smaller degree.
        """
        hints = {}
        for normal in self.group.normal_subgroups(limit=limit):
            if len(normal) == 1 or self.group.order // len(normal) > 4096:
                continue
            q, proj = self._space.quotient(normal)
            if 1 < q.degree < self.degree:
                p = np.asarray(proj, dtype=np.intp)
                hints.setdefault(p.tobytes(), (q.degree, f"normal subgroup {normal}", p))
        for _, label, p in sorted(hints.values(), key=lambda item: item[0]):
            yield label, p

    def provenance(self) -> dict[str, np.ndarray]:
        moduli = self.group.moduli
        if moduli is None:
            data = {"kind": np.asarray("table"), "mul_table": self.group.to_mul_table()}
        else:
            data = {"kind": np.asarray("abelian"), "moduli": np.asarray(moduli, dtype=np.int64)}
        if not self.is_regular:
            data["stabilizer"] = np.asarray(self.stabilizer, dtype=np.int64)
        return data

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and self.group == other.group
            and self.stabilizer == other.stabilizer
        )

    def __repr__(self) -> str:
        return f"FiniteGroupAction({self.group!r}, stabilizer={self.stabilizer!r})"


Pair = tuple[int, int]


@dataclass(frozen=True)
class AffineAction:
    """Affine permutations x -> a*x + b modulo modulus."""

    modulus: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "modulus", _positive(self.modulus, "modulus"))

    @property
    def degree(self) -> int:
        return self.modulus

    def identity(self) -> Pair:
        return 1 % self.modulus, 0

    def _pair(self, elem: Pair) -> Pair:
        if isinstance(elem, (bytes, bytearray, memoryview)):
            raise TypeError("affine pair cannot be a byte buffer")
        a, b = elem
        a, b = _integer(a, "multiplier"), _integer(b, "offset")
        if gcd(a, self.modulus) != 1:
            raise ValueError("multiplier must be coprime to modulus")
        return a % self.modulus, b % self.modulus

    def mul(self, a: Pair, b: Pair) -> Pair:
        m, t = self._pair(a)
        n, u = self._pair(b)
        return m * n % self.modulus, (m * u + t) % self.modulus

    def inv(self, a: Pair) -> Pair:
        m, t = self._pair(a)
        inverse = pow(m, -1, self.modulus)
        return inverse, -inverse * t % self.modulus

    def perm(self, a: Pair) -> Perm:
        m, t = self._pair(a)
        image = (m * np.arange(self.modulus, dtype=np.int64) + t) % self.modulus
        return image.astype(np.intp, copy=False)

    def block_system_hints(self) -> Iterator[tuple[str, Perm]]:
        p = self.modulus
        divisors = {d for k in range(2, isqrt(p) + 1) if p % k == 0 for d in (k, p // k)}
        for d in sorted(divisors):
            yield f"divisor d={d}", np.arange(p, dtype=np.intp) % d

    def provenance(self) -> dict[str, np.ndarray]:
        return {"kind": np.asarray("affine"), "modulus": np.asarray(self.modulus, dtype=np.int64)}


Images = tuple[int, ...]


@dataclass(frozen=True)
class PermutationAction:
    """Natural action of the symmetric group on degree points."""

    degree: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "degree", _positive(self.degree, "degree"))

    def identity(self) -> Images:
        return tuple(range(self.degree))

    def mul(self, a: Sequence[int] | Perm, b: Sequence[int] | Perm) -> Images:
        return tuple(self.perm(a)[self.perm(b)].tolist())

    def inv(self, a: Sequence[int] | Perm) -> Images:
        return tuple(np.argsort(self.perm(a)).tolist())

    def perm(self, a: Sequence[int] | Perm) -> Perm:
        return _perm(a, self.degree)

    def provenance(self) -> dict[str, np.ndarray]:
        return {
            "kind": np.asarray("permutation"),
            "degree": np.asarray(self.degree, dtype=np.int64),
        }


class ActionBlock(NamedTuple):
    row: int
    col: int
    side: Side
    elems: tuple[Any, ...]


BlockInput = tuple[int, int, str, Iterable[Any]]


def _normalize(
    action: GroupAction[Any], shape: Pair, degree: int, blocks: Iterable[BlockInput]
) -> Iterator[tuple[ActionBlock, list[Perm]]]:
    # The dict retains the first representative even if parity toggles back to zero.
    merged: dict[Pair, tuple[Side, dict[bytes, tuple[Any, Perm]], set[bytes]]] = {}
    for row, col, name, elems in blocks:
        row, col = _integer(row, "block row"), _integer(col, "block column")
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            raise ValueError(f"block {(row, col)} outside block shape {shape}")
        side: Side
        if not isinstance(name, str):
            raise TypeError("block side must be a string")
        if name.lower() in ("l", "left"):
            side = "L"
            image = action.perm
        elif name.lower() in ("r", "right"):
            side = "R"
            image = getattr(action, "right_perm", None)
            if not callable(image):
                raise TypeError("action lacks a right action (right_perm)")
        else:
            raise ValueError(f"invalid block side {name!r}")

        if isinstance(elems, (bytes, bytearray, memoryview)):
            raise TypeError("block elements cannot be a byte buffer")
        entry = {}
        odd: set[bytes] = set()
        for elem in elems:
            p = _perm(image(elem), degree)
            if isinstance(action, PermutationAction):
                elem = tuple(p.tolist())
            elif isinstance(action, AffineAction):
                elem = action._pair(elem)
            elif isinstance(action, FiniteGroupAction):
                elem = int(elem)
            key = p.tobytes()
            entry.setdefault(key, (elem, p))
            odd.symmetric_difference_update((key,))
        # Rust ignores individually zero entries before reserving a side.
        if not odd:
            continue
        previous, terms, parity = merged.setdefault((row, col), (side, {}, set()))
        if previous != side:
            raise ValueError(f"cannot mix Left and Right actions in block {(row, col)}")
        for key, value in entry.items():
            terms.setdefault(key, value)
        parity ^= odd

    for (row, col), (side, terms, parity) in merged.items():
        if parity:
            surviving = [v for k, v in terms.items() if k in parity]
            yield (
                ActionBlock(row, col, side, tuple(e for e, _ in surviving)),
                [p for _, p in surviving],
            )


@dataclass(frozen=True, eq=False)
class ActionParityCheck:
    """Immutable GF(2) block matrix with ordered permutation terms.

    Construction checks each image. Use check_action separately to test the
    group laws on a chosen sample. Custom actions and their labels must have
    stable value semantics so that inversion still works after construction.
    """

    action: GroupAction[Any]
    block_shape: Pair
    blocks: tuple[ActionBlock, ...]
    degree: int
    is_term_exact: bool
    _terms: NDArray[np.int64] = field(repr=False)
    _perms: Perm = field(repr=False)

    def __init__(self, action: GroupAction[Any], block_shape: Pair, blocks: Iterable[BlockInput]):
        br, bc = block_shape
        shape = _positive(br, "block rows"), _positive(bc, "block columns")
        degree = _positive(action.degree, "degree")
        normalized = []
        terms = []
        ids: dict[bytes, int] = {}
        exact = True
        for block, images in _normalize(action, shape, degree, blocks):
            normalized.append(block)
            for p in images:
                pid = ids.setdefault(p.tobytes(), len(ids))
                terms.append((block.row, block.col, pid))
            if exact:
                for i, p in enumerate(images):
                    if any(np.any(p == q) for q in images[i + 1 :]):
                        exact = False
                        break
        table = np.asarray(terms, dtype=np.int64).reshape(-1, 3)
        table.flags.writeable = False
        perms = np.frombuffer(b"".join(ids), dtype=np.intp).reshape(-1, degree)
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "block_shape", shape)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(self, "blocks", tuple(normalized))
        object.__setattr__(self, "is_term_exact", exact)
        object.__setattr__(self, "_terms", table)
        object.__setattr__(self, "_perms", perms)

    @property
    def shape(self) -> Pair:
        return self.num_checks, self.num_variables

    @property
    def num_checks(self) -> int:
        return self.block_shape[0] * self.degree

    @property
    def num_variables(self) -> int:
        return self.block_shape[1] * self.degree

    def terms(self) -> tuple[NDArray[np.int64], Perm]:
        """Return copies of (row, col, permutation ID) triples and image rows."""
        return self._terms.copy(), self._perms.copy()

    def to_sparse(self) -> SparseParityCheck:
        """Fill CSC directly, leaving pointwise GF(2) cancellation to Rust."""
        n = self.degree
        counts = np.bincount(self._terms[:, 1], minlength=self.block_shape[1])
        offsets = np.empty(self.num_variables + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(np.repeat(counts, n), out=offsets[1:])
        rows = np.empty(len(self._terms) * n, dtype=np.int64)
        used = np.zeros_like(counts)
        for r, c, pid in self._terms:
            start = offsets[c * n] + used[c]
            rows[start : offsets[(c + 1) * n] : counts[c]] = r * n + self._perms[pid]
            used[c] += 1
        return SparseParityCheck.from_csc(*self.shape, offsets, rows)

    def to_scipy_csr(self) -> sp.csr_matrix:
        return self.to_sparse().to_scipy_csr()

    def to_scipy_csc(self) -> sp.csc_matrix:
        return self.to_sparse().to_scipy_csc()

    def to_dense(self) -> NDArray[np.uint8]:
        return self.to_sparse().to_dense()

    def transpose(self) -> ActionParityCheck:
        return ActionParityCheck(
            self.action,
            (self.block_shape[1], self.block_shape[0]),
            (
                (b.col, b.row, b.side, tuple(self.action.inv(e) for e in b.elems))
                for b in self.blocks
            ),
        )

    def term_edges(self) -> list[tuple[int, int, tuple[Pair, ...]]]:
        """Return term edges in expanded row order, if no terms overlap."""
        if not self.is_term_exact:
            raise ValueError("overlapping terms are not term-exact")
        n = self.degree
        result = []
        for r, c, pid in self._terms.tolist():
            inverse = np.argsort(self._perms[pid])
            edges = tuple((r * n + i, c * n + int(j)) for i, j in enumerate(inverse))
            result.append((r, c, edges))
        return result

    def lower(self) -> ActionParityCheck:
        """Forget labels and sides while preserving the ordered images."""
        images = [tuple(p.tolist()) for p in self._perms]
        return ActionParityCheck(
            PermutationAction(self.degree),
            self.block_shape,
            ((r, c, "L", (images[pid],)) for r, c, pid in self._terms.tolist()),
        )

    def to_group_algebra(self) -> GroupAlgebraParityCheck:
        if not isinstance(self.action, FiniteGroupAction):
            raise TypeError("conversion requires a FiniteGroupAction")
        return GroupAlgebraParityCheck(
            self.action.group, self.block_shape, self.blocks, stabilizer=self.action.stabilizer
        )

    def __eq__(self, other: object) -> bool:
        """Compare block shape and lowered terms in block and term order.

        Action classes and side labels are ignored once their images agree.
        """
        return (
            isinstance(other, ActionParityCheck)
            and self.block_shape == other.block_shape
            and np.array_equal(self._terms, other._terms)
            and np.array_equal(self._perms, other._perms)
        )


@dataclass(frozen=True, eq=False)
class Quotient:
    """A partition of the physical qubits in code order."""

    label: str
    source: str
    qubit_class: Perm
    n_classes: int

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or self.source not in (
            "normal-subgroup",
            "hint",
            "closure",
            "user",
        ):
            raise ValueError("invalid quotient label or source")
        n = _positive(self.n_classes, "n_classes")
        a = _integer_array(self.qubit_class, "qubit_class")
        if a.ndim != 1 or a.dtype.kind not in "iu":
            raise ValueError("qubit_class must be a 1D integer array")
        if a.size and (
            int(a.min()) < 0 or int(a.max()) >= n or int(a.max()) > np.iinfo(np.intp).max
        ):
            raise ValueError("qubit_class out of range")
        # Immutable backing also protects the cache against setflags(write=True).
        object.__setattr__(
            self,
            "qubit_class",
            np.frombuffer(a.astype(np.intp, copy=False).tobytes(), dtype=np.intp),
        )
        object.__setattr__(self, "n_classes", n)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Quotient)
            and self.label == other.label
            and self.source == other.source
            and self.n_classes == other.n_classes
            and np.array_equal(self.qubit_class, other.qubit_class)
        )


def _partition(values: Perm) -> Perm:
    """Renumber classes in order of first appearance."""
    _, first, inverse = np.unique(values, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse.ravel()]


def is_block_system(css_algebra: CSSAlgebra, quotient: Quotient) -> bool:
    """Check agreement of all term-induced check partitions in each sector."""
    labels = quotient.qubit_class
    if labels.shape != (css_algebra.n,) or labels.min() < 0 or labels.max() >= quotient.n_classes:
        return False
    order = css_algebra.qubit_order
    if order is None:
        canonical = labels
    else:
        canonical = np.empty_like(labels)
        canonical[order] = labels
    parts = canonical.reshape(-1, css_algebra.degree)
    if sum(np.unique(part).size for part in parts) != np.unique(labels).size:
        return False
    pushed = np.empty(css_algebra.degree, dtype=np.intp)
    for check in (css_algebra.hx, css_algebra.hz):
        rows: dict[int, Perm] = {}
        terms, perms = check.terms()
        for r, c, pid in terms:
            pushed[perms[pid]] = parts[c]
            partition = _partition(pushed)
            if not np.array_equal(rows.setdefault(int(r), partition), partition):
                return False
    return True


def _order(values: Any, size: int) -> Perm | None:
    if values is None:
        return None
    p = _perm(values, size)
    p.flags.writeable = False
    return p


def _same_order(a: Perm | None, b: Perm | None) -> bool:
    if a is None:
        return b is None or np.array_equal(b, np.arange(len(b)))
    if b is None:
        return np.array_equal(a, np.arange(len(a)))
    return np.array_equal(a, b)


@dataclass(frozen=True, eq=False)
class CSSAlgebra:
    """Two action matrices with gather orders H_code = H_canonical[rows][:, qubits].

    CSS orthogonality is checked by CSSCode, independently of this layout.
    """

    hx: ActionParityCheck
    hz: ActionParityCheck
    _qubit_order: Perm | None = field(repr=False)
    _x_check_order: Perm | None = field(repr=False)
    _z_check_order: Perm | None = field(repr=False)
    _cache: dict[int, tuple[Quotient, ...]] = field(repr=False)

    def __init__(
        self,
        hx: ActionParityCheck,
        hz: ActionParityCheck,
        *,
        qubit_order: Any = None,
        x_check_order: Any = None,
        z_check_order: Any = None,
    ):
        if not isinstance(hx, ActionParityCheck) or not isinstance(hz, ActionParityCheck):
            raise TypeError("hx and hz must be ActionParityCheck instances")
        if (
            (hx.action is not hz.action and hx.action != hz.action)
            or hx.degree != hz.degree
            or hx.block_shape[1] != hz.block_shape[1]
        ):
            raise ValueError("hx and hz must share action, degree and block column count")
        object.__setattr__(self, "hx", hx)
        object.__setattr__(self, "hz", hz)
        object.__setattr__(self, "_qubit_order", _order(qubit_order, self.n))
        object.__setattr__(self, "_x_check_order", _order(x_check_order, self.num_checks_x))
        object.__setattr__(self, "_z_check_order", _order(z_check_order, self.num_checks_z))
        object.__setattr__(self, "_cache", {})

    @property
    def action(self) -> GroupAction[Any]:
        return self.hx.action

    @property
    def degree(self) -> int:
        return self.hx.degree

    @property
    def n_col_blocks(self) -> int:
        return self.hx.block_shape[1]

    @property
    def n(self) -> int:
        return self.hx.num_variables

    @property
    def num_checks_x(self) -> int:
        return self.hx.num_checks

    @property
    def num_checks_z(self) -> int:
        return self.hz.num_checks

    @property
    def qubit_order(self) -> Perm | None:
        return None if self._qubit_order is None else self._qubit_order.copy()

    @property
    def x_check_order(self) -> Perm | None:
        return None if self._x_check_order is None else self._x_check_order.copy()

    @property
    def z_check_order(self) -> Perm | None:
        return None if self._z_check_order is None else self._z_check_order.copy()

    @classmethod
    def from_group_algebra(
        cls,
        hx: GroupAlgebraParityCheck,
        hz: GroupAlgebraParityCheck,
        *,
        qubit_order: Any = None,
        x_check_order: Any = None,
        z_check_order: Any = None,
    ) -> CSSAlgebra:
        if not isinstance(hx, _core.GroupAlgebraParityCheck) or not isinstance(
            hz, _core.GroupAlgebraParityCheck
        ):
            raise TypeError("expected two GroupAlgebraParityCheck instances")
        if (
            hx.group != hz.group
            or hx.stabilizer != hz.stabilizer
            or hx.block_shape[1] != hz.block_shape[1]
        ):
            raise ValueError("incompatible group, stabilizer or block columns")
        action = FiniteGroupAction(hx.group, stabilizer=hx.stabilizer)
        return cls(
            ActionParityCheck(action, hx.block_shape, hx.blocks),
            ActionParityCheck(action, hz.block_shape, hz.blocks),
            qubit_order=qubit_order,
            x_check_order=x_check_order,
            z_check_order=z_check_order,
        )

    def matrices(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        def expand(h: ActionParityCheck, rows: Perm | None) -> sp.csr_matrix:
            m = h.to_scipy_csr()
            if rows is not None:
                m = m[rows, :]
            if self._qubit_order is not None:
                m = m[:, self._qubit_order]
            m.sort_indices()
            return m

        return expand(self.hx, self._x_check_order), expand(self.hz, self._z_check_order)

    def to_cyclic(
        self, generator: Any | None = None, *, cosets: str = "left"
    ) -> tuple[CyclicLift, CyclicLift]:
        """Lift both checks with shared variable gathers into the code-order matrices.

        An integer on a FiniteGroupAction selects Rust label propagation. An
        explicit permutation must commute with every term and have equal-length
        cycles. For permutation lifts the generator lists are empty (no group
        labels) and cosets is only metadata.

        Automatic search maximizes lift then joint monomiality over the
        centralizer for transitive terms, or commuting cyclic translations for
        disconnected terms, plus Rust candidates for groups of order <= 4096.
        If no larger lift is found, the identity gives a lift of one. Rust's
        256 MiB base-matrix cap applies even to this fallback and exceeding
        it raises MemoryError.
        """
        if not isinstance(cosets, str) or cosets.lower() not in ("left", "right"):
            raise ValueError("cosets must be 'left' or 'right'")
        lx, lz = _canonical_lifts(self, generator, cosets.lower())

        def gather(perm: NDArray[np.int64], order: Perm | None) -> NDArray[np.int64]:
            return perm if order is None else np.argsort(order)[perm].astype(np.int64, copy=False)

        variables = gather(lx.variable_perm, self._qubit_order)
        return (
            lx._replace(
                check_perm=gather(lx.check_perm, self._x_check_order), variable_perm=variables
            ),
            lz._replace(
                check_perm=gather(lz.check_perm, self._z_check_order),
                variable_perm=variables.copy(),
            ),
        )

    def matches(self, hx: Any, hz: Any) -> bool:
        x, z = gf2.as_binary_csr(hx), gf2.as_binary_csr(hz)
        if x.shape != self.hx.shape or z.shape != self.hz.shape:
            return False
        a, b = self.matrices()
        return all(
            np.array_equal(m.indptr, n.indptr) and np.array_equal(m.indices, n.indices)
            for m, n in ((a, x), (b, z))
        )

    def dual(self) -> CSSAlgebra:
        return CSSAlgebra(
            self.hz,
            self.hx,
            qubit_order=self._qubit_order,
            x_check_order=self._z_check_order,
            z_check_order=self._x_check_order,
        )

    def term_edges(self, basis: str) -> list[tuple[int, int, tuple[Pair, ...]]]:
        """Keep canonical block coordinates and row traversal, returning edges in code indices."""
        if not isinstance(basis, str):
            raise TypeError("basis must be a string")
        if basis.lower() == "x":
            h, rows = self.hx, self._x_check_order
        elif basis.lower() == "z":
            h, rows = self.hz, self._z_check_order
        else:
            raise ValueError("basis must be x or z")
        checks = np.arange(h.num_checks) if rows is None else np.argsort(rows)
        qubits = np.arange(self.n) if self._qubit_order is None else np.argsort(self._qubit_order)
        return [
            (r, c, tuple((int(checks[i]), int(qubits[j])) for i, j in edges))
            for r, c, edges in h.term_edges()
        ]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, CSSAlgebra)
            and self.degree == other.degree
            and self.hx == other.hx
            and self.hz == other.hz
            and _same_order(self._qubit_order, other._qubit_order)
            and _same_order(self._x_check_order, other._x_check_order)
            and _same_order(self._z_check_order, other._z_check_order)
        )

    def quotients(self, *, limit: int = 256) -> list[Quotient]:
        """Find up to ``limit`` verified shared partitions.

        The search stops at ``limit`` before sorting by ``n_classes`` and label.
        A truncated search can therefore miss narrower partitions.

        Regular finite actions use normal-subgroup hints when available.
        FiniteGroupAction skips hints with quotient order |G/N| > 4096.
        Other actions and failed finite-group searches use congruence closure
        of the surviving term images up to degree 4096. Above that degree
        only verified hints are returned.
        """
        limit = _integer(limit, "limit")
        if limit <= 0 or self.degree < 2:
            return []
        if limit not in self._cache:
            self._cache[limit] = tuple(_quotients(self, limit))
        return list(self._cache[limit])

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        """Return pickle-free versioned arrays for io.save_npz."""
        return _encode(self)

    @classmethod
    def from_npz_dict(cls, d: Mapping[str, Any]) -> CSSAlgebra | None:
        """Restore checked lowered terms, upgrading only from verified provenance."""
        try:
            return _decode(cls, d)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, MemoryError) as exc:
            logging.getLogger("qec_core").warning("Ignoring invalid algebra metadata: %s", exc)
            return None

    def __reduce__(self):
        return _unpickle_css_algebra, (self.to_npz_dict(),)


def _unpickle_css_algebra(data: Mapping[str, Any]) -> CSSAlgebra:
    alg = CSSAlgebra.from_npz_dict(data)
    if alg is None:
        raise ValueError("invalid pickled CSSAlgebra")
    return alg


def _orbit_seeds(images: list[list[int]]) -> Iterator[int]:
    seen = set()
    for seed in range(len(images)):
        if seed in seen:
            continue
        yield seed
        seen.add(seed)
        orbit = [seed]
        for x in orbit:
            for y in images[x]:
                if y not in seen:
                    seen.add(y)
                    orbit.append(y)


def _pair_closure(images: list[list[int]], seed: int, x: int) -> Perm:
    # Every successful union adds one edge of a spanning forest. Propagating
    # just those edges suffices by transitivity of the equivalence relation.
    parent = list(range(len(images)))
    parent[max(seed, x)] = min(seed, x)
    pending = [(seed, x)]
    for a, b in pending:
        for u, v in zip(images[a], images[b], strict=True):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            if u != v:
                if u > v:
                    u, v = v, u
                parent[v] = u
                pending.append((u, v))
    for i, p in enumerate(parent):
        parent[i] = parent[p]
    return np.unique(np.asarray(parent, dtype=np.intp), return_inverse=True)[1].ravel()


def _closures(degree: int, perms: Perm) -> Iterator[Perm]:
    # Breadth-first quotient recursion. A pair in any orbit can be moved
    # to one with that orbit's seed by a word in these finite permutations.
    pending = deque([np.arange(degree, dtype=np.intp)])
    seen: set[bytes] = set()
    while pending:
        projection = pending.popleft()
        _, reps = np.unique(projection, return_index=True)
        n = len(reps)
        if n <= 2:
            continue
        induced = projection[perms[:, reps]]
        # Invariance under a permutation implies invariance under its inverse.
        unique = {}
        for p in induced:
            if np.argsort(p).tobytes() not in unique:
                unique[p.tobytes()] = p
        images = np.asarray(list(unique.values()), dtype=np.intp).reshape(-1, n).T.tolist()
        for seed in _orbit_seeds(images):
            for x in range(n):
                if seed == x:
                    continue
                part = _pair_closure(images, seed, x)
                if not part.any():
                    continue
                lifted = part[projection]
                key = lifted.tobytes()
                if key not in seen:
                    seen.add(key)
                    yield lifted
                    pending.append(lifted)


def _quotients(alg: CSSAlgebra, limit: int) -> list[Quotient]:
    found: dict[bytes, Quotient] = {}
    order = alg.qubit_order

    def consider(label: str, source: str, proj: Perm) -> None:
        proj = np.asarray(proj)
        if proj.shape != (alg.degree,) or proj.dtype.kind not in "iu":
            return
        proj = _partition(proj)
        count = int(proj.max()) + 1
        if not 1 < count < alg.degree:
            return
        labels = (np.arange(alg.n_col_blocks, dtype=np.intp)[:, None] * count + proj).ravel()
        if order is not None:
            labels = labels[order]
        key = _partition(labels).tobytes()
        if key not in found:
            q = Quotient(label, source, labels, count * alg.n_col_blocks)
            if is_block_system(alg, q):
                found[key] = q

    action = alg.action
    regular = False
    if isinstance(action, FiniteGroupAction):
        try:
            for label, proj in action.block_system_hints(limit=limit):
                consider(label, "normal-subgroup", proj)
            regular = action.is_regular
        except (ValueError, MemoryError):
            pass
    elif (hints := getattr(action, "block_system_hints", None)) is not None:
        for label, proj in hints():
            consider(label, "hint", proj)
            if len(found) >= limit:
                break
    if not regular and len(found) < limit:
        if alg.degree > _MAX_CLOSURE_DEGREE:
            logging.getLogger("qec_core").warning(
                "Skipping congruence closure at degree %d (limit %d), returning verified hints only",
                alg.degree,
                _MAX_CLOSURE_DEGREE,
            )
        else:
            perms = np.vstack((alg.hx.terms()[1], alg.hz.terms()[1]))
            for i, proj in enumerate(_closures(alg.degree, perms)):
                consider(f"closure {i}", "closure", proj)
                if len(found) >= limit:
                    break
    return sorted(found.values(), key=lambda q: (q.n_classes, q.label))[:limit]


def _encode(alg: CSSAlgebra) -> dict[str, np.ndarray]:
    data = {
        "alg_version": np.asarray(1, dtype=np.int64),
        "alg_degree": np.asarray(alg.degree, dtype=np.int64),
    }
    for key, order in (
        ("qubit_order", alg.qubit_order),
        ("x_check_order", alg.x_check_order),
        ("z_check_order", alg.z_check_order),
    ):
        if order is not None:
            data["alg_" + key] = order.astype(np.int64)
    action = alg.action
    # Only built-ins have a known reconstruction contract. Subclasses
    # may override their images and must round-trip via explicit terms.
    if type(action) in (FiniteGroupAction, AffineAction, PermutationAction):
        builtin = cast(FiniteGroupAction | AffineAction | PermutationAction, action)
        data.update({"alg_prov_" + k: v for k, v in builtin.provenance().items()})
    ids: dict[bytes, int] = {}
    for name, h in (("hx", alg.hx), ("hz", alg.hz)):
        data[f"alg_{name}_block_shape"] = np.asarray(h.block_shape, dtype=np.int64)
        terms, perms = h.terms()
        remap = np.asarray([ids.setdefault(p.tobytes(), len(ids)) for p in perms], dtype=np.int64)
        terms[:, 2] = remap[terms[:, 2]]
        data[f"alg_{name}_terms"] = terms
        if type(action) in (FiniteGroupAction, AffineAction):
            # One pair per surviving term: (right, element) or (a,b).
            labels = [
                (int(b.side == "R"), e) if isinstance(action, FiniteGroupAction) else e
                for b in h.blocks
                for e in b.elems
            ]
            data[f"alg_prov_{name}"] = np.asarray(labels, dtype=np.int64).reshape(-1, 2)
    data["alg_perms"] = (
        np.frombuffer(b"".join(ids), dtype=np.intp).reshape(-1, alg.degree).astype(np.int64)
    )
    return data


def _decode(cls: type[CSSAlgebra], d: Mapping[str, Any]) -> CSSAlgebra:
    prefix = "meta_alg_" if "meta_alg_version" in d else "alg_"

    def integers(key: str, ndim: int) -> np.ndarray:
        a = np.asarray(d[prefix + key])
        if (
            a.dtype.kind not in "iu"
            or a.ndim != ndim
            or (a.size and int(a.max()) > np.iinfo(np.int64).max)
        ):
            raise ValueError(f"invalid integer array {key}")
        return a.astype(np.int64, copy=False)

    if int(integers("version", 0)) != 1:
        raise ValueError("unsupported algebra version")
    degree = _positive(int(integers("degree", 0)), "degree")
    perms = integers("perms", 2)
    if perms.shape[1] != degree:
        raise ValueError("wrong permutation width")
    for p in perms:
        _perm(p, degree)
    if len({p.tobytes() for p in perms}) != len(perms):
        raise ValueError("duplicate permutations")

    shapes: dict[str, Pair] = {}
    terms: dict[str, np.ndarray] = {}
    for name in ("hx", "hz"):
        r, c = integers(name + "_block_shape", 1).tolist()
        if min(r, c) < 1 or max(r, c) * degree > np.iinfo(np.intp).max:
            raise ValueError("invalid block shape")
        shapes[name] = (r, c)
        t = integers(name + "_terms", 2)
        if t.shape[1] != 3 or np.any(t < 0) or np.any(t >= [r, c, len(perms)]):
            raise ValueError(f"invalid {name} terms")
        if len(set(map(tuple, t.tolist()))) != len(t):
            raise ValueError("duplicate term")
        terms[name] = t
    orders = {
        k: integers(k, 1)
        for k in ("qubit_order", "x_check_order", "z_check_order")
        if prefix + k in d
    }
    explicit = PermutationAction(degree)

    def lower(name: str) -> ActionParityCheck:
        return ActionParityCheck(
            explicit, shapes[name], ((r, c, "L", [perms[i]]) for r, c, i in terms[name].tolist())
        )

    lowered = cls(lower("hx"), lower("hz"), **orders)
    if prefix + "prov_kind" not in d:
        return lowered
    kind_array = np.asarray(d[prefix + "prov_kind"])
    if kind_array.shape != () or kind_array.dtype.kind != "U":
        raise ValueError("invalid provenance kind")
    kind = kind_array.item()
    action: FiniteGroupAction | AffineAction
    if kind == "permutation":
        if int(integers("prov_degree", 0)) != degree:
            raise ValueError("incorrect permutation degree")
        return lowered
    if kind == "affine":
        if int(integers("prov_modulus", 0)) != degree:
            raise ValueError("incorrect affine modulus")
        action = AffineAction(degree)
    elif kind in ("abelian", "table"):
        group = (
            FiniteGroup.abelian(integers("prov_moduli", 1).tolist())
            if kind == "abelian"
            else FiniteGroup.from_mul_table(integers("prov_mul_table", 2))
        )
        stab = integers("prov_stabilizer", 1).tolist() if prefix + "prov_stabilizer" in d else [0]
        if group.order != degree * len(stab):
            raise ValueError("inconsistent group order")
        action = FiniteGroupAction(group, stab)
    else:
        raise ValueError("unknown action provenance")

    def upgrade(name: str) -> ActionParityCheck:
        labels = integers("prov_" + name, 2)
        if labels.shape != (len(terms[name]), 2):
            raise ValueError("wrong provenance dimensions")
        blocks: list[BlockInput] = []
        for (r, c, _), (a, b) in zip(terms[name].tolist(), labels.tolist(), strict=True):
            if isinstance(action, FiniteGroupAction):
                if a not in (0, 1):
                    raise ValueError("invalid action side")
                blocks.append((r, c, "R" if a else "L", [b]))
            else:
                blocks.append((r, c, "L", [(a, b)]))
        return ActionParityCheck(action, shapes[name], blocks)

    upgraded = cls(upgrade("hx"), upgrade("hz"), **orders)
    if upgraded != lowered:
        raise ValueError("action provenance does not reproduce terms")
    return upgraded


def materialize_finite_group(
    action: GroupAction[Any], generators: Iterable[Any], *, max_order: int = 4096
) -> tuple[FiniteGroup, tuple[int, ...], dict[bytes, int]] | None:
    """Return the image group, stabilizer of zero and np.intp permutation byte indices.

    Return None if the image order exceeds min(max_order, 4096). For transitive
    images the left cosets are in point order, so no further gather is needed.
    Otherwise the coset space represents just the orbit of zero.
    """
    result = _permutation_table((action.perm(g) for g in generators), action.degree, max_order)
    if result is None:
        return None
    table, stabilizer, indices = result
    return FiniteGroup.from_mul_table(table), stabilizer, indices


def _schreier_tree(perms: list[Perm]) -> list[tuple[int, Perm, int]]:
    """BFS edges spanning the orbit of zero under the surviving terms."""
    points = [0]
    seen = {0}
    tree = []
    for u in points:
        for p in perms:
            v = int(p[u])
            if v not in seen:
                seen.add(v)
                points.append(v)
                tree.append((u, p, v))

    return tree


def _centralizer(perms: list[Perm], n: int, tree: list[tuple[int, Perm, int]]) -> Iterator[Perm]:
    """Enumerate nonidentity candidates by increasing image of zero."""
    if len(tree) != n - 1:
        # A single root does not determine a map on disconnected orbits.
        # Try translations, including ones exchanging these orbits.
        x = np.arange(n, dtype=np.intp)
        for y in range(1, n):
            tau = (x + y) % n
            if all(np.array_equal(tau[p], p[tau]) for p in perms):
                yield tau
        return

    # Propagate a batch of root images along a Schreier tree. Checking all
    # edges makes the map equivariant, hence surjective by transitivity.
    batch = max(1, (1 << 20) // n)
    for start in range(1, n, batch):
        stop = min(start + batch, n)
        images = np.empty((n, stop - start), dtype=np.intp)
        images[0] = np.arange(start, stop)
        for u, p, v in tree:
            images[v] = p[images[u]]
        for tau in images.T.copy():
            if all(np.array_equal(tau[p], p[tau]) for p in perms):
                yield tau


def _orbit_order(tau: Perm) -> tuple[int, Perm]:
    """Gather equal-length orbits in order of their least points."""
    seen = set()
    ordered = []
    length = 0
    for root in range(len(tau)):
        if root in seen:
            continue
        start = len(ordered)
        x = root
        while x not in seen:
            seen.add(x)
            ordered.append(x)
            x = int(tau[x])
        if length and len(ordered) - start != length:
            raise ValueError("generator must have uniform orbit size")
        length = len(ordered) - start
    return length, np.asarray(ordered, dtype=np.intp)


class _OrbitLift(NamedTuple):
    length: int
    order: Perm
    x_cells: dict[Pair, set[int]]
    z_cells: dict[Pair, set[int]]

    @classmethod
    def build(cls, alg: CSSAlgebra, length: int, order: Perm) -> _OrbitLift:
        positions = np.argsort(order)
        reps = order[::length]
        m = len(reps)

        def cells(h: ActionParityCheck) -> dict[Pair, set[int]]:
            # At column phase zero, a term landing at row phase k has shift -k.
            result: dict[Pair, set[int]] = {}
            for r, c, pid in h._terms.tolist():
                for j, pos in enumerate(positions[h._perms[pid, reps]].tolist()):
                    cell = result.setdefault((r * m + pos // length, c * m + j), set())
                    cell.symmetric_difference_update(((-pos) % length,))
            return result

        return cls(length, order, cells(alg.hx), cells(alg.hz))

    @property
    def monomial(self) -> bool:
        return all(
            len(cell) <= 1 for cells in (self.x_cells, self.z_cells) for cell in cells.values()
        )

    def expand(self, alg: CSSAlgebra, cosets: str) -> tuple[CyclicLift, CyclicLift]:
        # Only allocate the dense base for the winning permutation.
        m = alg.degree // self.length

        def gather(count: int) -> NDArray[np.int64]:
            return (np.arange(count, dtype=np.int64)[:, None] * alg.degree + self.order).ravel()

        variables = gather(alg.n_col_blocks)

        def lift(h: ActionParityCheck, cells: dict[Pair, set[int]]) -> CyclicLift:
            rows, cols = h.block_shape
            # Mirror Rust's 256 MiB cap on a base of Vec<i64> cells.
            if rows * cols * m * m * 3 * np.dtype(np.intp).itemsize > 256 * 1024**2:
                raise MemoryError("cyclic base exceeds Rust's 256 MiB size limit")
            blocks: list[list[list[int]]] = [[[] for _ in range(cols * m)] for _ in range(rows * m)]
            for (r, c), shifts in cells.items():
                blocks[r][c] = sorted(shifts)
            mono = all(len(shifts) <= 1 for shifts in cells.values())
            return CyclicLift(
                CyclicParityCheck(blocks, self.length),
                gather(rows),
                variables,
                [],
                [],
                cosets,
                mono,
            )

        return lift(alg.hx, self.x_cells), lift(alg.hz, self.z_cells)


def _canonical_lifts(alg: CSSAlgebra, generator: Any, cosets: str) -> tuple[CyclicLift, CyclicLift]:
    best: tuple[CyclicLift, CyclicLift] | None = None
    score = (0, False)
    searched_regular_abelian = False
    action = alg.action
    if isinstance(action, FiniteGroupAction) and (
        isinstance(generator, (int, np.integer, np.bool_))
        or (generator is None and action.group.order <= _MAX_TABLE_ORDER)
    ):
        hx, hz = alg.hx.to_group_algebra(), alg.hz.to_group_algebra()

        stacked: GroupAlgebraParityCheck | None = None

        def rust(g: int) -> tuple[CyclicLift, CyclicLift]:
            nonlocal stacked
            try:
                x = hx.to_cyclic(g, cosets=cosets)
                return x, hz.to_cyclic_with_variable_generators(x.variable_generators, x.cosets)
            except ValueError:
                # Z can link disconnected X components that need different
                # conjugates of g. Propagate over both sectors in that case.
                if stacked is None:
                    offset = alg.hx.block_shape[0]
                    stacked = GroupAlgebraParityCheck(
                        action.group,
                        (offset + alg.hz.block_shape[0], alg.n_col_blocks),
                        [
                            *alg.hx.blocks,
                            *((b.row + offset, b.col, b.side, b.elems) for b in alg.hz.blocks),
                        ],
                        stabilizer=action.stabilizer,
                    )
                labels = stacked.to_cyclic(g, cosets=cosets).variable_generators
                return (
                    hx.to_cyclic_with_variable_generators(labels, cosets),
                    hz.to_cyclic_with_variable_generators(labels, cosets),
                )

        if generator is not None:
            return rust(action._element(generator))
        # A uniform orbit size divides both degree and element order. On
        # cosets this upper bound need not be attained, so break ties by g.
        group = action.group
        bounds = [(gcd(alg.degree, group.element_order(g)), -g) for g in range(1, group.order)]
        best_g = 0
        for bound, neg_g in sorted(bounds, reverse=True):
            if (bound, True, neg_g) <= (*score, -best_g):
                break
            try:
                x, z = rust(-neg_g)
            except (ValueError, MemoryError):
                continue  # Incompatible labels, nonuniform orbits or oversized base.
            candidate = (x.check.lift, x.monomial and z.monomial)
            if (*candidate, neg_g) > (*score, -best_g):
                score, best_g, best = candidate, -neg_g, (x, z)
        if best is not None and score == (alg.degree, True):
            return best
        searched_regular_abelian = action.is_regular and group.is_abelian

    perms = list({p.tobytes(): p for h in (alg.hx, alg.hz) for p in h._perms}.values())
    if generator is not None:
        tau = _perm(generator, alg.degree)
        if any(not np.array_equal(tau[p], p[tau]) for p in perms):
            raise ValueError("generator must commute with every X and Z term")
        return _OrbitLift.build(alg, *_orbit_order(tau)).expand(alg, cosets)

    tree = _schreier_tree(perms)
    # Transitive terms generate the entire regular group. In the abelian
    # case its centralizer is exactly the group already searched above.
    skip = searched_regular_abelian and len(tree) == alg.degree - 1
    candidates = () if skip else _centralizer(perms, alg.degree, tree)
    winner = None
    for tau in candidates:
        length, order = _orbit_order(tau)
        if (length, True) <= score:
            continue
        orbit = _OrbitLift.build(alg, length, order)
        candidate = (length, orbit.monomial)
        if candidate > score:
            score, winner = candidate, orbit
            if score == (alg.degree, True):
                break
    if winner is None:
        if best is not None:
            return best
        winner = _OrbitLift.build(alg, 1, np.arange(alg.degree, dtype=np.intp))
    return winner.expand(alg, cosets)
