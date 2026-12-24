"""Binary block matrices built from column-vector group actions (M[perm[c], c] = 1)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from math import gcd, isqrt
from typing import Any, Literal, NamedTuple, Protocol, TypeVar

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import _core
from .graph import FiniteGroup, GroupAlgebraParityCheck, SparseParityCheck

__all__ = [
    "ActionBlock",
    "ActionParityCheck",
    "AffineAction",
    "FiniteGroupAction",
    "GroupAction",
    "Perm",
    "PermutationAction",
    "check_action",
]

Perm = NDArray[np.intp]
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


def _integer(x: Any, name: str) -> int:
    if isinstance(x, (bool, np.timedelta64)) or not isinstance(x, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {x!r}")
    return int(x)


def _positive(x: Any, name: str) -> int:
    n = _integer(x, name)
    if n < 1:
        raise ValueError(f"{name} must be positive, got {n}")
    return n


def _perm(values: Any, degree: int) -> Perm:
    if isinstance(values, (bytes, bytearray, memoryview, np.ma.MaskedArray)):
        raise TypeError("permutation cannot be a byte buffer or masked array")
    # Avoid silently promoting a mixed list of bools and ints to integer dtype.
    if not isinstance(values, np.ndarray):
        if not isinstance(values, Sequence) or any(
            isinstance(x, (bool, np.timedelta64)) or not isinstance(x, (int, np.integer))
            for x in values
        ):
            raise ValueError("permutation must be an integer sequence")
    p = np.asarray(values)
    if p.shape != (degree,) or p.dtype.kind not in "iu":
        raise ValueError(f"expected a 1D integer permutation of length {degree}")
    if int(p.min()) < 0 or int(p.max()) >= degree:
        raise ValueError(f"permutation entries must be in 0..{degree - 1}")
    result = p.astype(np.intp, copy=True)
    if not np.bincount(result, minlength=degree).all():
        raise ValueError("permutation must be a bijection")
    return result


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

    def _element(self, a: int) -> int:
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
            isinstance(other, FiniteGroupAction)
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
