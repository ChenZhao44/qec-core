"""Shared validation and bounded permutation-group enumeration."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

Perm = NDArray[np.intp]
_MAX_TABLE_ORDER = 4096


def _integer(x: Any, name: str) -> int:
    if isinstance(x, (bool, np.timedelta64)) or not isinstance(x, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {x!r}")
    return int(x)


def _positive(x: Any, name: str) -> int:
    n = _integer(x, name)
    if n < 1:
        raise ValueError(f"{name} must be positive, got {n}")
    return n


def _integer_array(values: Any, name: str) -> np.ndarray:
    if isinstance(values, (bytes, bytearray, memoryview, np.ma.MaskedArray)):
        raise TypeError(f"{name} cannot be a byte buffer or masked array")
    # Avoid silently promoting a mixed list of bools and ints to integer dtype.
    if not isinstance(values, np.ndarray):
        if not isinstance(values, Sequence) or any(
            isinstance(x, (bool, np.timedelta64)) or not isinstance(x, (int, np.integer))
            for x in values
        ):
            raise ValueError(f"{name} must be an integer sequence")
    return np.asarray(values)


def _perm(values: Any, degree: int) -> Perm:
    p = _integer_array(values, "permutation")
    if p.shape != (degree,) or p.dtype.kind not in "iu":
        raise ValueError(f"expected a 1D integer permutation of length {degree}")
    if int(p.min()) < 0 or int(p.max()) >= degree:
        raise ValueError(f"permutation entries must be in 0..{degree - 1}")
    result = p.astype(np.intp, copy=True)
    if not np.bincount(result, minlength=degree).all():
        raise ValueError("permutation must be a bijection")
    return result


def _permutation_table(
    perms: Iterable[Sequence[int] | NDArray[Any]], degree: int | None, max_order: int
) -> tuple[NDArray[np.int64], tuple[int, ...], dict[bytes, int]] | None:
    limit = min(_positive(max_order, "max_order"), _MAX_TABLE_ORDER)
    if degree is not None:
        degree = _positive(degree, "degree")
    generators: dict[bytes, Perm] = {}
    for values in perms:
        if degree is None:
            degree = _positive(len(values), "degree")
        p = _perm(values, degree)
        generators[p.tobytes()] = p
        if len(generators) > limit:
            return None
    if degree is None:
        raise ValueError("degree is required without generators")

    identity = np.arange(degree, dtype=np.intp)
    elements = [identity]
    indices = {identity.tobytes(): 0}
    # Record the BFS tree and the action of each generator on the group.
    parents: list[tuple[int, int]] = []
    transitions: list[list[int]] = [[] for _ in generators]
    for i, q in enumerate(elements):
        for j, g in enumerate(generators.values()):
            product = g[q]
            k = indices.setdefault(product.tobytes(), len(elements))
            if k == len(elements):
                if k == limit:
                    return None
                elements.append(product)
                parents.append((j, i))
            transitions[j].append(k)

    # If p = g q, the entire row p*x follows from g*(q*x). This avoids
    # composing degree-sized permutations for all |G|^2 table entries.
    n = len(elements)
    order = sorted(range(n), key=lambda i: (elements[i][0], i != 0))
    rank = np.argsort(order)
    table = np.empty((n, n), dtype=np.int64)
    table[0] = np.arange(n)
    rows = rank[np.asarray(transitions, dtype=np.intp).reshape(-1, n)[:, order]]
    for i, (j, parent) in enumerate(parents, 1):
        table[rank[i]] = rows[j, table[rank[parent]]]
    stabilizer = tuple(i for i, k in enumerate(order) if elements[k][0] == 0)
    return table, stabilizer, {elements[k].tobytes(): i for i, k in enumerate(order)}
