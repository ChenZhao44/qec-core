"""Action laws, independent expansions and ordering contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from math import gcd
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_array_equal
from qec_core import (
    ActionBlock,
    ActionParityCheck,
    AffineAction,
    FiniteGroup,
    FiniteGroupAction,
    GroupAlgebraParityCheck,
    PermutationAction,
    check_action,
)


def dihedral(n: int, cyclic: int = 1) -> FiniteGroup:
    """D_n x Z_cyclic, encoded as rotation + n*(reflection + 2*shift)."""
    a, b = np.indices((2 * n * cyclic,) * 2)
    rotation = (a + (1 - 2 * ((a // n) % 2)) * b) % n
    return FiniteGroup.from_mul_table(
        rotation + n * ((a // n + b // n) % 2) + 2 * n * ((a // (2 * n) + b // (2 * n)) % cyclic)
    )


ACTIONS = [
    FiniteGroupAction.cyclic(7),
    FiniteGroupAction.abelian([3, 4]),
    FiniteGroupAction(dihedral(4)),
    FiniteGroupAction(dihedral(6)),
    FiniteGroupAction(dihedral(3, 8), [0, 3]),
    FiniteGroupAction(FiniteGroup.cyclic(8), [0, 4]),
    FiniteGroupAction(dihedral(4), [0, 2]),
]


@pytest.mark.parametrize("action", ACTIONS)
@settings(max_examples=10, deadline=None)
@given(data=st.data())
def test_finite_laws(action: FiniteGroupAction, data):
    domain = action.group.normalizer(action.stabilizer)
    check_action(action, data.draw(st.lists(st.sampled_from(domain), max_size=6)))


@settings(deadline=None)
@given(p=st.integers(1, 40), data=st.data())
def test_affine_laws(p, data):
    units = [a for a in range(-p, p + 1) if gcd(a, p) == 1]
    elems = data.draw(st.lists(st.tuples(st.sampled_from(units), st.integers()), max_size=6))
    check_action(AffineAction(p), elems)


@settings(deadline=None)
@given(n=st.integers(1, 12), data=st.data())
def test_permutation_laws(n, data):
    check_action(
        PermutationAction(n), data.draw(st.lists(st.permutations(list(range(n))), max_size=5))
    )


class Triangle:
    """Third-party D3 action with no optional hooks."""

    degree = 3

    def identity(self):
        return (1, 0)

    def mul(self, a, b):
        return a[0] * b[0], (a[0] * b[1] + a[1]) % 3

    def inv(self, a):
        return a[0], -a[0] * a[1] % 3

    def perm(self, a):
        return (a[0] * np.arange(3, dtype=np.intp) + a[1]) % 3


def assert_lower(h: ActionParityCheck):
    lowered = h.lower()
    assert lowered == h
    assert isinstance(lowered.action, PermutationAction)
    assert all(b.side == "L" for b in lowered.blocks)
    assert_array_equal(lowered.to_dense(), h.to_dense())
    for x, y in zip(lowered.terms(), h.terms(), strict=True):
        assert_array_equal(x, y)
    if h.is_term_exact:
        assert lowered.term_edges() == h.term_edges()
    else:
        with pytest.raises(ValueError, match="term-exact"):
            lowered.term_edges()


def test_third_party():
    a = Triangle()
    check_action(a, [(s, t) for s in (-1, 1) for t in range(3)])
    h = ActionParityCheck(a, (2, 2), [(1, 0, "left", [(1, 1), (1, 0)]), (0, 1, "L", [(-1, 0)])])
    assert h.term_edges() == [
        (1, 0, ((3, 2), (4, 0), (5, 1))),
        (1, 0, ((3, 0), (4, 1), (5, 2))),
        (0, 1, ((0, 3), (1, 5), (2, 4))),
    ]
    assert_array_equal(h.to_sparse().to_dense().T, h.transpose().to_dense())
    assert_lower(h)
    with pytest.raises(TypeError, match="FiniteGroupAction"):
        h.to_group_algebra()


@settings(deadline=None)
@given(
    fault=st.sampled_from(
        [
            "identity",
            "multiplication",
            "inverse",
            "commutation",
            "bijection",
            "right multiplication",
            "right inverse",
            "right identity",
        ]
    )
)
def test_broken_actions(fault):
    a: Any = Triangle()
    if fault == "identity":
        a.identity = lambda: (1, 1)
    elif fault == "multiplication":
        a.mul = lambda x, y: x
    elif fault == "inverse":
        a.inv = lambda x: x
    elif fault == "bijection":
        a.perm = lambda x: [0, 0, 2]
    elif fault == "commutation":
        a.right_perm = lambda x: a.perm(a.inv(x))
    elif fault == "right identity":
        a.right_perm = lambda x: [1, 2, 0]
    elif fault == "right inverse":
        a.right_perm = lambda x: a.perm((1, int(x != (1, 0))))
    else:
        a.right_perm = a.perm
    with pytest.raises(ValueError, match=fault):
        check_action(a, [(1, 1), (-1, 0)])


@settings(deadline=None)
@given(action=st.sampled_from(ACTIONS), data=st.data())
def test_rust_oracle(action, data):
    blocks = []
    for r, c in data.draw(
        st.lists(st.tuples(st.integers(0, 1), st.integers(0, 2)), unique=True, max_size=6)
    ):
        side = data.draw(st.sampled_from(["L", "R"]))
        domain = (
            action.group.normalizer(action.stabilizer)
            if side == "R"
            else list(range(action.group.order))
        )
        elems = data.draw(st.lists(st.sampled_from(domain), max_size=7))
        if elems:
            blocks.append((r, c, side, [elems[0], elems[0]]))
        blocks.append((r, c, side, elems))
    h = ActionParityCheck(action, (2, 3), blocks)
    rust = GroupAlgebraParityCheck(action.group, (2, 3), blocks, stabilizer=action.stabilizer)
    expected = rust.to_scipy_csr()
    for actual in (h.to_scipy_csr(), h.to_group_algebra().to_scipy_csr(), h.to_scipy_csc().tocsr()):
        assert actual.shape == expected.shape
        assert_array_equal(actual.indptr, expected.indptr)
        assert_array_equal(actual.indices, expected.indices)
        assert_array_equal(actual.data, expected.data)
    assert (h.transpose().to_scipy_csr() != expected.T).nnz == 0
    assert h.transpose().transpose() == h
    assert h.is_term_exact == (expected.nnz == len(h.terms()[0]) * action.degree)
    assert_lower(h)


def test_collision_and_normalizer():
    a = FiniteGroupAction(dihedral(3), [3, 0])
    assert a.stabilizer == (0, 3)
    with pytest.raises(ValueError, match="normalizer"):
        a.right_perm(1)
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [0, 3])])
    assert not h.is_term_exact
    with pytest.raises(ValueError):
        h.term_edges()
    assert_array_equal(h.to_sparse().to_dense(), [[0, 0, 0], [0, 1, 1], [0, 1, 1]])
    assert (h.transpose().to_scipy_csr() != h.to_scipy_csr().T).nnz == 0
    assert_lower(h)


def test_order_and_cancellation():
    a = FiniteGroupAction(FiniteGroup.cyclic(8), [4, 0])
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [1, 5]), (0, 0, "right", [2, 0, 6, 2])])
    assert h.blocks == (ActionBlock(0, 0, "R", (2, 0)),)
    assert ActionParityCheck(a, (1, 1), [(0, 0, "L", [1, 5])]).blocks == ()
    with pytest.raises(ValueError, match="mix"):
        ActionParityCheck(a, (1, 1), [(0, 0, "L", [1]), (0, 0, "L", [5]), (0, 0, "R", [0])])
    gross = FiniteGroupAction.abelian([12, 6])
    h = ActionParityCheck(gross, (1, 2), [(0, 1, "L", [54, 5]), (0, 0, "L", [4]), (0, 1, "L", [4])])
    assert h.blocks[0].elems == (54, 5, 4)
    assert_array_equal(h.terms()[0], [[0, 1, 0], [0, 1, 1], [0, 1, 2], [0, 0, 2]])
    assert h != ActionParityCheck(gross, (1, 2), [(0, 1, "L", [4, 5, 54]), (0, 0, "L", [4])])
    assert_lower(h)


@pytest.mark.parametrize(
    ("p", "f", "g"),
    [
        (
            96,
            [(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)],
            [(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)],
        ),
        (
            768,
            [(763, 435), (679, 69), (397, 330), (61, 18), (697, 612), (373, 246)],
            [(289, 496), (257, 640), (625, 200), (41, 524), (193, 672), (449, 672)],
        ),
    ],
)
def test_kasai_apm(p, f, g):
    # Table A1 (arXiv:2604.16209) and Table 1 (arXiv:2601.08824).
    action = AffineAction(p)
    x = np.arange(p)
    for z in (False, True):
        blocks = []
        expected = []
        for r in range(3):
            for half, maps in enumerate((g, f) if z else (f, g)):
                for k, (a, b) in enumerate(maps):
                    c = half * 6 + (r + (-k if z else k)) % 6
                    blocks.append((r, c, "L", [(a, b) if z else action.inv((a, b))]))
                    y = (a * x + b) % p
                    rows, cols = (y, x) if z else (x, y)
                    expected.append((r * p + rows, c * p + cols))
        h = ActionParityCheck(action, (3, 12), blocks).to_scipy_csr()
        assert h.nnz == 36 * p
        for rows, cols in expected:
            assert np.all(h[rows, cols] == 1)


def test_metadata_and_hints():
    a = FiniteGroupAction.cyclic(12)
    assert a == FiniteGroupAction(FiniteGroup.cyclic(12), [0])
    assert a.is_regular and "stabilizer" not in a.provenance()
    assert_array_equal(a.provenance()["moduli"], [12])
    for action in (a, AffineAction(12)):
        hints = list(action.block_system_hints())
        assert [len(set(proj)) for _, proj in hints] == [2, 3, 4, 6]
        for _, proj in hints:
            assert_array_equal(proj, np.arange(12) % len(set(proj)))
    table = ACTIONS[4].provenance()
    assert table["mul_table"].dtype == np.uint32
    assert_array_equal(table["stabilizer"], [0, 3])
    assert AffineAction(1).inv((0, 0)) == (0, 0)
    assert PermutationAction(3).provenance()["degree"] == 3
    assert AffineAction(3).provenance()["modulus"] == 3


@pytest.mark.parametrize("order", [5000, 10000])
def test_large_cyclic_hints(order):
    hints = FiniteGroupAction.cyclic(order).block_system_hints()
    degrees = [int(p.max()) + 1 for _, p in hints]
    assert degrees == [d for d in range(2, 4097) if order % d == 0]


def test_large_abelian_hints():
    action = FiniteGroupAction.abelian([72, 72])
    hints = list(action.block_system_hints())
    # Sum gcd(i, j) over divisors i, j of 72, excluding the trivial and whole subgroup.
    assert len(hints) == len({p.tobytes() for _, p in hints}) == 849
    assert all(p.shape == (5184,) and 1 <= p.max() < 4096 for _, p in hints)


def test_large_group_small_coset_hints():
    action = FiniteGroupAction(FiniteGroup.cyclic(8192), range(0, 8192, 8))
    assert action.degree == 8
    projections = [p.tolist() for _, p in action.block_system_hints()]
    assert projections == [(np.arange(8) % d).tolist() for d in (2, 4)]


def test_hint_limits():
    with pytest.raises(ValueError):
        list(FiniteGroupAction.cyclic(12).block_system_hints(limit=5))
    with pytest.raises(MemoryError):
        list(FiniteGroupAction.cyclic(65537).block_system_hints())


def test_structural_equality():
    a = FiniteGroupAction.cyclic(4)
    assert a != FiniteGroupAction(a.group, [0, 2])
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [1])])
    other_image = ActionParityCheck(a, (1, 1), [(0, 0, "L", [2])])
    other_shape = ActionParityCheck(a, (1, 2), h.blocks)
    assert_array_equal(h.terms()[0], other_image.terms()[0])
    assert h != other_image
    assert h != other_shape
    assert h == ActionParityCheck(a, (1, 1), [(0, 0, "R", [1])])


def test_third_term_overlaps_only_first():
    a = PermutationAction(4)
    terms = [a.identity(), (2, 3, 0, 1), (0, 1, 3, 2)]
    assert ActionParityCheck(a, (1, 1), [(0, 0, "L", terms[:2])]).is_term_exact
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", terms)])
    assert not h.is_term_exact
    assert h.terms()[0].shape == (3, 3)
    with pytest.raises(ValueError, match="term-exact"):
        h.term_edges()


def test_first_representative_and_label_types():
    a = FiniteGroupAction.cyclic(8)
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [2, np.int64(0), 2, 6])])
    assert h.blocks[0].elems == (0, 6)
    assert type(h.blocks[0].elems[0]) is int
    coset = FiniteGroupAction(a.group, [0, 4])
    h = ActionParityCheck(coset, (1, 1), [(0, 0, "L", [2, 0, 2, 6])])
    assert h.blocks[0].elems == (2, 0)
    h = ActionParityCheck(AffineAction(7), (1, 1), [(0, 0, "L", [(-1, -1)])])
    assert h.blocks[0].elems == ((6, 6),)


@pytest.mark.parametrize("name", ["l", "r", "LEFT", "RiGhT"])
def test_case_insensitive_sides(name):
    h = ActionParityCheck(FiniteGroupAction.cyclic(3), (1, 1), [(0, 0, name, [1])])
    assert h.blocks[0].side == name[0].upper()


def test_side_errors():
    a = FiniteGroupAction.cyclic(3)
    invalid: Any = b"L"
    with pytest.raises(TypeError):
        ActionParityCheck(a, (1, 1), [(0, 0, invalid, [1])])
    with pytest.raises(ValueError):
        ActionParityCheck(a, (1, 1), [(0, 0, "other", [1])])


@pytest.mark.parametrize("buffer", [bytes, bytearray, memoryview])
def test_byte_buffers(buffer):
    values = buffer(bytes([1, 0]))
    with pytest.raises(TypeError):
        PermutationAction(2).perm(values)
    with pytest.raises(TypeError):
        AffineAction(2).perm(values)
    with pytest.raises(TypeError):
        ActionParityCheck(FiniteGroupAction.cyclic(2), (1, 1), [(0, 0, "L", values)])


def test_masked_permutation():
    with pytest.raises(TypeError):
        PermutationAction(2).perm(np.ma.array([1, 0], mask=[True, False]))


def test_numeric_provenance_and_wide_affine_products():
    a = AffineAction(65537)
    image = a.perm((-1, -1))
    assert image.dtype == np.intp
    assert_array_equal(image, np.arange(65536, -1, -1))
    for value in (a.provenance()["modulus"], PermutationAction(2).provenance()["degree"]):
        assert isinstance(value, np.ndarray)
        assert value.shape == () and value.dtype == np.int64


def test_defensive_copies():
    a = FiniteGroupAction.cyclic(3)
    for method in (a.perm, a.right_perm):
        method(1)[:] = 0
        assert_array_equal(method(1), [1, 2, 0])
    p = np.array([1, 2, 0])
    h = ActionParityCheck(PermutationAction(3), (1, 1), [(0, 0, "L", [p])])
    p[:] = 0
    for arr in h.terms():
        arr[:] = 0
    assert h.blocks[0].elems == ((1, 2, 0),)
    assert h.transpose().transpose() == h
    with pytest.raises(FrozenInstanceError):
        h.degree = 4  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.parametrize("bad", [True, np.bool_(False), 0, -1, 1.5])
def test_invalid_degree(bad):
    a = Triangle()
    a.degree = bad
    for constructor in (AffineAction, PermutationAction):
        with pytest.raises((TypeError, ValueError)):
            constructor(bad)
    with pytest.raises((TypeError, ValueError)):
        check_action(a, [])
    with pytest.raises((TypeError, ValueError)):
        ActionParityCheck(Triangle(), (bad, 1), [])


@pytest.mark.parametrize(
    "p", [[True, 0], [1, 1], [-1, 0], [0, 2], [[0, 1]], [0.0, 1.0], [1], np.array([False, True])]
)
def test_bad_perms(p):
    with pytest.raises(ValueError):
        PermutationAction(2).perm(p)
    a: Any = Triangle()
    a.degree = 2
    a.perm = lambda _: p
    with pytest.raises(ValueError):
        ActionParityCheck(a, (1, 1), [(0, 0, "L", [0])])


def test_bad_inputs():
    with pytest.raises(TypeError):
        FiniteGroupAction(None)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError):
        FiniteGroupAction(FiniteGroup.cyclic(6), [0, 1])
    for bad in (True, -1, 6):
        with pytest.raises((TypeError, ValueError)):
            FiniteGroupAction.cyclic(6).perm(bad)
    for elem in [(True, 0), (1, False), (2, 1), (1, 2, 3)]:
        with pytest.raises((TypeError, ValueError)):
            AffineAction(6).perm(elem)  # pyright: ignore[reportArgumentType]
    for action in (AffineAction(2), PermutationAction(2)):
        with pytest.raises(TypeError, match="right_perm"):
            ActionParityCheck(action, (1, 1), [(0, 0, "R", [])])
    for block in [(0, 0, "X", []), (-1, 0, "L", []), (0, 1, "L", []), (True, 0, "L", [])]:
        with pytest.raises((ValueError, TypeError)):
            ActionParityCheck(Triangle(), (1, 1), [block])
