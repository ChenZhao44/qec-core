"""Action laws, independent expansions and ordering contracts."""

from __future__ import annotations

import pickle
import zipfile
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
    CSSAlgebra,
    CSSCode,
    FiniteGroup,
    FiniteGroupAction,
    GroupAlgebraParityCheck,
    PermutationAction,
    Quotient,
    check_action,
    io,
    is_block_system,
    materialize_finite_group,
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


KASAI = {
    p: (f, g)
    for p, f, g in [
        (
            96,
            [(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)],
            [(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)],
        ),
        (
            192,
            [(77, 131), (145, 68), (133, 33), (37, 57), (37, 57), (49, 60)],
            [(169, 138), (157, 135), (125, 143), (145, 148), (121, 78), (121, 126)],
        ),
        (
            384,
            [(337, 212), (257, 288), (37, 105), (229, 249), (145, 132), (157, 39)],
            [(37, 201), (1, 96), (181, 13), (5, 33), (277, 261), (361, 282)],
        ),
        (
            768,
            [(763, 435), (679, 69), (397, 330), (61, 18), (697, 612), (373, 246)],
            [(289, 496), (257, 640), (625, 200), (41, 524), (193, 672), (449, 672)],
        ),
    ]
}


@pytest.mark.parametrize("p", KASAI)
def test_kasai_apm(p):
    f, g = KASAI[p]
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


def kasai(p: int) -> CSSAlgebra:
    # qec-codes KasaiCode.p96_d12, p192_d16, p384_d22 and p768_d48. Their X maps act on rows.
    f, g = KASAI[p]
    a = AffineAction(p)
    x = ActionParityCheck(
        a,
        (3, 12),
        (
            (r, c, "L", [a.inv((f + g)[c // 6 * 6 + (c - r) % 6])])
            for r in range(3)
            for c in range(12)
        ),
    )
    z = ActionParityCheck(
        a,
        (3, 12),
        ((r, c, "L", [(g + f)[c // 6 * 6 + (r - c) % 6]]) for r in range(3) for c in range(12)),
    )
    return CSSAlgebra(x, z)


@pytest.mark.parametrize("p,count,hints", [(96, 10, 10), (768, 28, 16)])
def test_kasai_quotients(p, count, hints):
    alg = kasai(p)
    assert not alg._cache
    qs = alg.quotients()
    assert len(qs) == count
    assert sum(q.source == "hint" for q in qs) == hints
    assert all(is_block_system(alg, q) for q in qs)
    assert len({q.qubit_class.tobytes() for q in qs}) == count
    assert alg.quotients()[0] is qs[0]


def two_block(group, stabilizer=None):
    return GroupAlgebraParityCheck.two_block(group, [0, 1, 2], [1, 4], stabilizer=stabilizer)


def interleaved():
    x, z = two_block(FiniteGroup.cyclic(12))
    return CSSAlgebra.from_group_algebra(
        x,
        z,
        qubit_order=np.arange(24).reshape(2, 12).T.ravel(),
        x_check_order=np.roll(np.arange(12), 3),
        z_check_order=np.roll(np.arange(12), -1),
    )


def test_css_orders_and_edges():
    alg = interleaved()
    x, z = alg.matrices()
    for basis, m, h, order in (
        ("X", x, alg.hx, alg.x_check_order),
        ("z", z, alg.hz, alg.z_check_order),
    ):
        assert m.has_canonical_format and m.dtype == np.uint8
        assert order is not None
        assert_array_equal(m.toarray(), h.to_dense()[order][:, alg.qubit_order])
        edges = [edge for _, _, term in alg.term_edges(basis) for edge in term]
        assert len(edges) == m.nnz
        assert set(edges) == set(zip(*m.nonzero(), strict=True))
    assert alg.matches(x, z)
    assert alg.dual().matches(z, x)
    assert alg.dual().dual() == alg
    assert alg.qubit_order is not None
    alg.qubit_order[:] = 0
    assert alg.matches(x, z)
    assert CSSAlgebra(alg.hx, alg.hz) == CSSAlgebra(
        alg.hx, alg.hz, qubit_order=np.arange(24), x_check_order=np.arange(12)
    )
    assert alg != CSSAlgebra(alg.hx, alg.hz)
    with pytest.raises(ValueError):
        alg.term_edges("Y")
    with pytest.raises(FrozenInstanceError):
        alg.hx = alg.hz  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ValueError):
        CSSAlgebra(alg.hx, alg.hz, z_check_order=[0] * 12)
    with pytest.raises(ValueError):
        CSSAlgebra(alg.hx, alg.hz.lower())
    with pytest.raises(ValueError):
        CSSAlgebra(alg.hx, ActionParityCheck(alg.action, (1, 1), []))
    with pytest.raises(ValueError):
        CSSAlgebra.from_group_algebra(
            two_block(dihedral(6))[0], two_block(FiniteGroup.cyclic(12))[1]
        )
    for q in alg.quotients():
        assert is_block_system(alg, q)
        assert np.all(q.qubit_class[::2] < q.n_classes // 2)
        assert np.all(q.qubit_class[1::2] >= q.n_classes // 2)


def test_code_algebra():
    class Child(CSSCode):
        pass

    alg = interleaved()
    x, z = alg.matrices()
    code = Child.from_algebra(alg, name="example")
    assert isinstance(code, Child) and code.algebra is alg
    assert CSSCode.from_any(alg).algebra == alg
    assert code.dual().algebra == alg.dual()
    with pytest.raises(ValueError, match="algebra"):
        CSSCode(z, x, algebra=alg)
    assert CSSCode(z, x, algebra=alg, validate=False).algebra is alg
    for a, b in [(x[:-1], z), (x, z[:-1]), (x[:, :-1], z[:, :-1])]:
        with pytest.raises(ValueError, match="dimensions"):
            CSSCode(a, b, algebra=alg, validate=False)
    with pytest.raises(TypeError):
        CSSCode(x, z, algebra=object())  # pyright: ignore[reportArgumentType]
    with pytest.raises(AttributeError):
        code.algebra = None  # pyright: ignore[reportAttributeAccessIssue]


def test_quotient_validation():
    labels = np.array([2, 0, 1], dtype=np.intp)
    q = Quotient("p", "user", labels, 3)
    labels[:] = 1
    assert not q.qubit_class.flags.writeable
    assert q == Quotient("p", "user", np.array([2, 0, 1]), 3)
    assert q != Quotient("other", "user", q.qubit_class, 3)
    assert not is_block_system(interleaved(), q)
    for a, n in [([0], 0), ([0], True), ([False], 1), ([1.0], 2), ([[0]], 1), ([-1], 2), ([2], 2)]:
        with pytest.raises((TypeError, ValueError)):
            Quotient("p", "user", np.asarray(a), n)


def test_dihedral_quotients():
    group = dihedral(12)
    x, z = two_block(group)
    alg = CSSAlgebra.from_group_algebra(x, z)
    expected = set()
    for normal in group.normal_subgroups(limit=256):
        if 1 < len(normal) < group.order:
            h, p = x.quotient(normal)
            expected.add(tuple(np.r_[p, p + h.degree]))
    qs = alg.quotients()
    assert {tuple(q.qubit_class) for q in qs} == expected
    assert all(q.source == "normal-subgroup" and is_block_system(alg, q) for q in qs)
    assert qs == sorted(qs, key=lambda q: (q.n_classes, q.label))
    assert alg.quotients(limit=0) == []
    assert len(alg.quotients(limit=1)) == 1
    assert alg.quotients(limit=1)[0].source == "closure"


def test_conjugate_partitions():
    alg = CSSAlgebra.from_group_algebra(*two_block(dihedral(6)))
    # Left cosets of <s> and <r^2 s>. Right multiplication by r or r^4
    # sends the second partition onto the first, up to label renaming.
    i = np.arange(12)
    a = i % 6
    b = (i - 2 * (i // 6)) % 6
    assert is_block_system(alg, Quotient("conjugate", "user", np.r_[a, 6 + b], 12))
    assert not is_block_system(alg, Quotient("shared", "user", np.r_[a, 6 + a], 12))
    assert not is_block_system(alg, Quotient("spanning", "user", np.r_[a, b], 6))


def test_both_sectors_required():
    a = PermutationAction(4)
    x = ActionParityCheck(a, (1, 1), [(0, 0, "L", [a.identity()])])
    z = ActionParityCheck(a, (1, 1), [(0, 0, "L", [a.identity(), (0, 2, 1, 3)])])
    q = Quotient("test", "user", np.array([0, 0, 1, 1]), 2)
    assert is_block_system(CSSAlgebra(x, x), q)
    assert not is_block_system(CSSAlgebra(x, z), q)
    assert not is_block_system(CSSAlgebra(z, x), q)


def test_orbit_seeds_and_recursion():
    a = PermutationAction(6)
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [(1, 0, 3, 2, 5, 4)])])
    alg = CSSAlgebra(h, h)
    parts = {tuple(q.qubit_class) for q in alg.quotients()}
    assert (0, 1, 2, 3, 4, 4) in parts
    assert (0, 0, 1, 1, 2, 2) in parts
    assert len(alg.quotients(limit=2)) == 2


def test_boundary_hint():
    assert any(p.max() == 4095 for _, p in FiniteGroupAction.cyclic(8192).block_system_hints())


def test_degree_one(tmp_path):
    h = ActionParityCheck(PermutationAction(1), (1, 2), [])
    alg = CSSAlgebra(h, h)
    assert alg.quotients() == []
    assert CSSAlgebra.from_npz_dict(alg.to_npz_dict()) == alg
    assert not io.load_npz_meta(CSSCode.from_algebra(alg).to_npz(tmp_path / "one.npz"))


@pytest.mark.parametrize(
    "kind", ["abelian", "dihedral", "coset", "affine", "interleaved", "custom", "permutation"]
)
def test_persistence(kind, tmp_path):
    if kind == "custom":

        class Local(Triangle):
            pass

        h = ActionParityCheck(Local(), (1, 2), [(0, c, "L", [(1, 1)]) for c in range(2)])
        alg = CSSAlgebra(h, h)
    elif kind == "affine":
        alg = kasai(96)
    elif kind == "interleaved":
        alg = interleaved()
    elif kind == "permutation":
        layout = interleaved()
        alg = CSSAlgebra(layout.hx.lower(), layout.hz.lower())
    else:
        group = FiniteGroup.abelian([3, 4]) if kind == "abelian" else dihedral(6)
        alg = CSSAlgebra.from_group_algebra(*two_block(group, [0, 3] if kind == "coset" else None))
    data = alg.to_npz_dict()
    assert all(isinstance(a, np.ndarray) and a.dtype.kind in "iuU" for a in data.values())
    assert CSSAlgebra.from_npz_dict({"meta_" + k: v for k, v in data.items()}) == alg
    code = CSSCode.from_algebra(alg)
    path = code.to_npz(tmp_path / "code.npz")
    restored = CSSCode.from_npz(path)
    assert restored.algebra is not None and restored.algebra == alg
    assert type(restored.algebra.action) is (
        PermutationAction if kind == "custom" else type(alg.action)
    )
    assert restored.fingerprint() == code.fingerprint()
    assert not io.load_npz_meta(code.to_npz(path, include_algebra=False))
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        result = pickle.loads(pickle.dumps(alg, protocol=protocol))
        assert result == alg
        assert type(result.action) is type(restored.algebra.action)


@pytest.mark.parametrize(
    "key",
    [
        "columns",
        "alg_perms",
        "alg_hx_terms",
        "alg_hz_terms",
        "alg_version",
        "alg_degree",
        "alg_prov_hx",
        "alg_qubit_order",
        "object",
    ],
)
def test_corrupt_metadata(tmp_path, caplog, key):
    alg = interleaved()
    x, z = alg.matrices()
    data = alg.to_npz_dict()
    if key == "columns":
        x, z = x[:, ::-1], z[:, ::-1]
    elif key == "alg_perms":
        data[key][0, 0] = data[key][0, 1]
    elif key == "alg_hx_terms":
        data[key][0, 2] = len(data["alg_perms"])
    elif key == "alg_hz_terms":
        data[key][0, 1] = -1
    elif key == "alg_version":
        data[key] = np.asarray(True)
    elif key == "alg_degree":
        data[key] = np.asarray([alg.degree])
    elif key == "alg_prov_hx":
        data[key][0, 1] = 7
    elif key == "alg_qubit_order":
        data[key] = data[key].astype(float)
    path = tmp_path / "bad.npz"
    if key == "object":
        np.savez(
            path,
            Hx=x.toarray(),
            Hz=z.toarray(),
            meta_alg_version=1,
            meta_alg_perms=np.asarray([{}]),
            meta_other=np.asarray([{}]),
        )
        assert set(io.load_npz_meta(path, prefix="alg_")) == {"alg_version"}
        assert "meta_other" not in caplog.text
        assert set(io.load_npz_meta(path)) == {"alg_version"}
        assert "meta_other" in caplog.text
    else:
        io.save_npz(path, x, z, **data)
    code = CSSCode.from_npz(path, validate=False)
    assert code.algebra is None and code.is_orthogonal()
    assert "qec_core" in caplog.text


def test_metadata_rejects_objects(tmp_path):
    x, z = interleaved().matrices()
    with pytest.raises(TypeError, match="object"):
        io.save_npz(tmp_path / "bad.npz", x, z, extra={"value": 1})


def test_custom_hints_are_verified_and_deduplicated():
    class Hints(PermutationAction):
        def block_system_hints(self):
            yield "invalid", np.array([0, 0, 1, 1])
            yield "parity", np.array([1, 0, 1, 0])
            yield "duplicate", np.array([0, 1, 0, 1])

    a = Hints(4)
    h = ActionParityCheck(a, (1, 1), [(0, 0, "L", [a.identity(), (1, 2, 3, 0)])])
    alg = CSSAlgebra(h, h)
    assert alg.quotients() == [Quotient("parity", "hint", np.array([0, 1, 0, 1]), 2)]


def test_corrupt_unused_permutation(caplog):
    data = interleaved().to_npz_dict()
    data["alg_perms"] = np.vstack([data["alg_perms"], np.zeros(12, dtype=np.int64)])
    assert CSSAlgebra.from_npz_dict(data) is None
    assert "bijection" in caplog.text


def test_member_crc_failure_preserves_matrices(tmp_path, caplog):
    code = CSSCode.from_algebra(interleaved())
    path = tmp_path / "crc.npz"
    assert code.algebra is not None
    # np.savez stores each member uncompressed. Damage one payload byte
    # while keeping its header, the ZIP directory and both matrices intact.
    arrays: dict[str, Any] = {"meta_" + k: v for k, v in code.algebra.to_npz_dict().items()}
    np.savez(path, Hx=code.hx_dense, Hz=code.hz_dense, **arrays)
    with zipfile.ZipFile(path) as archive:
        payload = archive.read("meta_alg_perms.npy")
    raw = bytearray(path.read_bytes())
    raw[raw.index(payload) + len(payload) - 1] ^= 1
    path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() == "meta_alg_perms.npy"
    restored = CSSCode.from_npz(path)
    assert restored.algebra is None
    assert restored.fingerprint() == code.fingerprint()
    assert "Skipping meta_alg_perms" in caplog.text


def test_unsupported_metadata_compression_preserves_matrices(tmp_path, caplog):
    code = CSSCode.from_algebra(interleaved())
    path = code.to_npz(tmp_path / "compression.npz")
    member = "meta_alg_perms.npy"
    with zipfile.ZipFile(path) as archive:
        local = archive.getinfo(member).header_offset
    raw = bytearray(path.read_bytes())
    # The filename follows the 46-byte fixed central directory header.
    central = raw.rindex(member.encode()) - 46
    assert raw[central : central + 4] == b"PK\x01\x02"
    # Set the compression method to 65535 in both headers for this member only.
    raw[local + 8 : local + 10] = raw[central + 10 : central + 12] = b"\xff\xff"
    path.write_bytes(raw)
    with zipfile.ZipFile(path) as archive, pytest.raises(NotImplementedError):
        archive.read(member)
    restored = CSSCode.from_npz(path)
    assert restored.algebra is None
    assert restored.fingerprint() == code.fingerprint()
    assert "Skipping meta_alg_perms" in caplog.text


def test_legacy_css_pickle(tmp_path):
    code = CSSCode(*interleaved().matrices())
    del code.__dict__["_algebra"]
    restored = pickle.loads(pickle.dumps(code))
    assert restored.algebra is None
    assert restored.dual().algebra is None
    path = restored.to_npz(tmp_path / "legacy.npz")
    assert not io.load_npz_meta(path)
    assert CSSCode.from_npz(path).fingerprint() == code.fingerprint()


def test_legacy_subclass_from_npz(tmp_path):
    class Legacy(CSSCode):
        def __init__(
            self,
            hx,
            hz,
            *,
            lx=None,
            lz=None,
            name=None,
            metadata=None,
            validate=True,
            require_dual_logicals=True,
        ):
            super().__init__(
                hx,
                hz,
                lx=lx,
                lz=lz,
                name=name,
                metadata=metadata,
                validate=validate,
                require_dual_logicals=require_dual_logicals,
            )

    code = CSSCode(*interleaved().matrices())
    loaded = Legacy.from_npz(code.to_npz(tmp_path / "plain.npz"))
    assert isinstance(loaded, Legacy) and loaded.algebra is None
    assert loaded.fingerprint() == code.fingerprint()


def test_large_degree_closure_guard(monkeypatch, caplog):
    def unexpected(*args):
        pytest.fail("closure attempted above degree limit")

    monkeypatch.setattr("qec_core.algebra._closures", unexpected)
    for action in (FiniteGroupAction.cyclic(70000), AffineAction(8192)):
        h = ActionParityCheck(action, (1, 1), [])
        alg = CSSAlgebra(h, h)
        qs = alg.quotients()
        assert str(action.degree) in caplog.text
        if isinstance(action, AffineAction):
            assert len(qs) == 12
            assert all(q.source == "hint" and is_block_system(alg, q) for q in qs)
        else:
            assert qs == []


def test_finite_action_equality_respects_subclasses():
    class Inverted(FiniteGroupAction):
        def perm(self, a):
            return super().perm(self.inv(a))

    base = FiniteGroupAction.cyclic(5)
    other = Inverted(base.group)
    assert base != other and other != base
    assert other == Inverted(base.group)


def test_strict_partition_and_basis_inputs():
    for bad in ([True, 1], [np.bool_(False), 1], np.ma.array([0, 1], mask=[True, False])):
        with pytest.raises((TypeError, ValueError)):
            Quotient("bad", "user", bad, 2)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError):
        interleaved().term_edges(None)  # pyright: ignore[reportArgumentType]


def assert_cyclic(alg: CSSAlgebra, length: int, generator=None, cosets="left"):
    x, z = alg.to_cyclic(generator, cosets=cosets)
    assert_array_equal(x.variable_perm, z.variable_perm)
    assert not np.shares_memory(x.variable_perm, z.variable_perm)
    assert_array_equal(np.sort(x.variable_perm), np.arange(alg.n))
    for lift, matrix in zip((x, z), alg.matrices(), strict=True):
        assert lift.cosets == cosets.lower()
        assert lift.check.lift == length
        assert_array_equal(np.sort(lift.check_perm), np.arange(lift.check.num_checks))
        assert_array_equal(
            lift.check.to_dense(), matrix.toarray()[np.ix_(lift.check_perm, lift.variable_perm)]
        )
    return x, z


@pytest.mark.parametrize("p,length", [(96, 32), (192, 64), (384, 128), (768, 16)])
def test_kasai_cyclic(p, length):
    for lift in assert_cyclic(kasai(p), length):
        assert lift.monomial is True
        assert lift.check.block_shape == ((144, 576) if p == 768 else (9, 36))


@pytest.mark.parametrize("p", KASAI)
def test_materialize_kasai(p):
    alg = kasai(p)
    result = materialize_finite_group(alg.action, (e for maps in KASAI[p] for e in maps))
    if p == 768:
        assert result is None
        return
    assert result is not None
    group, stabilizer, indices = result
    assert group.order == 2 * p
    assert stabilizer == (0, 1)
    for h in (alg.hx, alg.hz):
        blocks = [
            (b.row, b.col, b.side, [indices[alg.action.perm(e).tobytes()] for e in b.elems])
            for b in h.blocks
        ]
        matrix = GroupAlgebraParityCheck(group, (3, 12), blocks, stabilizer=stabilizer)
        assert_array_equal(matrix.to_scipy_csr().toarray(), h.to_dense())


def test_materialize_composition_and_bounds():
    a = PermutationAction(3)
    gens = [(1, 2, 0), (0, 2, 1)]
    assert materialize_finite_group(a, gens, max_order=5) is None
    result = materialize_finite_group(a, gens, max_order=6)
    assert result is not None
    group, stabilizer, indices = result
    assert group == FiniteGroup.from_permutations(iter(gens))
    assert stabilizer == (0, 1)
    assert indices[a.perm(a.identity()).tobytes()] == 0
    for left, i in indices.items():
        p = np.frombuffer(left, dtype=np.intp)
        for right, j in indices.items():
            q = np.frombuffer(right, dtype=np.intp)
            assert group.mul(i, j) == indices[p[q].tobytes()]


def test_cyclic_interleaved_and_gross():
    assert_cyclic(interleaved(), 12)
    group = FiniteGroup.abelian([12, 6])
    a = [group.inv(i) for i in (18, 1, 2)]
    b = [group.inv(i) for i in (3, 6, 12)]
    alg = CSSAlgebra.from_group_algebra(*GroupAlgebraParityCheck.two_block(group, a, b))
    for g in (None, np.int64(7)):
        x, z = assert_cyclic(alg, 12, g)
        assert x.monomial and z.monomial
        assert x.variable_generators == z.variable_generators == [7, 7]
    # The same tie on lift length must be resolved without Rust labels.
    lowered = CSSAlgebra(alg.hx.lower(), alg.hz.lower())
    assert all(lift.monomial for lift in assert_cyclic(lowered, 12))


@pytest.mark.parametrize("side", ["left", "RIGHT"])
def test_cyclic_dihedral_shared_conjugates(side):
    pair = GroupAlgebraParityCheck.two_block(dihedral(6), [6, 7], [6, 11])
    alg = CSSAlgebra.from_group_algebra(*pair)
    for g in (1, None):
        x, z = assert_cyclic(alg, 6, g, side)
        assert x.variable_generators == z.variable_generators
        assert set(x.variable_generators) == {1, 5}


def test_cyclic_random_code_orders():
    rng = np.random.default_rng(761)
    action = FiniteGroupAction.cyclic(11)
    x = ActionParityCheck(action, (2, 3), [(1, 2, "L", [2]), (0, 1, "R", [3, 5])])
    z = ActionParityCheck(action, (1, 3), [(0, 0, "L", [4])])
    alg = CSSAlgebra(
        x,
        z,
        qubit_order=rng.permutation(33),
        x_check_order=rng.permutation(22),
        z_check_order=rng.permutation(11),
    )
    for g in (None, 2, action.perm(2)):
        lx, lz = assert_cyclic(alg, 11, g)
        assert not lx.monomial and lz.monomial


class CornucopiaAction:
    """D3 on a triangle times translations on seven points."""

    degree = 21

    def identity(self):
        return (1, 0, 0)

    def mul(self, a, b):
        return (*Triangle().mul(a[:2], b[:2]), (a[2] + b[2]) % 7)

    def inv(self, a):
        return (*Triangle().inv(a[:2]), -a[2] % 7)

    def perm(self, a):
        i = np.arange(21, dtype=np.intp)
        return 7 * ((a[0] * (i // 7) + a[1]) % 3) + (i + a[2]) % 7


def test_cyclic_custom_and_trivial():
    a = CornucopiaAction()
    x = ActionParityCheck(a, (1, 2), [(0, 0, "L", [(1, 1, 0), (-1, 0, 0)])])
    z = ActionParityCheck(a, (1, 2), [(0, 1, "L", [(1, 0, 1)])])
    for g in (None, a.perm((1, 0, 1))):
        lx, _ = assert_cyclic(CSSAlgebra(x, z), 7, g)
        assert lx.monomial
        # Two different permutations agree on one orbit and cancel there.
        assert lx.check.blocks[2][1] == []
    h = ActionParityCheck(Triangle(), (1, 1), [(0, 0, "L", [(1, 1), (-1, 0)])])
    assert_cyclic(CSSAlgebra(h, h), 1)


def test_cyclic_validation_and_disconnected():
    action = PermutationAction(4)
    x = ActionParityCheck(action, (1, 1), [])
    z = ActionParityCheck(action, (1, 1), [(0, 0, "L", [(2, 3, 0, 1)])])
    alg = CSSAlgebra(x, z)
    assert_cyclic(alg, 4)
    with pytest.raises(ValueError, match="uniform"):
        alg.to_cyclic([2, 1, 0, 3])
    with pytest.raises(ValueError, match="commute"):
        alg.to_cyclic([1, 2, 0, 3])
    for g in ([1, 1, 2, 3], [False, 1, 2, 3], [0, 1], [0.0, 1.0, 2.0, 3.0]):
        with pytest.raises(ValueError):
            alg.to_cyclic(g)
    with pytest.raises(ValueError, match="cosets"):
        alg.to_cyclic(cosets="other")
    for g in (True, np.bool_(True)):
        with pytest.raises(TypeError):
            interleaved().to_cyclic(g)


def test_cyclic_pair_partition_cpm():
    # qec-codes qc_276_98_14, with interleaved variable indices t*12 + b.
    E = [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 10, 16, 12, 20, 9, 6, 11, 2, 5, 21, 22],
        [0, 7, 20, 11, 3, 12, 2, 22, 14, 19, 13, 6],
        [0, 19, 17, 4, 2, 21, 12, 10, 18, 3, 11, 9],
    ]
    D = [
        [0, 11, 18, 6, 13, 1, 0, 11, 18, 6, 13, 1],
        [0, 12, 7, 22, 19, 10, 7, 10, 12, 19, 0, 22],
        [0, 5, 6, 1, 4, 11, 1, 0, 4, 5, 11, 6],
        [0, 8, 22, 21, 12, 20, 12, 22, 0, 20, 21, 8],
    ]
    a = AffineAction(23)

    def check(exponents):
        return ActionParityCheck(
            a,
            (4, 12),
            (
                (r, c, "L", [(1, shift)])
                for r, row in enumerate(exponents)
                for c, shift in enumerate(row)
            ),
        )

    order = np.arange(276).reshape(12, 23).T.ravel()
    alg = CSSAlgebra(check(E), check(D), qubit_order=order)
    for lift in assert_cyclic(alg, 23):
        assert lift.monomial
        assert_array_equal(lift.variable_perm, np.argsort(order))


@pytest.mark.parametrize("side", ["left", "right"])
def test_cyclic_nonregular_finite(side):
    a = FiniteGroupAction(dihedral(3, 8), [0, 3])
    x = ActionParityCheck(a, (1, 2), [(0, 0, "L", [1, 3, 6])])
    z = ActionParityCheck(a, (1, 2), [(0, 1, "L", [1, 3, 6])])
    alg = CSSAlgebra(x, z)
    for gen in (None, 6):
        assert_cyclic(alg, 8, gen, side)
    if side == "left":
        with pytest.raises(ValueError):
            alg.to_cyclic(1)


@pytest.mark.parametrize("generator", [1, None])
def test_cyclic_joint_labels_disconnected_x(generator):
    action = FiniteGroupAction(dihedral(3))
    group = range(6)
    x = ActionParityCheck(action, (2, 2), [(0, 0, "L", group), (1, 1, "L", group)])
    z = ActionParityCheck(action, (1, 2), [(0, 0, "L", [0, 1]), (0, 1, "R", [3, 4])])
    alg = CSSAlgebra(x, z)
    lx, lz = assert_cyclic(alg, 3, generator)
    dz, dx = assert_cyclic(alg.dual(), 3, generator)
    for lift, dual in ((lx, dx), (lz, dz)):
        assert lift.variable_generators == dual.variable_generators == [1, 2]
        assert_array_equal(lift.variable_perm, dual.variable_perm)
        assert_array_equal(lift.check.to_dense(), dual.check.to_dense())


def test_cyclic_oversized_group_candidates():
    action = FiniteGroupAction(FiniteGroup.abelian([2] * 11))
    x = ActionParityCheck(action, (3, 4), [(0, 0, "L", [1])])
    z = ActionParityCheck(action, (3, 4), [(0, 1, "L", [1])])
    alg = CSSAlgebra(x, z)
    with pytest.raises(MemoryError):
        alg.to_cyclic(1)
    lx, lz = alg.to_cyclic()
    assert_array_equal(lx.variable_perm, lz.variable_perm)
    for lift, matrix in zip((lx, lz), alg.matrices(), strict=True):
        assert lift.check.lift == 1024
        expected = matrix[lift.check_perm, :][:, lift.variable_perm]
        assert (lift.check.to_scipy_csr() != expected).nnz == 0


def test_cyclic_regular_abelian_skip_requires_transitive_terms(monkeypatch):
    action = FiniteGroupAction.abelian([2] * 4)
    x = ActionParityCheck(action, (1, 2), [(0, 0, "L", [1])])
    z = ActionParityCheck(action, (1, 2), [(0, 1, "L", [2, 4, 8])])
    # X alone has disconnected orbits. A cyclic translation by two beats
    # the order-two Rust candidates.
    assert_cyclic(CSSAlgebra(x, ActionParityCheck(action, (1, 2), [])), 8)

    def unexpected_search(*args, **kwargs):
        pytest.fail("Rust already searched the full centralizer")

    monkeypatch.setattr("qec_core.algebra._centralizer", unexpected_search)
    assert_cyclic(CSSAlgebra(x, z), 2)
