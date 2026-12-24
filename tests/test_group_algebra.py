from __future__ import annotations

import pickle

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qec_core import (
    CSSCode,
    CyclicLift,
    CyclicParityCheck,
    FiniteGroup,
    GroupAlgebraParityCheck,
    SparseParityCheck,
    _core,
)


def _dihedral_table(n: int) -> np.ndarray:
    order = 2 * n
    tbl = np.zeros((order, order), dtype=np.int64)
    for i in range(order):
        si, ai = i >= n, i % n
        for j in range(order):
            sj, aj = j >= n, j % n
            s = si ^ sj
            a = (aj - ai) % n if sj else (ai + aj) % n
            tbl[i, j] = (n + a) if s else a
    return tbl


def _dense_group_algebra_oracle(
    mul_table: np.ndarray,
    block_shape: tuple[int, int],
    blocks: list[tuple[int, int, str, list[int]]],
) -> np.ndarray:
    n = int(mul_table.shape[0])
    br, bc = block_shape
    mat = np.zeros((br * n, bc * n), dtype=np.uint8)
    idx = np.arange(n)
    for row, col, side, elems in blocks:
        for g in elems:
            r_idx = mul_table[g, idx] if side.lower() in ("l", "left") else mul_table[idx, g]
            mat[row * n + r_idx, col * n + idx] ^= 1
    return mat


def test_finite_group_api_and_pickle_and_errors() -> None:
    c6 = FiniteGroup.cyclic(6)
    a6 = FiniteGroup.abelian([6])
    assert c6 == a6
    assert c6.order == 6
    assert c6.moduli == [6]
    assert c6.is_abelian

    d6 = FiniteGroup.from_mul_table(_dihedral_table(6))
    assert d6.order == 12
    assert d6.moduli is None
    assert not d6.is_abelian
    assert len(d6.conjugacy_classes()) == 6
    assert d6.pow(1, -1) == 5
    assert d6.pow(1, -(1 << 63)) == d6.pow(1, (-(1 << 63)) % 6)
    assert d6.element_order(1) == 6
    assert d6.element_order(6) == 2

    # Normal subgroups & quotient
    normals = d6.normal_subgroups()
    assert [0] in normals
    assert [0, 3] in normals
    assert d6.is_normal_subgroup([0, 3])
    assert not d6.is_normal_subgroup([0, 6])
    assert not d6.is_normal_subgroup([0, 99])
    assert not d6.is_normal_subgroup([-1, 0])

    q, proj = d6.quotient([0, 3])
    assert isinstance(q, FiniteGroup)
    assert q.order == 6
    assert int(proj[0]) == 0
    tbl = d6.to_mul_table()
    assert tbl.dtype == np.uint32
    for a in range(12):
        for b in range(12):
            assert int(proj[tbl[a, b]]) == q.mul(int(proj[a]), int(proj[b]))

    # Limit never truncates
    with pytest.raises(ValueError):
        d6.normal_subgroups(limit=2)

    # Pickle round-trip for both Abelian and Table representations
    for g in (FiniteGroup.abelian([4, 6]), d6):
        restored = pickle.loads(pickle.dumps(g))
        assert type(restored) is FiniteGroup
        assert restored == g

    # Strict validation errors
    with pytest.raises(TypeError):
        FiniteGroup()
    with pytest.raises(TypeError):
        FiniteGroup.cyclic(True)
    with pytest.raises(TypeError):
        FiniteGroup.from_mul_table(np.array([[False]], dtype=bool))
    with pytest.raises(TypeError):
        FiniteGroup.from_mul_table(np.array([[0.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        FiniteGroup.from_mul_table(np.array([0, 1], dtype=np.int64))
    with pytest.raises(IndexError):
        d6.mul(12, 0)
    with pytest.raises(TypeError):
        d6.pow(1, True)
    with pytest.raises(MemoryError):
        FiniteGroup.abelian([100_000, 100_000]).conjugacy_classes()


def test_group_algebra_two_block_gross_sign_pin_and_from_matrix() -> None:
    # Gross code [[144, 12, 12]]: l=12, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2
    ell, m = 12, 6
    ab = FiniteGroup.abelian([ell, m])
    idx = lambda px, py: (px % ell) * m + (py % m)  # noqa: E731
    a_neg = [ab.inv(idx(3, 0)), ab.inv(idx(0, 1)), ab.inv(idx(0, 2))]
    b_neg = [ab.inv(idx(0, 3)), ab.inv(idx(1, 0)), ab.inv(idx(2, 0))]
    hx, hz = GroupAlgebraParityCheck.two_block(ab, a_neg, b_neg)
    assert isinstance(hx, GroupAlgebraParityCheck)
    assert isinstance(hx.group, FiniteGroup)
    assert hx.shape == (72, 144)
    assert hx.block_shape == (1, 2)

    # Verify CSS orthogonality via CSSCode
    css = CSSCode(hx.to_scipy_csr(), hz.to_scipy_csr())
    assert css.n == 144
    assert css.k == 12

    # Sign pin vs bivariate_bicycle shift matrix S[i, i+1] = 1
    n = ell * m
    bb_hx = np.zeros((n, 2 * n), dtype=np.uint8)
    for r in range(n):
        rx, ry = divmod(r, m)
        for px, py in [(3, 0), (0, 1), (0, 2)]:
            bb_hx[r, ((rx + px) % ell) * m + ((ry + py) % m)] ^= 1
        for px, py in [(0, 3), (1, 0), (2, 0)]:
            bb_hx[r, n + ((rx + px) % ell) * m + ((ry + py) % m)] ^= 1
    assert np.array_equal(hx.to_dense(), bb_hx)

    # Cyclic lift with u = xy (order 12) is monomial; u = x is non-monomial
    lift_x = hx.to_cyclic(idx(1, 0), cosets="left")
    assert isinstance(lift_x, CyclicLift)
    assert isinstance(lift_x.check, CyclicParityCheck)
    assert not lift_x.monomial

    lift_xy = hx.to_cyclic(idx(1, 1), cosets="left")
    assert lift_xy.check.lift == 12
    assert lift_xy.monomial
    assert np.array_equal(
        lift_xy.check.to_dense(),
        hx.to_dense()[np.ix_(lift_xy.check_perm, lift_xy.variable_perm)],
    )

    lift_hz = hz.to_cyclic_with_variable_generators(lift_xy.variable_generators, lift_xy.cosets)
    assert np.array_equal(lift_hz.variable_perm, lift_xy.variable_perm)
    assert np.array_equal(
        lift_hz.check.to_dense(),
        hz.to_dense()[np.ix_(lift_hz.check_perm, lift_hz.variable_perm)],
    )

    # from_matrix round-trip & perturbation rejection
    hx_re = GroupAlgebraParityCheck.from_matrix(hx.to_scipy(), group=ab, sides="LR")
    assert hx_re == hx
    hx_re2 = GroupAlgebraParityCheck.from_matrix(hx.to_sparse(), group=ab, sides=["L", "R"])
    assert hx_re2 == hx
    bad = hx.to_dense()
    bad[0, 0] ^= 1
    with pytest.raises(ValueError):
        GroupAlgebraParityCheck.from_matrix(bad, group=ab, sides="LR")

    # Pickle round-trip
    hx_unp = pickle.loads(pickle.dumps(hx))
    assert type(hx_unp) is GroupAlgebraParityCheck
    assert hx_unp == hx
    assert hx_unp.group == ab

    # Sparse structural queries work via .to_sparse()
    sp_hx = hx.to_sparse()
    assert isinstance(sp_hx, SparseParityCheck)
    assert sp_hx.girth() == 6


def test_d6_non_central_cyclic_lift_and_quotient() -> None:
    d6 = FiniteGroup.from_mul_table(_dihedral_table(6))
    r, s, sr = 1, 6, 7
    rs = d6.mul(r, s)
    hx, hz = GroupAlgebraParityCheck.two_block(d6, [0, s, rs], [s, sr])
    lift_x = hx.to_cyclic(r, cosets="left")
    assert lift_x.check.lift == 6
    assert np.array_equal(
        lift_x.check.to_dense(),
        hx.to_dense()[np.ix_(lift_x.check_perm, lift_x.variable_perm)],
    )
    lift_z = hz.to_cyclic_with_variable_generators(lift_x.variable_generators, lift_x.cosets)
    assert np.array_equal(lift_z.variable_perm, lift_x.variable_perm)
    assert np.array_equal(
        lift_z.check.to_dense(),
        hz.to_dense()[np.ix_(lift_z.check_perm, lift_z.variable_perm)],
    )

    # Quotient intertwining on D6 mod Z(D6)
    q_hx, proj = hx.quotient([0, 3])
    assert q_hx.group.order == 6
    n, qn = 12, 6
    phi_c = np.zeros((2 * n, 2 * qn), dtype=np.uint8)
    for j in range(2):
        for c in range(n):
            phi_c[j * n + c, j * qn + int(proj[c])] = 1
    phi_r = np.zeros((n, qn), dtype=np.uint8)
    for row_g in range(n):
        phi_r[row_g, int(proj[row_g])] = 1
    assert np.array_equal((hx.to_dense() @ phi_c) % 2, (phi_r @ q_hx.to_dense()) % 2)

    # Non-normal subgroup rejected
    with pytest.raises(ValueError):
        hx.quotient([0, s])

    # Raw _core class equality still works
    raw = _core.GroupAlgebraParityCheck(d6, (1, 2), hx.blocks)
    assert raw == hx


_D4_TABLE = _dihedral_table(4)
_D4 = FiniteGroup.from_mul_table(_D4_TABLE)
_D4_NORMALS = _D4.normal_subgroups()


@settings(max_examples=40, deadline=None)
@given(
    br=st.integers(min_value=1, max_value=2),
    bc=st.integers(min_value=1, max_value=3),
    data=st.data(),
)
def test_hypothesis_oracle_transpose_cyclic_and_quotient(
    br: int, bc: int, data: st.DataObject
) -> None:
    n = _D4.order
    blocks: list[tuple[int, int, str, list[int]]] = []
    sides_grid: list[list[str]] = []
    for i in range(br):
        srow: list[str] = []
        for j in range(bc):
            side = data.draw(st.sampled_from(["L", "R"]))
            srow.append(side)
            elems = data.draw(st.lists(st.integers(0, n - 1), min_size=0, max_size=3))
            blocks.append((i, j, side, elems))
        sides_grid.append(srow)

    ga = GroupAlgebraParityCheck(_D4, (br, bc), blocks)
    oracle = _dense_group_algebra_oracle(_D4_TABLE, (br, bc), blocks)
    assert np.array_equal(ga.to_dense(), oracle)

    # Transpose
    assert np.array_equal(ga.transpose().to_dense(), oracle.T)

    # from_matrix round-trip
    re = GroupAlgebraParityCheck.from_matrix(oracle, group=_D4, sides=sides_grid)
    assert np.array_equal(re.to_dense(), oracle)

    # to_cyclic exact permutation property whenever admissible
    gen = data.draw(st.integers(0, n - 1))
    cosets = data.draw(st.sampled_from(["left", "right"]))
    try:
        lift = ga.to_cyclic(gen, cosets=cosets)
    except ValueError:
        pass
    else:
        assert np.array_equal(
            lift.check.to_dense(),
            oracle[np.ix_(lift.check_perm, lift.variable_perm)],
        )

    # Quotient intertwining H @ Phi_c == Phi_r @ H_bar
    normal = data.draw(st.sampled_from(_D4_NORMALS))
    qmat, proj = ga.quotient(normal)
    qn = qmat.group.order
    phi_c = np.zeros((bc * n, bc * qn), dtype=np.uint8)
    for j in range(bc):
        for c in range(n):
            phi_c[j * n + c, j * qn + int(proj[c])] = 1
    phi_r = np.zeros((br * n, br * qn), dtype=np.uint8)
    for i in range(br):
        for r_g in range(n):
            phi_r[i * n + r_g, i * qn + int(proj[r_g])] = 1
    assert np.array_equal((oracle @ phi_c) % 2, (phi_r @ qmat.to_dense()) % 2)


class _SubFG(FiniteGroup):
    extra: list[int]

    def __init__(self) -> None:
        self.tag = "fg-init"


class _SubGA(GroupAlgebraParityCheck):
    extra: dict[str, int]

    def __init__(self, group: object, block_shape: object, blocks: object) -> None:
        super().__init__(group, block_shape, blocks)  # type: ignore[arg-type]
        self.tag = "ga-init"


def test_subclasses_pickle_protocols_and_mixed_bool_rejection() -> None:
    # B1 regression: subclasses with custom __init__ work through every constructor and unpickle
    fg_c = _SubFG.cyclic(4)
    assert type(fg_c) is _SubFG and fg_c.tag == "fg-init"
    fg_a = _SubFG.abelian([2, 2])
    assert type(fg_a) is _SubFG and fg_a.tag == "fg-init"
    fg_t = _SubFG.from_mul_table(_dihedral_table(3))
    assert type(fg_t) is _SubFG and fg_t.tag == "fg-init"
    fg_q, _ = fg_t.quotient([0, 1, 2])
    assert type(fg_q) is _SubFG and fg_q.tag == "fg-init"

    fg_t.extra = [1, 2, 3]  # type: ignore[attr-defined]
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(fg_t, protocol=proto))
        assert type(restored) is _SubFG
        assert restored == fg_t
        assert restored.extra == [1, 2, 3]

    ga_x, ga_z = _SubGA.two_block(fg_t, [0, 1], [0, 3])
    assert type(ga_x) is _SubGA and ga_x.tag == "ga-init"
    assert type(ga_z) is _SubGA and ga_z.tag == "ga-init"
    ga_re = _SubGA.from_matrix(ga_x.to_dense(), group=fg_t, sides="LR")
    assert type(ga_re) is _SubGA and ga_re.tag == "ga-init"
    assert ga_re == ga_x
    ga_t = ga_x.transpose()
    assert type(ga_t) is _SubGA and ga_t.tag == "ga-init"
    ga_q, _ = ga_x.quotient([0, 1, 2])
    assert type(ga_q) is _SubGA and ga_q.tag == "ga-init"

    ga_x.extra = {"k": 7}  # type: ignore[attr-defined]
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        restored_ga = pickle.loads(pickle.dumps(ga_x, protocol=proto))
        assert type(restored_ga) is _SubGA
        assert restored_ga == ga_x
        assert restored_ga.extra == {"k": 7}

    # B2 regression: bools mixed with ints in Python lists must be rejected
    with pytest.raises(TypeError):
        FiniteGroup.from_mul_table([[0, True], [True, 0]])
    with pytest.raises(TypeError):
        FiniteGroup.from_mul_table([[0, np.True_], [np.True_, 0]])
    # Pure int Python list works
    z2 = FiniteGroup.from_mul_table([[0, 1], [1, 0]])
    assert z2.order == 2

    # Non-contiguous, Fortran-order, strided, and big-endian tables
    d4_tbl = _dihedral_table(4)
    g_c = FiniteGroup.from_mul_table(d4_tbl)
    assert FiniteGroup.from_mul_table(np.asfortranarray(d4_tbl)) == g_c
    padded = np.zeros((16, 16), dtype=np.int64)
    padded[::2, ::2] = d4_tbl
    assert FiniteGroup.from_mul_table(padded[::2, ::2]) == g_c
    assert FiniteGroup.from_mul_table(d4_tbl.astype(">i8")) == g_c


def test_from_matrix_edge_cases_and_right_coset_lift() -> None:
    d6 = FiniteGroup.from_mul_table(_dihedral_table(6))
    r, s, sr = 1, 6, 7
    rs = d6.mul(r, s)

    # Positive non-central right-coset mixed [L|R] lift at Python level
    hx, hz = GroupAlgebraParityCheck.two_block(d6, [s, rs], [0, s, sr])
    lift_r = hx.to_cyclic(r, cosets="right")
    assert lift_r.cosets == "right"
    assert lift_r.check.lift == 6
    assert np.array_equal(
        lift_r.check.to_dense(),
        hx.to_dense()[np.ix_(lift_r.check_perm, lift_r.variable_perm)],
    )
    lift_zr = hz.to_cyclic_with_variable_generators(lift_r.variable_generators, lift_r.cosets)
    assert np.array_equal(lift_zr.variable_perm, lift_r.variable_perm)

    # from_matrix accepts raw _core.SparseParityCheck and CyclicParityCheck
    raw_sp = _core.SparseParityCheck.from_check_to_vars(
        hx.num_variables,
        [hx.to_sparse().check_neighbors(c) for c in range(hx.num_checks)],
    )
    assert GroupAlgebraParityCheck.from_matrix(raw_sp, group=d6, sides="LR") == hx
    cyc = CyclicParityCheck([[[0, 2]]], lift=5)
    c5 = FiniteGroup.cyclic(5)
    ga_cyc = GroupAlgebraParityCheck.from_matrix(cyc, group=c5, sides="L")
    assert np.array_equal(ga_cyc.to_dense(), cyc.to_dense())

    # from_matrix error paths
    with pytest.raises(TypeError):
        GroupAlgebraParityCheck.from_matrix(hx.to_dense(), group=None, sides="LR")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        GroupAlgebraParityCheck.from_matrix(hx.to_dense(), group=d6, sides=b"LR")
    with pytest.raises(ValueError):
        GroupAlgebraParityCheck.from_matrix(np.zeros((0, 0), dtype=np.uint8), group=d6, sides="L")
    with pytest.raises(ValueError):
        GroupAlgebraParityCheck.from_matrix(np.zeros((5, 12), dtype=np.uint8), group=d6, sides="L")
    with pytest.raises(ValueError):
        GroupAlgebraParityCheck.from_matrix(hx.to_dense(), group=d6, sides="L")

    # _unpickle_finite_group rejects non-FiniteGroup class
    with pytest.raises(TypeError):
        _core._unpickle_finite_group(dict, "abelian", [2])  # type: ignore[arg-type]


_D6_TABLE = _dihedral_table(6)
_D6 = FiniteGroup.from_mul_table(_D6_TABLE)
_AB34 = FiniteGroup.abelian([3, 4])
_AB34_TABLE = _AB34.to_mul_table().astype(np.int64)


@settings(max_examples=25, deadline=None)
@given(
    which=st.sampled_from(["d6", "ab34"]),
    data=st.data(),
)
def test_hypothesis_d6_and_abelian_two_block(which: str, data: st.DataObject) -> None:
    g, tbl = (_D6, _D6_TABLE) if which == "d6" else (_AB34, _AB34_TABLE)
    n = g.order
    a = data.draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=3))
    b = data.draw(st.lists(st.integers(0, n - 1), min_size=1, max_size=3))
    hx, hz = GroupAlgebraParityCheck.two_block(g, a, b)
    dx = hx.to_dense()
    dz = hz.to_dense()
    assert np.array_equal(
        dx, _dense_group_algebra_oracle(tbl, (1, 2), [(0, 0, "L", a), (0, 1, "R", b)])
    )
    assert not np.any((dx.astype(np.int64) @ dz.T.astype(np.int64)) % 2)
    gen = data.draw(st.integers(0, n - 1))
    cosets = data.draw(st.sampled_from(["left", "right"]))
    try:
        lx = hx.to_cyclic(gen, cosets=cosets)
    except ValueError:
        pass
    else:
        assert np.array_equal(lx.check.to_dense(), dx[np.ix_(lx.check_perm, lx.variable_perm)])
        lz = hz.to_cyclic_with_variable_generators(lx.variable_generators, lx.cosets)
        assert np.array_equal(lz.variable_perm, lx.variable_perm)
        assert np.array_equal(lz.check.to_dense(), dz[np.ix_(lz.check_perm, lz.variable_perm)])


def test_coset_space_option_b_kasai_analog_and_pickle() -> None:
    # G = S3 x Z8 (order 48), H = C2 x {0} (order 2) -> degree 24
    s3_tbl = _dihedral_table(3)
    n = 48
    tbl = np.zeros((n, n), dtype=np.int64)
    for a1 in range(6):
        for b1 in range(8):
            for a2 in range(6):
                for b2 in range(8):
                    tbl[a1 * 8 + b1, a2 * 8 + b2] = int(s3_tbl[a1, a2]) * 8 + (b1 + b2) % 8
    g = FiniteGroup.from_mul_table(tbl)
    h = [0, 3 * 8]  # C2 x {0}

    assert g.is_subgroup(h)
    assert not g.is_normal_subgroup(h)
    assert len(g.normalizer(h)) == 16
    assert g.core(h) == [0]

    a = [0, 1 * 8 + 1, 4 * 8 + 3]
    b = [0, 2, 3 * 8 + 5]
    hx, hz = GroupAlgebraParityCheck.two_block(g, a, b, stabilizer=h)
    assert not hx.is_regular
    assert hx.degree == 24
    assert hx.stabilizer == h
    assert len(hx.coset_reps) == 24
    assert hx.shape == (24, 48)

    css = CSSCode(hx.to_scipy_csr(), hz.to_scipy_csr())
    assert css.n == 48

    # Quotient by N = S3 x {0} -> regular Z8 (degree 8, multiplier 3)
    n_s3 = [s * 8 for s in range(6)]
    q_hx, proj = hx.quotient(n_s3)
    assert q_hx.is_regular
    assert q_hx.degree == 8
    assert proj.shape == (24,)
    phi_c = np.zeros((48, 16), dtype=np.uint8)
    for j in range(2):
        for p in range(24):
            phi_c[j * 24 + p, j * 8 + int(proj[p])] = 1
    phi_r = np.zeros((24, 8), dtype=np.uint8)
    for p in range(24):
        phi_r[p, int(proj[p])] = 1
    assert np.array_equal((hx.to_dense() @ phi_c) % 2, (phi_r @ q_hx.to_dense()) % 2)

    # Cyclic lift with shared variable permutation
    lx = hx.to_cyclic(3 * 8 + 1, cosets="left")
    assert lx.check.lift == 8
    assert np.array_equal(
        lx.check.to_dense(), hx.to_dense()[np.ix_(lx.check_perm, lx.variable_perm)]
    )
    lz = hz.to_cyclic_with_variable_generators(lx.variable_generators, lx.cosets)
    assert np.array_equal(lz.variable_perm, lx.variable_perm)

    # Monomial Left + polynomial Right round-trip via from_matrix(stabilizer=h)
    mono = GroupAlgebraParityCheck(
        g, (1, 2), [(0, 0, "L", [4 * 8 + 3]), (0, 1, "R", [2, 3 * 8 + 5])], stabilizer=h
    )
    mono_re = GroupAlgebraParityCheck.from_matrix(
        mono.to_dense(), group=g, sides="LR", stabilizer=h
    )
    assert mono_re == mono
    # B1 regression: generator/iterator stabilizer works in from_matrix
    mono_iter = GroupAlgebraParityCheck.from_matrix(
        mono.to_dense(), group=g, sides="LR", stabilizer=(x for x in h)
    )
    assert mono_iter == mono

    # Stabilizer validation errors in from_matrix (bools, strings, duplicates, OOB, non-subgroup)
    with pytest.raises(TypeError):
        GroupAlgebraParityCheck.from_matrix(
            mono.to_dense(), group=g, sides="LR", stabilizer=[0, True]
        )
    with pytest.raises(TypeError):
        GroupAlgebraParityCheck.from_matrix(mono.to_dense(), group=g, sides="LR", stabilizer="01")
    with pytest.raises(IndexError):
        GroupAlgebraParityCheck.from_matrix(mono.to_dense(), group=g, sides="LR", stabilizer=[0, 0])
    with pytest.raises(IndexError):
        GroupAlgebraParityCheck.from_matrix(
            mono.to_dense(), group=g, sides="LR", stabilizer=[0, 99]
        )
    with pytest.raises(ValueError, match="subgroup|closed|divide"):
        GroupAlgebraParityCheck.from_matrix(
            mono.to_dense(), group=g, sides="LR", stabilizer=[0, 1, 2]
        )
    with pytest.raises(ValueError, match="nonempty"):
        GroupAlgebraParityCheck.from_matrix(mono.to_dense(), group=g, sides="LR", stabilizer=[])

    # Pickle round-trip preserves non-regular stabilizer across all protocols (including subclass)
    sub = _SubGA.from_matrix(mono.to_dense(), group=g, sides="LR", stabilizer=h)
    assert type(sub) is _SubGA and sub.tag == "ga-init"
    assert sub.stabilizer == h and sub.degree == 24
    for proto in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(hx, protocol=proto))
        assert type(restored) is GroupAlgebraParityCheck
        assert restored == hx
        assert restored.stabilizer == h
        assert restored.degree == 24
        restored_sub = pickle.loads(pickle.dumps(sub, protocol=proto))
        assert type(restored_sub) is _SubGA
        assert restored_sub == sub
        assert restored_sub.stabilizer == h


@pytest.mark.parametrize("n,cyclic", [(3, 1), (6, 1), (3, 3)])
def test_from_permutations_dihedral_product(n, cyclic):
    i = np.arange(n * cyclic)
    rotation = i // n * n + (i + 1) % n
    reflection = i // n * n + (-i) % n
    translation = (i + n) % len(i)
    group = FiniteGroup.from_permutations([rotation, reflection, translation])
    assert group.order == 2 * n * cyclic
    assert not group.is_abelian
    np.testing.assert_array_equal(group.to_mul_table()[0], np.arange(group.order))


def test_from_permutations_validation():
    assert FiniteGroup.from_permutations([], degree=5).order == 1
    for perms in (
        [],
        [[]],
        [[0, 0]],
        [[1, 0], [0]],
        [[True, 0]],
        [[-1, 0]],
        [np.array([0.0, 1.0])],
        [np.array([[0, 1]])],
        [np.array([False, True])],
    ):
        with pytest.raises((TypeError, ValueError)):
            FiniteGroup.from_permutations(perms)
    for bad in (0, -1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            FiniteGroup.from_permutations([], degree=bad)  # pyright: ignore[reportArgumentType]
        with pytest.raises((TypeError, ValueError)):
            FiniteGroup.from_permutations([[0]], max_order=bad)  # pyright: ignore[reportArgumentType]
    with pytest.raises(MemoryError):
        FiniteGroup.from_permutations([[1, 2, 0]], max_order=2)
    with pytest.raises(MemoryError, match="4096"):
        FiniteGroup.from_permutations(
            [np.roll(np.arange(7), 1), [1, 0, 2, 3, 4, 5, 6]], max_order=9999
        )
